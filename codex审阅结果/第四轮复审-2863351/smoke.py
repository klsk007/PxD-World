"""Run from the report folder with python smoke.py PATH_TO_REPO --output smoke.json."""
import argparse
import io
import json
import contextlib
import math
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from ase import Atoms
from ase.io import write
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("repo", type=Path)
ap.add_argument("--output", type=Path, required=True)
args = ap.parse_args()
repo = args.repo.resolve()
sys.path[:0] = [str(repo / "src"), str(repo / "scripts")]
sys.dont_write_bytecode = True
torch.set_num_threads(2)

from pxd_epc import PxDEPCModel, PxDEPCConfig, PxDEPCCalculator, build_crystal_graph, cli
from pxd_epc.graph import ProbeMesh
from pxd_epc.vasp_io import read_chgcar
import run_hydride_ablation as abl


def molecule(bond):
    return Atoms("H2", positions=[[0, 0, 0], [bond, 0, 0]], cell=[6]*3, pbc=True)


def run_cli(tmp):
    torch.manual_seed(20)
    dataset = []
    for i, split in enumerate(["train", "val", "test"]):
        name = split + ".vasp"
        write(tmp / name, molecule(0.9 + i*0.1), format="vasp")
        dataset.append(dict(id=split, structure=name, split=split, energy=-1.,
                            forces=[[0.2, 0, 0], [-0.2, 0, 0]], stress=[0.0]*6))
    manifest = tmp / "data.json"
    manifest.write_text(json.dumps(dataset), encoding="utf8")
    ckpt, report, density = tmp / "best.pt", tmp / "pred.json", tmp / "CHGCAR.gz"
    with contextlib.redirect_stdout(io.StringIO()):
        cli.train_main(["--manifest", str(manifest), "-o", str(ckpt),
                        "--device", "cpu", "--epochs", "1", "--probes", "8"])
        cli.predict_main([str(tmp / "test.vasp"), "--ckpt", str(ckpt), "--device", "cpu",
                          "--decompose-forces", "--json-out", str(report), "--grid", "5", "5", "5",
                          "--deform-chgcar-out", str(density)])
    res = json.loads(report.read_text(encoding="utf8"))
    json.dumps(res, allow_nan=False)
    _, rho = read_chgcar(density)
    f = np.asarray(res["forces_eV_A"])
    parts = ["base", "epc_direct", "coeff_feedback", "screen_feedback", "latent_electronic"]
    fparts = sum(np.asarray(res["forces_" + k + "_eV_A"]) for k in parts)
    result = dict(train_epoch=torch.load(ckpt, weights_only=True, map_location="cpu")["epoch"],
                  forces_shape=f.shape, stress_shape=np.shape(res["stress_voigt_GPa"]),
                  density_shape=rho.shape, density_finite=bool(np.isfinite(rho).all()),
                  max_force_sum_error_eV_A=float(np.abs(fparts-f).max()))
    # Only the test split is malformed. No NaN token in the JSON input.
    dataset[2]["forces"][0][0] = None
    manifest.write_text(json.dumps(dataset, allow_nan=False), encoding="utf8")
    argv = ["run_hydride_ablation.py", "--manifest", str(manifest), "--out-dir", str(tmp),
            "--arms", "0", "--device", "cpu"]
    with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
        try:
            abl.main()
        except (RuntimeError, ValueError) as exc:
            result["test_null_rejected"] = str(exc)
        else:
            raw = (tmp / "res_arm0.json").read_text(encoding="utf8")
            result["test_null"] = dict(eval_split=json.loads(raw)["eval_split"],
                output_force_mae_is_nan=math.isnan(json.loads(raw)["force_mae_meV_A"]),
                nan_tokens=raw.count("NaN"))
    return result


def cache():
    torch.manual_seed(20)
    model = PxDEPCModel().eval()
    result = {}
    shape = (5, 5, 5)
    for mode in ("fresh", "density_first", "reset_first", "forces_first", "decomposed_density_first"):
        a = molecule(1.2 if mode == "fresh" else 1.)
        a.calc = PxDEPCCalculator(model, decompose_forces=mode.startswith("decomposed"))
        if mode != "fresh":
            result["before_move"] = [float(a.get_forces()[0,0]), float(a.get_stress()[0])]
            a.positions[1,0] = 1.2
        if mode == "reset_first":
            a.calc.reset()
        if mode in ("forces_first", "fresh"):
            a.get_forces()
            a.get_stress()
        rho = a.calc.get_deformation_density(shape, atoms=a)
        if mode == "fresh":
            ref = rho
        result[mode] = dict(F0x_eV_A=float(a.get_forces()[0,0]), Sxx_eV_A3=float(a.get_stress()[0]),
                            density_diff_from_fresh=float(np.abs(rho - ref).max()))
    return result


def screened():
    torch.manual_seed(303)
    m = PxDEPCModel(PxDEPCConfig(flow_steps=2, epc_use_latent=False)).double().train()
    ref = m.bridge.flow_refiner
    with torch.no_grad():
        ref.hartree.q_proj.weight.normal_(0, 0.25)
        ref.hartree.p_proj.weight.normal_(0, 0.25)
        for p in ref.out_proj.values():
            p.weight.normal_(0, 0.15)
        m.epc_head.bond_out.weight.normal_(0., 0.25)
    a = Atoms("SH", positions=[[0,0,0], [1.45,.25,-.10]], cell=[4.2]*3, pbc=True)
    def graph(dx):
        b = a.copy()
        b.positions[0,0] += dx
        return build_crystal_graph(b, dtype=torch.float64)

    out = {}
    for off in (False, True):
        g = graph(0)
        g.pos.requires_grad_(True)
        holder = []
        hook = m.backbone.register_forward_pre_hook(lambda module, args: holder.append(args[1]))
        o = m.forward_graph(g, decompose_forces=True, disable_screening=off)
        hook.remove()
        def grad(y, x):
            v = torch.autograd.grad(y, x, retain_graph=True, allow_unused=True)[0]
            return None if v is None else v[0,0].item()
        row = dict(E_screen_eV=o["energy_screen"].item(), external=grad(o["forces"][0,0], g.pos))
        eps = 1.e-5
        p, n = (m.forward_graph(graph(dx), decompose_forces=True, disable_screening=off)
                for dx in (eps, -eps))
        for k in ("forces", "forces_epc_direct", "forces_latent_electronic"):
            row[k] = dict(dFx_dx=grad(o[k][0,0], holder[0]),
                          fd=(p[k][0,0] - n[k][0,0]).item()/(2*eps))
        out["off" if off else "on"] = row
    m.eval()
    pts, sites, vec = ProbeMesh(a, shape=(3, 3, 3), cutoff=m.config.cutoff).query_flat_indices(np.array([0]))
    probe = (torch.tensor(pts, dtype=torch.long), torch.tensor(sites, dtype=torch.long),
             torch.tensor(vec, dtype=torch.float64), 1)
    for k, r in (("old_positional", m.forward_graph(graph(0), False, False, False, None, probe)),
                 ("keyword", m.forward_graph(graph(0), compute_forces=False, probe_tuple=probe))):
        out[k] = dict(energy=r["energy"].item(), screening=r["energy_screen"].item(),
                      got_density="probe_density" in r)
    return out


def archive():
    w = torch.load(repo / "checkpoints/PxD-ERC-Hyd81.pt", map_location="cpu", weights_only=True)
    with_weights = {k: int(torch.count_nonzero(t)) for k, t in w["bridge"].items()
                    if k.endswith(("q_proj.weight", "p_proj.weight", "phi_to_ctx.weight", "field_to_1o.weight"))}
    return dict(nonzero_elements=with_weights, backbone=w["config"]["backbone_type"],
                decoder=w["config"]["decoder_type"])


with tempfile.TemporaryDirectory() as temp:
    checks = {"ase": cache(), "cli": run_cli(Path(temp)), "active": screened(), "Hyd81": archive()}
args.output.write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n", encoding="utf8")
print("Wrote", args.output.name)
