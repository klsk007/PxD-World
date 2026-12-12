"""Read-only review of a trusted PxD-EPC checkout. Does not launch VASP or use a network.

python verify_revision.py PATH_TO_REPOSITORY --output observations.json
Requires the package's base dependencies. All toy checkpoints live in a temporary directory.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

from ase import Atoms
from ase.io import write
import numpy as np
import torch

sys.dont_write_bytecode = True
torch.set_num_threads(2)


def command_line(repo, tmp):
    from run_hydride_ablation import apply_group_holdout, load_samples_from_manifest

    entries = []
    for i, (group, split) in enumerate([("A_100GPa", "train"), ("B_110GPa", "val"),
                                        ("C_120GPa", "test")]):
        a = Atoms("H2", positions=[[0, 0, 0], [0.9 + i * 0.05, 0, 0]], cell=[8] * 3, pbc=True)
        file = tmp / f"frame{i}.extxyz"
        write(file, a)
        entries.append(dict(id=group + "_ref", split=split, structure=file.name,
                            forces=[[0.2, 0, 0], [-0.2, 0, 0]], energy=-1.0))
    manifest = tmp / "manifest.json"
    manifest.write_text(json.dumps(entries), encoding="utf8")
    samples = load_samples_from_manifest(manifest)

    def partitions(v, t):
        try:
            return {s.sample_id: s.split for s in apply_group_holdout(samples, v, t)}
        except ValueError as e:
            return str(e)

    dest = tmp / "smoke"
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2",
               MKL_NUM_THREADS="2", PYTHONUTF8="1")
    env["PYTHONPATH"] = os.pathsep.join([str(repo / "src"), env.get("PYTHONPATH", "")])
    cmd = [sys.executable, str(repo / "scripts/run_hydride_ablation.py"),
           "--manifest", str(manifest), "--out-dir", str(dest), "--device", "cpu",
           "--epochs", "1", "--arms", "1", "--val-groups", "B_110GPa"]
    p = subprocess.run(cmd, env=env, cwd=tmp, capture_output=True, encoding="utf8")
    path = dest / "res_arm1.json"
    res = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
    return {"manifest": {s.sample_id: s.split for s in samples},
            "val_only": partitions({"B_110GPa"}, set()),
            "test_only": partitions(set(), {"C_120GPa"}),
            "typo_test": partitions({"B_110GPa"}, {"C_121GPa"}),
            "both": partitions({"B_110GPa"}, {"C_120GPa"}),
            "real_arm1_val_only": {
                "split_log": [s for s in p.stdout.splitlines() if s.startswith("Loaded ")],
                "exit_code": p.returncode, "error": p.stderr.strip().splitlines()[-1:] if p.returncode else [],
                "eval_split": res.get("eval_split"), "selected_epoch": res.get("selected_epoch"),
                "output_files": sorted(f.name for f in dest.glob("*"))}}


def screen():
    from pxd_epc import ScreenedHartreeLayer

    def solve(cutoff, repeats, side):
        layer = ScreenedHartreeLayer(g_cutoff=cutoff).double()
        p0 = torch.tensor([[0.4, 0.3, 0.2], [1.5, 1.0, 1.2]], dtype=torch.float64)
        cell = torch.diag(p0.new_tensor([side * repeats, side, side]))
        pos = torch.cat([p0 + p0.new_tensor([side * i, 0, 0]) for i in range(repeats)])
        q = p0.new_tensor([0.3, -0.3]).repeat(repeats)
        res = layer.solve_electrostatics(q, torch.zeros_like(pos), p0.new_tensor(1.3), pos, cell)
        return res["energy"].item() / repeats

    return {"unit": "eV per primitive cell",
            "cutoff_4.5": {str(n): solve(4.5, n, 3.) for n in [1, 2, 3, 32, 33, 65]},
            "cutoff_2.0": {str(n): solve(2., n, 3.) for n in [1, 2, 3]},
            "cutoff_2.0_sides_pi_times_1_plusminus_1e-8":
                [solve(2., 1, np.pi * (1 + d)) for d in [-1e-8, 1e-8]]}


def loading(repo, tmp):
    from pxd_epc import PxDEPCConfig, PxDEPCModel, build_crystal_graph

    torch.manual_seed(310)
    model = PxDEPCModel(PxDEPCConfig(epc_use_latent=False)).eval()
    with torch.no_grad():
        model.epc_head.onsite_out.weight.normal_(0, 0.1)
    a = Atoms("SH3", scaled_positions=[[0, 0, 0], [.5, .02, 0], [0, .5, -.03], [.01, 0, .5]],
              cell=[3.1] * 3, pbc=True)
    graph = build_crystal_graph(a)
    ckpt = tmp / "pure.pt"
    model.save_checkpoint(ckpt)
    original = model.forward_graph(graph, decompose_forces=True)
    auto = PxDEPCModel.from_checkpoint(ckpt).eval().forward_graph(graph, decompose_forces=True)
    wrong = PxDEPCModel().eval()
    try:
        wrong.load_epc_checkpoint(ckpt)
        direct = wrong.forward_graph(graph, decompose_forces=True)
        diff = {"status": "accepted", "abs_energy_difference_eV":
                abs(direct["energy"].item() - original["energy"].item()),
                "max_abs_force_difference_eV_A": (direct["forces"] - original["forces"]).abs().max().item()}
    except ValueError as e:
        diff = {"status": str(e)}
    ref = model.bridge.flow_refiner

    def counts():
        return [torch.count_nonzero(m.weight).item() for m in
                [ref.hartree.q_proj, ref.hartree.p_proj, ref.phi_to_ctx, ref.field_to_1o]]

    warm = {"nonzero_before": counts()}
    try:
        warm["load_return"] = model.load_pxd_bridge_checkpoint(repo / "checkpoints/PxD-ERC-Hyd81.pt")
        warm["nonzero_after"] = counts()
    except (RuntimeError, ValueError) as exc:
        warm["rejected"] = str(exc).splitlines()[0]
    return {"from_checkpoint_abs_energy_difference_eV":
            abs(auto["energy"].item() - original["energy"].item()),
            "direct_load_latent_config_mismatch": diff, "bridge_only_loader_with_hyd81": warm}


def selectors():
    """Keep fit, voxel sampling and shuffle real. Use controlled metrics in place of training."""
    from pxd_epc import PxDEPCModel
    from pxd_epc.trainer import AsymmetricEPCTrainer, EPCTrainConfig, HydrideSample

    result = {}
    for rho in (False, True):
        model = PxDEPCModel()
        a = Atoms("H2", positions=[[0, 0, 0], [0.95, 0, 0]], cell=[8]*3, pbc=True)
        frames = [HydrideSample(str(i), a, energy=-1.,
                  deform_density=np.ones((3, 3, 3)) if rho else None) for i in range(4)]
        cfg = EPCTrainConfig(seed=42, epochs=2, probes_per_step=5,
                             density_weight=5. if rho else 0., delta_density_weight=12. if rho else 0.)
        tr = AsymmetricEPCTrainer(model, frames, cfg)
        seen, saved = [], []

        def sample(sid):
            seen.append(sid)
            prep = tr.prepared[sid]
            if prep.mesh is not None:
                prep.sample_voxels(cfg.probes_per_step, cfg.importance_fraction, tr.rng, tr.dev, tr.dtype)
            return {"loss": 1.0}

        scores = [dict(val_force_mae=0.019, val_density_pct=3.),
                  dict(val_force_mae=0.020, val_density_pct=1.)]
        with patch.object(tr, "step_sample", side_effect=sample), \
             patch.object(tr, "evaluate_validation", side_effect=scores), \
             patch.object(model, "save_checkpoint", side_effect=lambda path, extra: saved.append(extra["epoch"])), \
             contextlib.redirect_stdout(io.StringIO()):
            tr.fit(save_path="mock-only")
        result["with_density" if rho else "without_density"] = {
            "orders": ["".join(seen[:4]), "".join(seen[4:])], "selected_epoch": saved[-1]}
    return result


def component_derivatives():
    from pxd_epc import PxDEPCConfig, PxDEPCModel, build_crystal_graph

    torch.manual_seed(66)
    model = PxDEPCModel(PxDEPCConfig(epc_use_latent=False, flow_steps=0)).double().train()
    with torch.no_grad():
        model.epc_head.bond_out.weight.normal_(0., 0.25)
    a = Atoms("H2", positions=[[0, 0, 0], [1, .3, 0]], cell=[7]*3, pbc=True)
    g = build_crystal_graph(a, dtype=torch.float64)
    w = model.decoder.self_proj[0].weight
    idx = 11
    keys = ["forces", "forces_epc_direct", "forces_coeff_feedback", "forces_latent_electronic"]

    def forward():
        out = model.forward_graph(g, compute_forces=True, decompose_forces=True)
        return {k: out[k][0, 0] for k in keys}

    start = forward()
    result = {}
    for key in keys:
        grad = torch.autograd.grad(start[key], w, retain_graph=True, allow_unused=True)[0]
        result[key] = {"value_eV_A": start[key].item(),
                       "autograd": None if grad is None else grad.flatten()[idx].item()}
    original, eps = w.flatten()[idx].item(), 1e-5
    def displaced(sign):
        with torch.no_grad():
            w.view(-1)[idx] = original + sign * eps
        return {k: v.item() for k, v in forward().items()}
    plus, minus = displaced(+1), displaced(-1)
    for key in keys:
        result[key]["central_difference"] = (plus[key] - minus[key]) / (2 * eps)
    return result


def data_checks(tmp):
    from pxd_epc import PxDEPCModel
    from pxd_epc.trainer import (HydrideSample, AsymmetricEPCTrainer,
                                 EPCTrainConfig, load_samples_from_manifest)
    from pxd_epc.vasp_io import write_chgcar
    from run_hydride_ablation import evaluate_full_benchmark

    torch.manual_seed(25)
    result = {}
    model = PxDEPCModel()
    a = Atoms("H2", positions=[[0, 0, 0], [1., 0, 0]], cell=[8]*3, pbc=True)
    b = a.copy()
    b.positions[1, 0] = 1.25
    zero = np.zeros((2, 3), dtype=np.float32)
    grid = np.zeros((3, 3, 3), dtype=np.float32)
    write(tmp / "a.extxyz", a)
    write_chgcar(tmp / "CHGCAR", b, grid)
    np.savez(tmp / "grid.npz", deformation_density=grid)
    manifest = tmp / "pairs.json"
    manifest.write_text(json.dumps([dict(id="mixed", structure="a.extxyz", chgcar="CHGCAR",
        deform_npz="grid.npz", forces=[[.2, 0, 0], [-.2, 0, 0]])]), encoding="utf8")
    try:
        r = load_samples_from_manifest(manifest)[0]
        result["structure_and_chgcar"] = {"structure_distance_A": 1., "chgcar_distance_A": 1.25,
            "loaded_distance_A": r.atoms.get_distance(0, 1), "loaded_Fx": float(r.forces[0, 0])}
    except ValueError as e:
        result["structure_and_chgcar"] = str(e)

    ref = HydrideSample("A_ref", a, forces=zero, deform_density=grid, nelect=2.)
    c = b.copy()
    c.numbers[0] = 2
    for name, atoms, rho in [("different_species", c, grid), ("grid_mismatch", b, np.zeros((4,4,4)))]:
        other = HydrideSample("A_displaced", atoms, forces=zero, ref_id="A_ref",
                              deform_density=rho, nelect=2.)
        try:
            trainer = AsymmetricEPCTrainer(model, [ref, other], EPCTrainConfig(probes_per_step=5))
            _, metrics = trainer.compute_sample_loss("A_displaced")
            result[name] = {"delta_force_used": "delta_force_mae" in metrics,
                            "delta_density_used": "delta_density_pct" in metrics}
        except ValueError as exc:
            result[name] = str(exc)
        if name == "grid_mismatch":
            other.split = "val"
            try:
                evaluate_full_benchmark(model, [ref, other])
                result["grid_mismatch_eval"] = "completed"
            except (ValueError, RuntimeError) as exc:
                result["grid_mismatch_eval"] = str(exc)

    eq = HydrideSample("A_ref", a, forces=zero)
    same = HydrideSample("A_mode_03", a.copy(), forces=np.array([[1.,0,0],[-1.,0,0]]),
                         split="val", ref_id="A_ref")
    try:
        metrics = evaluate_full_benchmark(model, [eq, same])
        result["zero_displacement"] = {k: metrics[k] for k in
            ("delta_force_mae_meV_A", "mode_stiffness_mae_eV_A2")}
    except ValueError as exc:
        result["zero_displacement"] = str(exc)
    return result


def frozen_flow(repo):
    from pxd_epc import PxDEPCModel
    from pxd_epc.trainer import AsymmetricEPCTrainer, EPCTrainConfig, HydrideSample
    from generate_hydride_vasp_suite import build_h3s_im3m

    torch.manual_seed(42)
    m = PxDEPCModel()
    state = torch.load(repo / "checkpoints/PxD-ERC-Hyd81.pt", map_location="cpu", weights_only=True)
    m.bridge.load_state_dict(state["bridge"])
    for part in (m.bridge, m.decoder, m.epc_head, m.dos_head):
        part.requires_grad_(False)
    a, mode = build_h3s_im3m(2.98)
    a.positions += .085 * mode
    cfg = EPCTrainConfig(density_weight=0., delta_density_weight=0., dos_weight=0., anchor_weight=0.)
    tr = AsymmetricEPCTrainer(m, [HydrideSample("dry", a)], cfg)
    loss, _ = tr.compute_sample_loss("dry")
    if loss.requires_grad:
        loss.backward()
    return {"no_label_loss": loss.item(), "max_abs_backbone_grad": max(
        (p.grad.abs().max().item() for p in m.backbone.parameters() if p.grad is not None), default=0.)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", type=Path)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    repo = args.repo.resolve()
    sys.path[:0] = [str(repo / "src"), str(repo / "scripts")]
    with tempfile.TemporaryDirectory() as tmp:
        results = {"cli": command_line(repo, Path(tmp)), "electrostatics": screen(),
                   "load": loading(repo, Path(tmp)), "controlled_selection": selectors(),
                   "parameter_derivative": component_derivatives(), "data": data_checks(Path(tmp)),
                   "frozen_nonzero_flow_with_standalone": frozen_flow(repo)}
    raw = json.dumps(results, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(raw + "\n", encoding="utf8")
    print(raw)


if __name__ == "__main__":
    main()
