"""Independent data and checkpoint tests. No external weights or VASP required.
python check_workflows.py PATH_TO_REPO --output workflows.json
"""
from pathlib import Path
import argparse
import contextlib
import io
import json
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from ase import Atoms
from ase.io import write

parser = argparse.ArgumentParser()
parser.add_argument("repo", type=Path)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
repo = args.repo.resolve()
sys.path[:0] = [str(repo / "src"), str(repo / "scripts")]
sys.dont_write_bytecode = True
torch.set_num_threads(2)

from pxd_epc import PxDEPCModel, PxDEPCConfig, build_crystal_graph
from pxd_epc.trainer import (HydrideSample, load_samples_from_manifest, validate_samples_dataset,
                             AsymmetricEPCTrainer, EPCTrainConfig)
from pxd_epc.vasp_io import write_chgcar, read_chgcar
import run_hydride_ablation as abl


def h2(d):
    return Atoms("H2", positions=[[0,0,0],[d,0,0]], cell=[6]*3, pbc=True)


def density(t):
    torch.manual_seed(10)
    m = PxDEPCModel().eval()
    at = Atoms("SH3", positions=[[0,0,0],[1.35,0,0],[0,1.35,.1],[.13,.1,1.3]],
               cell=[6.]*3, pbc=True)
    shape = (4,4,4)
    write_chgcar(t/"CHGCAR", at, np.full(shape, 9./at.get_volume()))
    np.savez(t/"rho.npz", deformation_density=np.zeros(shape))
    _, density = read_chgcar(t/"CHGCAR")
    results = {"integrated_electrons":float(density.mean()) * at.get_volume()}
    for name, kw in (("implicit",{}), ("explicit",{"nelect":9.})):
        manifest = t/"frames.json"
        row = dict(id="S", chgcar="CHGCAR", deform_npz="rho.npz", split="val", **kw)
        manifest.write_text(json.dumps([row]), encoding="utf8")
        samples = load_samples_from_manifest(manifest)
        res = abl.evaluate_full_benchmark(m, samples)
        results[name] = dict(nelect=samples[0].nelect, error_pct=res["E_rho_pct"])
    results["ratio"] = results["implicit"]["error_pct"]/results["explicit"]["error_pct"]
    return results


def references(t):
    grid = (4,4,4)
    write_chgcar(t/"CHGCAR", h2(1.), np.full(grid, 2./216.))
    np.savez(t/"rho.npz", deformation_density=np.zeros(grid))
    write(t/"b.vasp", h2(1.04), format="vasp")
    write(t/"v.vasp", h2(1.06), format="vasp")
    frames = [dict(id="A_ref", chgcar="CHGCAR", deform_npz="rho.npz", nelect=2.),
              dict(id="A_mode_01", structure="b.vasp", ref_id="A_ref",
                   forces=[[.2,0,0],[-.2,0,0]]),
              dict(id="V", structure="v.vasp", split="val", energy=-1.)]
    f = t/"paired.json"
    f.write_text(json.dumps(frames), encoding="utf8")
    samples = load_samples_from_manifest(f)
    validate_samples_dataset(samples)
    out = {"before_strip":"accepted"}
    for arm in ("1","2"):
        dest = t/("arm"+arm)
        argv = ["run_hydride_ablation.py","--manifest",str(f),"--arms",arm,
                "--epochs","1","--out-dir",str(dest),"--device","cpu"]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            try:
                abl.main()
                out[arm] = "accepted"
            except (RuntimeError,ValueError) as exc:
                out[arm] = str(exc)
    return out


def serial(t):
    """Isolate EqV3 checkpoint merging with one parameter. No production inference."""
    class Scalar(nn.Module):
        def __init__(self, train_mode, **kwargs):
            super().__init__()
            self.model = nn.Linear(1,1,bias=False)
            nn.init.ones_(self.model.weight)
            self.model.requires_grad_(train_mode != "frozen")

    base = t/"base.bin"
    base.write_bytes(b"scalar placeholder")
    a,b,c = [t/k for k in ("tuned.pt","original.pt","saved.pt")]
    def val(model):
        return model.backbone.model.weight.item()
    def fresh(p):
        return PxDEPCModel.from_checkpoint(p, eqv3_checkpoint=base,
            config_overrides={"eqv3_train_mode":"frozen"})

    with patch("pxd_epc.model.EqV3DifferentiableBackbone", Scalar):
        m = PxDEPCModel(PxDEPCConfig(backbone_type="eqv3", eqv3_train_mode="top_blocks"),
                        eqv3_checkpoint=base)
        with torch.no_grad():
            m.backbone.model.weight.fill_(2.)
        m.save_checkpoint(a)
        PxDEPCModel(PxDEPCConfig(backbone_type="eqv3", eqv3_train_mode="frozen"),
                    eqv3_checkpoint=base).save_checkpoint(b)
        x = fresh(a)
        out = dict(load_A=val(x), fresh_B=val(fresh(b)))
        x.load_epc_checkpoint(b)
        out["in_place_B_after_A"] = val(x)
        x.save_checkpoint(c)
        out["after_resave"] = val(fresh(c))
    return out


def missing(t):
    torch.manual_seed(13)
    p = t/"complete.pt"
    m = PxDEPCModel()
    m.save_checkpoint(p)
    state = torch.load(p, weights_only=True, map_location="cpu")
    result = {}
    g = build_crystal_graph(h2(1.))
    for k in ("dos_head","standalone_backbone"):
        broken = t/(k + ".pt")
        torch.save({a:b for a,b in state.items() if a != k}, broken)
        for overrides in [None, {"flow_steps":2}]:
            name = k + ("_override" if overrides else "_default")
            try:
                vals = []
                for _ in range(2):
                    model = PxDEPCModel.from_checkpoint(broken, config_overrides=overrides)
                    vals.append(model.eval().forward_graph(g, compute_forces=False)["dos_ef"].item())
                result[name] = vals
            except ValueError as exc:
                result[name] = str(exc).replace(str(broken),broken.name)
    return result


def bad_gradient(t):
    """Deliberately inject a nonfinite backward tensor. This is a failure simulation."""
    result = {}
    for poison in (False, True):
        torch.manual_seed(20)
        m = PxDEPCModel()
        sample = HydrideSample("train", h2(1.), energy=-1.,
                                forces=np.array([[.2,0,0],[-.2,0,0]]))
        trainer = AsymmetricEPCTrainer(m, [sample], EPCTrainConfig(epochs=1))
        path = t/("fault.pt" if poison else "ok.pt")
        if poison:
            m.epc_head.bond_out.weight.register_hook(lambda grad: torch.full_like(grad,float("nan")))
        with contextlib.redirect_stdout(io.StringIO()):
            hist = trainer.fit(save_path=path)
        state = torch.load(path, weights_only=True, map_location="cpu")
        result["injected" if poison else "normal"] = dict(loss=hist[0]["loss"],
            nonfinite_tensors={k:sum(not torch.isfinite(v).all().item() for v in state[k].values())
                               for k in ("bridge","standalone_backbone","epc_head")})
    return result


def suite(t):
    from collections import Counter
    from hashlib import sha256
    from ase.io import read
    import generate_hydride_vasp_suite as gen

    root = t/"generated"
    p = root/"groups"/"H3S_140GPa"/"rattle_chg_01"/"POSCAR"
    out = {}
    for seed in (20261211,320):
        argv = ["generate_hydride_vasp_suite.py","--out-dir",str(root),"--potcar-dir",str(t/"absent"),
                "--seed",str(seed)]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            gen.main()
        rows = json.loads((root/"suite_index.json").read_text(encoding="utf8"))
        frames = [HydrideSample(r["id"], read(root/"groups"/r["group"]/r["sub"]/"POSCAR",
                                             format="vasp"), ref_id=r["ref_id"],split=r["split"])
                  for r in rows]
        validate_samples_dataset(frames)
        out[str(seed)] = dict(split=dict(Counter(s.split for s in frames)),
                              example_sha256=sha256(p.read_bytes()).hexdigest(),
                              example_complete=(p.parent/"COMPLETE").exists(),
                              group_complete=(p.parent.parent/"GROUP_COMPLETE").exists())
        if seed==20261211:
            (p.parent/"COMPLETE").touch()
            (p.parent.parent/"GROUP_COMPLETE").touch()
    return out


with tempfile.TemporaryDirectory() as d:
    tmp = Path(d)
    out = {}
    for case in (density, references, serial, missing, bad_gradient, suite):
        print("Checking", case.__name__, flush=True)
        out[case.__name__] = case(tmp)
args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf8")
