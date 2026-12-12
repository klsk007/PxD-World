"""Coordinate derivatives of all force terms, with CPU standalone backbone.
python check_hessian.py PATH_TO_REPO --output hessian.json
"""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from ase import Atoms

ap = argparse.ArgumentParser()
ap.add_argument("repo", type=Path)
ap.add_argument("--output", type=Path, required=True)
args = ap.parse_args()
sys.path[:0] = [str(args.repo.resolve() / "src")]
sys.dont_write_bytecode = True
torch.set_num_threads(2)
from pxd_epc import PxDEPCModel, PxDEPCConfig, build_crystal_graph

KEYS = ["forces", "forces_base", "forces_epc_direct", "forces_coeff_feedback",
        "forces_screen_feedback", "forces_latent_electronic"]


def matrices():
    # Break geometric symmetries. Both screening and latent paths are active.
    torch.manual_seed(526)
    m = PxDEPCModel(PxDEPCConfig(flow_steps=2, epc_use_latent=True)).double().eval()
    ref = m.bridge.flow_refiner
    with torch.no_grad():
        ref.hartree.q_proj.weight.normal_(0., .12)
        ref.hartree.p_proj.weight.normal_(0., .12)
        for p in ref.out_proj.values():
            p.weight.normal_(0., .08)
        m.epc_head.bond_out.weight.normal_(0., .12)
        m.epc_head.onsite_out.weight.normal_(0., .08)
    a = Atoms("SH2", positions=[[0.2,0.1,0.],[1.41,.22,.3],[-.16,1.45,.4]],
              cell=[[4.42,0,0],[.68,4.31,0],[.17,.21,4.65]], pbc=True)
    def evaluate(at, grad):
        g = build_crystal_graph(at, dtype=torch.float64)
        g.pos.requires_grad_(grad)
        return m.forward_graph(g, decompose_forces=True, compute_stress=True), g
    o, g = evaluate(a, True)
    n = a.positions.size
    jac = {}
    for k in KEYS:
        jac[k] = np.stack([torch.autograd.grad(y, g.pos, retain_graph=True)[0].detach().numpy().flatten()
                           for y in o[k].flatten()])
    info = dict(edges=g.edge_index.shape[1], E_screen_eV=o["energy_screen"].item(),
                max_asymmetry=float(np.max(np.abs(jac["forces"]-jac["forces"].T))),
                max_translation_sum=float(np.max(np.abs(jac["forces"].reshape(n, -1, 3).sum(axis=1)))),
                max_component_sum_error=float(np.max(np.abs(jac["forces"]-sum(jac[k] for k in KEYS[1:])))),
                max_abs_dF_dR={k: float(np.abs(jac[k]).max()) for k in KEYS}, fd_errors={})
    for h in (1.e-4, 1.e-5):
        fd = {k: np.zeros((n,n)) for k in KEYS}
        for j in range(n):
            vals = []
            for sign in (1., -1.):
                b = a.copy()
                b.positions.flat[j] += sign*h
                v, shifted = evaluate(b, False)
                assert torch.equal(shifted.edge_index, g.edge_index)
                vals.append({k:v[k].detach().cpu().numpy().flatten() for k in KEYS})
            for k in KEYS:
                fd[k][:,j] = (vals[0][k] - vals[1][k])/(2*h)
        info["fd_errors"][str(h)] = {k:float(np.abs(fd[k]-jac[k]).max()) for k in KEYS}
        print("Completed displacement", h, flush=True)
    return info


def cutoff():
    torch.manual_seed(20)
    m = PxDEPCModel().double().eval()
    rows = {}
    for d in (3.9999, 3.999999, 4.000001, 4.0001):
        a = Atoms("H2", positions=[[0,0,0],[d,0,0]], cell=[12.]*3, pbc=True)
        g = build_crystal_graph(a, dtype=torch.float64)
        o = m.forward_graph(g, compute_stress=True)
        rows[str(d)] = dict(edges=g.edge_index.shape[1], energy=o["energy"].item(),
                            energy_base=o["energy_base"].item(), F0x=o["forces"][0,0].item())
    return rows


out = dict(trimer=matrices(), last_edge=cutoff())
args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
