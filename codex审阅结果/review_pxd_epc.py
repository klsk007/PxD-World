"""Run local diagnostics on a trusted checkout of klsk007/PxD-EPC at v0.1.0.

python review_pxd_epc.py PATH_TO_REPO --output observations.json
Requires the project's CPU dependencies and spglib. No DFT jobs, network or
edits to the source tree. Only the refiner test uses Hyd81 neural weights.
The other neural tests use the bundled standalone model or explicit inputs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import ase
from ase import Atoms
import e3nn
import numpy as np
import scipy
import spglib
import torch

sys.dont_write_bytecode = True
torch.set_num_threads(2)


def refiner_check(ckpt):
    from pxd_epc.flow_epc import ScreenedEquivariantFlowRefiner
    from pxd_epc.graph import build_crystal_graph
    from generate_hydride_vasp_suite import build_h3s_im3m

    a, u = build_h3s_im3m(2.98)
    a.positions += 0.085 * u
    graph = build_crystal_graph(a, dtype=torch.float64)
    pos, cell, _, vec = graph.deformed_geometry()
    prefix = "flow_refiner."
    sd = {k[len(prefix):]: v for k, v in ckpt["bridge"].items() if k.startswith(prefix)}
    ref = ScreenedEquivariantFlowRefiner().double()
    ref.load_state_dict(sd, strict=True)
    params = dict(ref.named_parameters())
    keys = ("hartree.q_proj.weight", "hartree.p_proj.weight",
            "phi_to_ctx.weight", "field_to_1o.weight")
    torch.manual_seed(2026)
    h0 = torch.randn(len(a), 842, dtype=pos.dtype) * ref.scale
    h0[:, :64] += ref.centers[graph.z]
    h0[:, 64:128] = 0
    probe = torch.randn_like(h0)

    def get_state():
        ref.zero_grad(set_to_none=True)
        h1, info = ref(h0, graph.z, pos, cell, graph.edge_index, vec)
        screening = info["screening"]
        loss = ((h1 / ref.scale) * probe).mean() + screening["energy"]
        loss.backward()
        return h1.detach(), {
            "nonzero_weights": {k: int(torch.count_nonzero(params[k])) for k in keys},
            "abs_max_grads": {k: float(params[k].grad.abs().max()) for k in keys},
            "screen_eV": screening["energy"].item(),
            "max_abs_q": screening["charges"].detach().abs().max().item(),
            "max_abs_p": screening["dipoles_cart"].detach().abs().max().item(),
        }

    base, before = get_state()
    # In-memory intervention only. Both charge and dipole readouts stay zero.
    with torch.no_grad():
        for k in keys[2:]:
            params[k].normal_(0.0, 0.01)
    alternative, after = get_state()
    return {"as_released": before, "only_field_injection_reinitialized": after,
            "max_abs_h1_change_before_training": float((alternative - base).abs().max())}


def decomposition_check():
    from pxd_epc import PxDEPCModel, build_crystal_graph
    from generate_hydride_vasp_suite import build_h3s_im3m

    torch.manual_seed(13)
    model = PxDEPCModel().double().train()
    with torch.no_grad():
        # The only active correction depends on scalar hidden features, not coeff.
        model.epc_head.onsite_mlp[0].weight[:, :24].zero_()
        model.epc_head.onsite_out.weight.normal_(0, 0.1)
        model.epc_head.bond_out.weight.zero_()
    a, u = build_h3s_im3m(2.98)
    a.positions += 0.085 * u
    g = build_crystal_graph(a, dtype=torch.float64)
    out = model.forward_graph(g, compute_forces=True, decompose_forces=True)
    dc = torch.autograd.grad(out["energy"], out["coeff"])[0]
    return {"max_abs_dE_dc": float(dc.abs().max()),
            "reported_feedback_rms_eV_per_A":
                float(out["forces_density_feedback"].detach().square().mean().sqrt())}


def sample_check():
    from pxd_epc import PxDEPCModel
    from pxd_epc.trainer import AsymmetricEPCTrainer, EPCTrainConfig, HydrideSample

    torch.manual_seed(9)
    model = PxDEPCModel().train()
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], cell=[9]*3, pbc=True)
    samples = [HydrideSample("partial", atoms, energy=1.0, dos_ef=1.0,
                             deform_density=np.ones((4, 4, 4)), nelect=2),
               HydrideSample("holdout", atoms, split="test", energy=2.0)]
    cfg = EPCTrainConfig(probes_per_step=64)
    try:
        t = AsymmetricEPCTrainer(model, samples, cfg)
        partitions = list(t.train_ids)
    except ValueError as exc:
        partitions = str(exc)
        t = AsymmetricEPCTrainer(model, samples[:1], cfg)
    p = t.prepared["partial"]
    _, probes, _, _ = p.sample_voxels(64, 0, np.random.default_rng(9), t.dev, t.dtype)
    o = model.forward_graph(p.graph, compute_forces=False, compute_stress=False,
                            probe_tuple=probes)
    result = {"train_ids_including_test_probe": partitions,
              "requires_grad": {k: o[k].requires_grad for k in ("energy", "probe_density", "dos_ef")}}
    before = {k: p.detach().clone() for k, p in model.named_parameters()}
    result["partial_step_loss"] = t.step_sample("partial")["loss"]
    result["changed_parameter_tensors"] = sum(
        not torch.equal(p, before[k]) for k, p in model.named_parameters())
    t.cfg.anchor_weight = 0
    try:
        t.step_sample("partial")
        result["without_anchor"] = "completed"
    except RuntimeError as exc:
        result["without_anchor"] = str(exc)
    return result


def cache_check():
    from pxd_epc import PxDEPCModel
    from pxd_epc.trainer import AsymmetricEPCTrainer, EPCTrainConfig, HydrideSample

    # Two records with identical geometry and identical targets. A same-parameter
    # difference of predictions must be zero independent of the parameter values.
    torch.manual_seed(15)
    model = PxDEPCModel().train()
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], cell=[9]*3, pbc=True)
    f = np.array([[0.25, 0, 0], [-0.25, 0, 0]])
    rho = np.zeros((3, 3, 3))
    frames = [HydrideSample(key, atoms.copy(), forces=f, deform_density=rho,
                            nelect=2, ref_id=rid)
              for key, rid in (("ref", None), ("duplicate", "ref"))]
    trainer = AsymmetricEPCTrainer(model, frames, EPCTrainConfig(probes_per_step=27))
    trainer.refresh_reference_cache()
    trainer.step_sample("ref")
    observed = trainer.step_sample("duplicate")
    return {"expected_both": 0, "delta_force_mae_eV_per_A": observed["delta_force_mae"],
            "delta_density_pct": observed["delta_density_pct"]}


def supercell_check():
    from pxd_epc.screening import COULOMB_EV_A, ScreenedHartreeLayer

    solver = ScreenedHartreeLayer().double()
    dtype = torch.float64
    pos = torch.tensor([[0.4, 0.3, 0.2], [1.5, 1.0, 1.2]], dtype=dtype)
    charge = torch.tensor([0.3, -0.3], dtype=dtype)
    out = {}
    for repeats in (1, 2, 3):
        cell = torch.diag(torch.tensor([3.0 * repeats, 3.0, 3.0], dtype=dtype))
        sites = torch.cat([pos + pos.new_tensor([3.0 * j, 0, 0]) for j in range(repeats)])
        q = charge.repeat(repeats)
        e = solver.solve_electrostatics(q, torch.zeros_like(sites), pos.new_tensor(1.3),
                                       sites, cell)["energy"]
        gv, gn, w, vol = solver._reciprocal_vectors(cell)
        kernel = (4 * torch.pi * COULOMB_EV_A / vol * w *
                  torch.exp(-solver.smearing**2 * gn.square()) / (gn.square() + 1.3**2))
        structure_factor = (q * torch.exp(-1j * (gv @ sites.T))).sum(dim=1)
        raw = 0.5 * (kernel * structure_factor.abs().square()).sum()
        diagonal = 0.5 * kernel.sum() * q.square().sum()
        out[f"{repeats}x1x1_eV_per_primitive_cell"] = {
            "raw": raw.item() / repeats, "diagonal": diagonal.item() / repeats,
            "returned": e.item() / repeats}
    return out


def interface_check(weights):
    from pxd_epc import PxDEPCConfig, PxDEPCModel, build_crystal_graph

    torch.manual_seed(8)
    model = PxDEPCModel(PxDEPCConfig(flow_steps=2), device="cpu").eval()
    graph = build_crystal_graph(Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]],
                                     cell=[9]*3, pbc=True))
    result = {}
    for name, run in (
        ("decompose_without_forces", lambda: model.forward_graph(
            graph, compute_forces=False, decompose_forces=True)),
        ("standalone_loading_hyd81", lambda: model.load_epc_checkpoint(weights)),
    ):
        try:
            run()
            result[name] = "completed"
        except (RuntimeError, ValueError, KeyError) as exc:
            result[name] = f"{type(exc).__name__} {str(exc).splitlines()[0]}"
    return result


def mesh_check():
    from pxd_epc.graph import ProbeMesh

    a = Atoms("H", positions=[[0.4, 0, 0]], cell=[12.6]*3, pbc=True)
    shape = (12, 12, 12)
    indices = [(4, 0, 0), (9, 2, 0)]
    flat = np.ravel_multi_index(np.array(indices).T, shape)
    selected, _, _ = ProbeMesh(a, shape, 4.0).query_flat_indices(flat)
    delta = np.array(indices) / np.array(shape) - a.get_scaled_positions()[0]
    d = np.linalg.norm((delta - np.rint(delta)) @ a.cell.array, axis=1)
    return [{"grid_index": ix, "true_distance_A": float(d[j]),
             "expected": bool(d[j] <= 4.0), "actual": j in selected}
            for j, ix in enumerate(indices)]


def symmetry_check():
    import generate_hydride_vasp_suite as gen

    results = {}
    for name, builder, lattice in [
        ("H3S", gen.build_h3s_im3m, [3.08, 2.98, 2.91]),
        ("CaH6", gen.build_cah6_im3m, [3.62, 3.52, 3.44]),
        ("LaH10", gen.build_lah10_fm3m_prim, [5.18, 5.08, 4.99]),
    ]:
        rows = {"ref": Counter(), "displaced": Counter()}
        for a in lattice:
            atoms, mode = builder(a)
            for amplitude in [0, 0.025, 0.055, 0.085]:
                x = gen.apply_zero_drift_displacement(atoms, amplitude * mode)
                sg = spglib.get_spacegroup((x.cell.array, x.get_scaled_positions(), x.numbers),
                                          symprec=1e-4)
                rows["displaced" if amplitude else "ref"][sg] += 1
        results[name] = rows
    return results


def archive_check(repo):
    files = sorted((repo / "benchmarks" / "hydride_117_ablation").glob("res_arm*.json"))
    arms = {p.stem: json.loads(p.read_text(encoding="utf8")) for p in files}
    stats = {k: {metric: v[metric] for metric in ("force_mae_meV_A", "delta_force_mae_meV_A",
              "E_rho_pct", "dos_ef_mae_per_atom")} for k, v in arms.items()}
    modes = arms["res_arm3"]["optical_mode_decomposition"]
    return {"metrics": stats, "screen_energy_eV": [m["energy_screen_eV"] for m in modes],
            "feedback_to_direct_rms_ratios":
               {m["id"]: m["density_feedback_f_rms_eV_A"] / m["epc_direct_f_rms_eV_A"] for m in modes}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.path[:0] = [str(repo / "src"), str(repo / "scripts")]
    weights = repo / "checkpoints" / "PxD-ERC-Hyd81.pt"
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    if sha != "7494d6157fbb6a30b3112aa79ee26e4c3f1214ac931a314765d9b94ef900932d":
        raise ValueError("Expected the v0.1.0 Hyd81 checkpoint. SHA-256 mismatch.")
    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    result = {"checkpoint_sha256": sha, "checkpoint_config": ckpt["config"],
              "environment": {mod.__name__: mod.__version__ for mod in
                              (torch, np, ase, scipy, e3nn, spglib)},
              "archive": archive_check(repo), "space_groups": symmetry_check(),
              "probes": mesh_check(), "screen_energy_controlled_input": supercell_check(),
              "hyd81_refiner_synthetic_input": refiner_check(ckpt),
              "hidden_only_counterexample": decomposition_check(), "training": sample_check(),
              "identical_pair_after_one_update": cache_check(), "interface": interface_check(weights)}
    raw = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.write_text(raw + "\n", encoding="utf8")
    print(raw)


if __name__ == "__main__":
    main()
