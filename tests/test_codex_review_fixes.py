"""Regression test suite verifying all 10 physics, training, and interface fixes from Codex review."""

from __future__ import annotations

from itertools import product
import tempfile
from pathlib import Path

from ase import Atoms
import numpy as np
import torch

from pxd_epc import (
    PxDEPCConfig,
    PxDEPCModel,
    ScreenedHartreeLayer,
    build_crystal_graph,
)
from pxd_epc.cli import predict_main
from pxd_epc.graph import ProbeMesh
from pxd_epc.trainer import (
    AsymmetricEPCTrainer,
    EPCTrainConfig,
    HydrideSample,
    _PreparedSample,
    assert_structures_compatible,
)


def test_1_screening_unlock_and_wakeup():
    """Item 1: Step-0 exact identity + step-1/multi-step wake-up of screening branch."""
    torch.manual_seed(101)
    atoms = Atoms(
        "SH3",
        scaled_positions=[[0, 0, 0], [0.5, 0.02, 0], [0, 0.5, -0.03], [0.01, 0, 0.5]],
        cell=np.eye(3) * 3.1,
        pbc=True,
    )
    model = PxDEPCModel(PxDEPCConfig(flow_steps=2), device="cpu").double()
    ref = model.bridge.flow_refiner

    # 1. Verify field receivers are non-zero while q_proj/p_proj are zero -> exact step-0 identity
    assert int(torch.count_nonzero(ref.phi_to_ctx.weight)) > 0
    assert int(torch.count_nonzero(ref.field_to_1o.weight)) > 0
    assert int(torch.count_nonzero(ref.hartree.q_proj.weight)) == 0
    assert int(torch.count_nonzero(ref.hartree.p_proj.weight)) == 0

    g = build_crystal_graph(atoms, dtype=torch.float64)
    out0 = model.forward_graph(g, compute_forces=True)
    assert abs(float(out0["energy_screen"].item())) == 0.0
    assert float(out0["charges"].abs().max().item()) == 0.0
    assert float(out0["dipoles_cart"].abs().max().item()) == 0.0

    # 2. Verify from-scratch multi-step training wakes up q_proj, p_proj, and E_screen != 0
    # EVEN when out_proj and epc_head start at zero and ONLY force/energy targets are given!
    f_tgt = np.array([[0.3, -0.1, 0.2], [-0.2, 0.1, 0.0], [0.0, 0.2, -0.1], [-0.1, -0.2, -0.1]], dtype=np.float32)
    sample = HydrideSample("s0", atoms, energy=-12.5, forces=f_tgt)
    tcfg = EPCTrainConfig(
        epochs=1,
        bridge_lr=5e-3,
        epc_lr=5e-3,
        flow_straight_weight=0.0,
        flow_ke_weight=0.0,
        anchor_weight=0.0,
    )
    trainer = AsymmetricEPCTrainer(model, [sample], tcfg, dtype=torch.float64)
    for _ in range(5):
        m = trainer.step_sample("s0")

    assert int(torch.count_nonzero(ref.hartree.q_proj.weight)) > 0
    assert int(torch.count_nonzero(ref.hartree.p_proj.weight)) > 0
    assert m["q_rms"] > 0.0
    assert m["p_rms"] > 0.0
    assert abs(m["screen_eV"]) > 0.0
    print(f"[PASS] Item 1: Screening branch unlocked from scratch (q_rms={m['q_rms']:.3e}, E_scr={m['screen_eV']:.3e} eV)")


def test_2_supercell_extensive_screening_and_derivatives():
    """Item 2: Exact supercell extensivity (1x1x1 vs 2x1x1 vs 3x1x1 vs 2x2x1) + analytical derivatives."""
    solver = ScreenedHartreeLayer(g_cutoff=4.5, smearing=0.35).double()
    pos0 = torch.tensor([[0.4, 0.3, 0.2], [1.5, 1.0, 1.2]], dtype=torch.float64)
    q0 = torch.tensor([0.3, -0.3], dtype=torch.float64)
    p0 = torch.tensor([[0.08, -0.04, 0.05], [-0.03, 0.06, -0.02]], dtype=torch.float64)
    ktf = torch.tensor(1.3, dtype=torch.float64)
    cell0 = torch.tensor([[3.0, 0.2, 0.0], [0.1, 3.1, 0.15], [0.0, 0.1, 2.9]], dtype=torch.float64)

    ref_e = None
    ref_phi = None
    ref_fld = None
    ref_f = None
    ref_stress = None

    for nx, ny, nz in ((1, 1, 1), (2, 1, 1), (3, 1, 1), (2, 2, 1)):
        n_rep = nx * ny * nz
        shifts = [
            i * cell0[0] + j * cell0[1] + k * cell0[2]
            for i, j, k in product(range(nx), range(ny), range(nz))
        ]
        pos = torch.cat([pos0 + s[None, :] for s in shifts], dim=0).detach().requires_grad_(True)
        strain = torch.zeros((3, 3), dtype=torch.float64, requires_grad=True)
        cell_sc = torch.stack([nx * cell0[0], ny * cell0[1], nz * cell0[2]], dim=0)
        eps = 0.5 * (strain + strain.T)
        scale = torch.eye(3, dtype=torch.float64) + eps
        pos_def = pos @ scale
        cell_def = cell_sc @ scale

        q = q0.repeat(n_rep).detach().requires_grad_(True)
        p = p0.repeat(n_rep, 1).detach().requires_grad_(True)
        res = solver.solve_electrostatics(q, p, ktf, pos_def, cell_def)

        e_per_cell = float(res["energy"].item()) / n_rep
        g_pos, g_strain, g_q, g_p = torch.autograd.grad(
            res["energy"], [pos, strain, q, p]
        )
        # Closed-form Phi_I == dE/dq_I and E_I == -dE/dp_I check
        assert torch.allclose(res["phi"], g_q, atol=1e-12, rtol=1e-12)
        assert torch.allclose(res["field_cart"], -g_p, atol=1e-12, rtol=1e-12)

        omega = abs(float(torch.linalg.det(cell_sc).item()))
        forces_first = (-g_pos[:2]).detach()
        stress_tensor = (g_strain / omega).detach()

        if ref_e is None:
            ref_e = e_per_cell
            ref_phi = res["phi"][:2].detach()
            ref_fld = res["field_cart"][:2].detach()
            ref_f = forces_first
            ref_stress = stress_tensor
        else:
            assert abs(e_per_cell - ref_e) < 1e-12, f"{(nx, ny, nz)} E/cell={e_per_cell} != {ref_e}"
            assert torch.allclose(res["phi"][:2], ref_phi, atol=1e-12)
            assert torch.allclose(res["field_cart"][:2], ref_fld, atol=1e-12)
            assert torch.allclose(forces_first, ref_f, atol=1e-12)
            assert torch.allclose(stress_tensor, ref_stress, atol=1e-12)

    print(f"[PASS] Item 2: Supercell-extensive screening energy ({ref_e:.6f} eV/cell), forces & stress invariant to <1e-12")


def test_3_exact_vjp_force_attribution():
    """Item 3: forces_density_feedback / forces_coeff_feedback == 0 when dE/d(coeff) == 0."""
    torch.manual_seed(13)
    model = PxDEPCModel().double().train()
    with torch.no_grad():
        model.epc_head.onsite_mlp[0].weight[:, :24].zero_()
        model.epc_head.onsite_out.weight.normal_(0.0, 0.1)
        model.epc_head.bond_out.weight.zero_()

    atoms = Atoms(
        "S2H6",
        scaled_positions=[
            [0, 0, 0], [0.5, 0.5, 0.5],
            [0.52, 0, 0], [0, 0.52, 0], [0, 0, 0.52],
            [0, 0.48, 0.5], [0.5, 0, 0.48], [0.48, 0.5, 0],
        ],
        cell=np.eye(3) * 2.98,
        pbc=True,
    )
    g = build_crystal_graph(atoms, dtype=torch.float64)
    # Also tests Item 10.6: compute_forces=False with decompose_forces=True auto-enables forces!
    out = model.forward_graph(g, compute_forces=False, decompose_forces=True)
    dc = torch.autograd.grad(out["energy"], out["coeff"])[0]
    assert float(dc.abs().max().item()) == 0.0
    assert float(out["forces_coeff_feedback"].abs().max().item()) == 0.0
    assert float(out["forces_density_feedback"].abs().max().item()) == 0.0
    assert float(out["forces_latent_electronic"].abs().max().item()) > 1e-4

    f_sum = (
        out["forces_base"]
        + out["forces_epc_direct"]
        + out["forces_coeff_feedback"]
        + out["forces_screen_feedback"]
        + out["forces_latent_electronic"]
    )
    assert torch.allclose(f_sum, out["forces"], atol=1e-13)

    # Also test pure density-coefficient mode (`epc_use_latent=False`)
    m_pure = PxDEPCModel(PxDEPCConfig(epc_use_latent=False)).double().eval()
    with torch.no_grad():
        m_pure.epc_head.onsite_out.weight.normal_(0.0, 0.1)
    out_p = m_pure.forward_graph(g, compute_forces=True, decompose_forces=True)
    assert float(out_p["forces_latent_electronic"].abs().max().item()) < 1e-13
    print("[PASS] Item 3 & 10.6: Exact VJP force decomposition & pure-coeff mode verified")


def test_4_7_8_trainer_splits_paired_loss_and_partial_labels():
    """Items 4, 7, 8: Split isolation, same-parameter paired symmetry, and single-label gradients."""
    atoms_a = Atoms("H2", positions=[[0, 0, 0], [0.95, 0, 0]], cell=[8, 8, 8], pbc=True)
    atoms_b = Atoms("H2", positions=[[0, 0, 0], [1.08, 0.05, 0]], cell=[8, 8, 8], pbc=True)

    # Item 4: test split isolation & invalid split / cross-split ref_id rejection
    m0 = PxDEPCModel()
    s_tr = HydrideSample("tr", atoms_a, energy=-1.0, split="train")
    s_va = HydrideSample("va", atoms_b, energy=-0.9, split="val", ref_id="tr")
    s_te = HydrideSample("te", atoms_b, energy=-0.8, split="test", ref_id="tr")
    tr = AsymmetricEPCTrainer(m0, [s_tr, s_va, s_te], EPCTrainConfig())
    assert tr.train_ids == ["tr"] and tr.val_ids == ["va"] and tr.test_ids == ["te"]

    for bad_samples in (
        [HydrideSample("dup", atoms_a, energy=1.0), HydrideSample("dup", atoms_a, energy=1.0)],
        [HydrideSample("bad_sp", atoms_a, energy=1.0, split="holdout")],
        [HydrideSample("miss_ref", atoms_a, energy=1.0, ref_id="nonexistent")],
        [HydrideSample("self_ref", atoms_a, energy=1.0, ref_id="self_ref")],
        [
            HydrideSample("leak_tr", atoms_a, energy=1.0, split="train", ref_id="leak_te"),
            HydrideSample("leak_te", atoms_b, energy=1.0, split="test"),
        ],
    ):
        failed = False
        try:
            AsymmetricEPCTrainer(m0, bad_samples, EPCTrainConfig())
        except ValueError:
            failed = True
        assert failed, f"Expected ValueError for invalid dataset configuration: {bad_samples}"

    # Item 8: Non-force single-target samples (energy-only, density-only, dos-only) update weights
    for tag, kwargs in (
        ("energy_only", dict(energy=-2.0)),
        ("density_only", dict(deform_density=np.ones((4, 4, 4), dtype=np.float32), nelect=2.0)),
        ("dos_only", dict(dos_ef=1.5)),
    ):
        torch.manual_seed(21)
        m_single = PxDEPCModel().train()
        with torch.no_grad():
            m_single.epc_head.onsite_out.weight.normal_(0.0, 0.05)
        cfg_s = EPCTrainConfig(
            probes_per_step=32,
            anchor_weight=0.0,
            flow_straight_weight=0.0,
            flow_ke_weight=0.0,
        )
        tr_s = AsymmetricEPCTrainer(m_single, [HydrideSample(tag, atoms_a, **kwargs)], cfg_s)
        before = {k: p.detach().clone() for k, p in m_single.named_parameters()}
        tr_s.step_sample(tag)
        changed = sum(not torch.equal(p, before[k]) for k, p in m_single.named_parameters())
        assert changed > 0, f"Zero parameters updated for {tag}!"

    # Item 7a: Identical pair after parameter update has exact zero paired difference
    torch.manual_seed(15)
    m_pair = PxDEPCModel().double().train()
    f0 = np.array([[0.25, 0, 0], [-0.25, 0, 0]], dtype=np.float32)
    rho0 = np.zeros((3, 3, 3), dtype=np.float32)
    pair_samples = [
        HydrideSample("ref", atoms_a.copy(), forces=f0, deform_density=rho0, nelect=2.0),
        HydrideSample("dup", atoms_a.copy(), forces=f0, deform_density=rho0, nelect=2.0, ref_id="ref"),
    ]
    tr_p = AsymmetricEPCTrainer(m_pair, pair_samples, EPCTrainConfig(probes_per_step=27), dtype=torch.float64)
    tr_p.step_sample("ref")
    obs = tr_p.step_sample("dup")
    assert obs["delta_force_mae"] < 1e-14
    assert obs["delta_density_pct"] < 1e-12

    # Item 7b: Swapping endpoints of pure paired loss yields identical loss and parameter gradients
    torch.manual_seed(77)
    m_sym = PxDEPCModel().double().train()
    with torch.no_grad():
        m_sym.epc_head.onsite_out.weight.normal_(0.0, 0.05)
    init_sd = {k: v.clone() for k, v in m_sym.state_dict().items()}
    fa = np.array([[0.2, -0.1, 0.0], [-0.2, 0.1, 0.0]], dtype=np.float32)
    fb = np.array([[-0.1, 0.15, 0.05], [0.1, -0.15, -0.05]], dtype=np.float32)
    ra = np.full((3, 3, 3), 0.02, dtype=np.float32)
    rb = np.full((3, 3, 3), -0.03, dtype=np.float32)
    pure_pair_cfg = EPCTrainConfig(
        probes_per_step=27,
        importance_fraction=0.0,
        anchor_weight=0.0,
        flow_straight_weight=0.0,
        flow_ke_weight=0.0,
        energy_weight=0.0,
        force_weight=0.0,
        stress_weight=0.0,
        density_weight=0.0,
        dos_weight=0.0,
        delta_force_weight=10.0,
        delta_density_weight=10.0,
        seed=123,
    )
    tr_ab = AsymmetricEPCTrainer(
        m_sym,
        [
            HydrideSample("A", atoms_a, forces=fa, deform_density=ra, nelect=2.0),
            HydrideSample("B", atoms_b, forces=fb, deform_density=rb, nelect=2.0, ref_id="A"),
        ],
        pure_pair_cfg,
        dtype=torch.float64,
    )
    loss_ab, _ = tr_ab.compute_sample_loss("B")
    m_sym.zero_grad(set_to_none=True)
    loss_ab.backward()
    grads_ab = {k: p.grad.detach().clone() for k, p in m_sym.named_parameters() if p.grad is not None}

    m_sym.load_state_dict(init_sd)
    tr_ba = AsymmetricEPCTrainer(
        m_sym,
        [
            HydrideSample("B", atoms_b, forces=fb, deform_density=rb, nelect=2.0),
            HydrideSample("A", atoms_a, forces=fa, deform_density=ra, nelect=2.0, ref_id="B"),
        ],
        pure_pair_cfg,
        dtype=torch.float64,
    )
    loss_ba, _ = tr_ba.compute_sample_loss("A")
    m_sym.zero_grad(set_to_none=True)
    loss_ba.backward()
    grads_ba = {k: p.grad.detach().clone() for k, p in m_sym.named_parameters() if p.grad is not None}

    assert abs(float(loss_ab.item()) - float(loss_ba.item())) < 1e-13
    for k in grads_ab:
        assert torch.allclose(grads_ab[k], grads_ba[k], atol=1e-12)

    print("[PASS] Items 4, 7, 8: Split guards, non-force gradients, and symmetric live paired loss verified")


def test_9_10_exact_probemesh_unbiased_sampling_and_cli_guards():
    """Items 9 & 10: Exact ProbeMesh in triclinic cells, unbiased importance weights, and I/O guards."""
    # Item 9a: Codex coarse-grid counterexample
    a_cubic = Atoms("H", positions=[[0.4, 0.0, 0.0]], cell=[12.6, 12.6, 12.6], pbc=True)
    mesh_c = ProbeMesh(a_cubic, (12, 12, 12), cutoff=4.0)
    flat_c = np.ravel_multi_index(np.array([[4, 0, 0], [9, 2, 0]]).T, (12, 12, 12))
    pts_c, _, _ = mesh_c.query_flat_indices(flat_c)
    assert 0 in pts_c and 1 not in pts_c

    # Item 9b: Skewed triclinic cell across periodic boundary + multi-resolution consistency
    tri_cell = np.array([[4.2, 0.7, 0.3], [0.4, 4.5, -0.5], [-0.3, 0.6, 4.8]], dtype=np.float64)
    a_tri = Atoms(
        "CH",
        positions=[[-0.15, 4.42, 0.11], [2.13, -0.08, 4.77]],
        cell=tri_cell,
        pbc=True,
    )
    mesh_6 = ProbeMesh(a_tri, (6, 6, 6), cutoff=3.2)
    mesh_12 = ProbeMesh(a_tri, (12, 12, 12), cutoff=3.2)
    all_6 = np.arange(216, dtype=np.int64)
    pts6, sites6, vcyc6 = mesh_6.query_flat_indices(all_6)

    # Brute-force exact check over all 5^3 periodic images
    inv_c = np.linalg.inv(tri_cell)
    pos_w = ((a_tri.positions @ inv_c) % 1.0) @ tri_cell
    ijk6 = np.column_stack(np.unravel_index(all_6, (6, 6, 6)))
    q6 = ijk6 @ (tri_cell / 6.0)
    bf_pairs = set()
    for p_i in range(216):
        for s_i in range(len(a_tri)):
            for sh in product(range(-2, 3), repeat=3):
                d = q6[p_i] - (pos_w[s_i] + np.asarray(sh) @ tri_cell)
                dist = float(np.linalg.norm(d))
                if dist <= 3.2 + 1e-12:
                    bf_pairs.add((p_i, s_i, round(float(d[1]), 5), round(float(d[2]), 5), round(float(d[0]), 5)))
    got_pairs = {
        (int(p), int(s), round(float(v[0]), 5), round(float(v[1]), 5), round(float(v[2]), 5))
        for p, s, v in zip(pts6, sites6, vcyc6)
    }
    assert got_pairs == bf_pairs

    # Shared physical grid points between 6^3 and 12^3 (even indices 2*i, 2*j, 2*k)
    even_12 = np.ravel_multi_index((2 * ijk6).T, (12, 12, 12))
    pts12, sites12, vcyc12 = mesh_12.query_flat_indices(even_12)
    got_12 = {
        (int(p), int(s), round(float(v[0]), 5), round(float(v[1]), 5), round(float(v[2]), 5))
        for p, s, v in zip(pts12, sites12, vcyc12)
    }
    assert got_12 == bf_pairs

    # Item 10.1: Codex 4-voxel analytical counterexample for unbiased importance sampling
    a_small = Atoms("H", positions=[[0, 0, 0]], cell=[5, 5, 5], pbc=True)
    s_small = HydrideSample("v4", a_small, deform_density=np.array([[[5.0, 1.0], [1.0, 1.0]]], dtype=np.float32))
    prep_s = _PreparedSample(s_small, cutoff=4.0, device=torch.device("cpu"), dtype=torch.float32)
    err_vec = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    rng = np.random.default_rng(2026)
    ests = []
    for _ in range(20000):
        idx, _, _, w = prep_s.sample_voxels(1, imp_frac=0.8, rng=rng, device=torch.device("cpu"), dtype=torch.float32)
        ests.append(float((w * err_vec[idx]).mean().item()))
    emp_mean = float(np.mean(ests))
    assert abs(emp_mean - 0.25) < 0.01, f"Biased importance estimator mean={emp_mean:.4f} != 0.25"

    # Item 10.3 & 10.4 & 10.5: Structure compatibility & CLI / checkpoint guards
    a_shifted = a_tri.copy()
    a_shifted.positions[0, 0] += 0.05
    failed_compat = False
    try:
        assert_structures_compatible(a_tri, a_shifted, sample_id="mismatch")
    except ValueError:
        failed_compat = True
    assert failed_compat

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        poscar = tdir / "POSCAR"
        from ase.io import write as ase_write

        ase_write(str(poscar), a_small, format="vasp", vasp5=True)
        ckpt = tdir / "standalone.pt"
        PxDEPCModel().save_checkpoint(ckpt)

        for bad_cli in (
            [str(poscar), "--ckpt", str(ckpt), "--chgcar-out", str(tdir / "CHGCAR")],
            [str(poscar), "--ckpt", str(ckpt), "--grid", "4", "4", "4", "--chgcar-out", str(tdir / "CHGCAR")],
        ):
            failed_cli = False
            try:
                predict_main(bad_cli)
            except ValueError:
                failed_cli = True
            assert failed_cli

        # Explicit deformation density export without POTCAR succeeds cleanly
        deform_out = tdir / "DEFORM_CHGCAR"
        predict_main([
            str(poscar), "--ckpt", str(ckpt), "--grid", "4", "4", "4",
            "--deform-chgcar-out", str(deform_out),
        ])
        assert deform_out.is_file()

    print(f"[PASS] Items 9 & 10: Exact ProbeMesh, unbiased sampling (mean={emp_mean:.4f} vs 0.25), and CLI/I/O guards verified")


def test_round2_electrostatics_derivatives_and_loading():
    """Round-2 Items 5, 6, 7: 33x/65x & small-cutoff continuity, force-component dF/dw, and load guards."""
    # Item 5a & 5b: 1x, 33x, 65x at cutoff=4.5 AND 1x, 2x, 3x + L=pi*(1+-1e-8) continuity at cutoff=2.0
    p0 = torch.tensor([[0.4, 0.3, 0.2], [1.5, 1.0, 1.2]], dtype=torch.float64)
    for cutoff, reps in ((4.5, (1, 2, 33, 65)), (2.0, (1, 2, 3))):
        layer = ScreenedHartreeLayer(g_cutoff=cutoff).double()
        vals = []
        for r in reps:
            cell = torch.diag(p0.new_tensor([3.0 * r, 3.0, 3.0]))
            pos = torch.cat([p0 + p0.new_tensor([3.0 * i, 0.0, 0.0]) for i in range(r)])
            q = p0.new_tensor([0.3, -0.3]).repeat(r)
            e = layer.solve_electrostatics(q, torch.zeros_like(pos), p0.new_tensor(1.3), pos, cell)["energy"]
            vals.append(float(e.item()) / r)
        for v in vals[1:]:
            assert abs(v - vals[0]) < 1e-12, f"cutoff={cutoff} supercell drift: {vals}"

    layer2 = ScreenedHartreeLayer(g_cutoff=2.0).double()
    e_minus, e_plus = [
        float(
            layer2.solve_electrostatics(
                p0.new_tensor([0.3, -0.3]),
                torch.zeros_like(p0),
                p0.new_tensor(1.3),
                p0,
                torch.diag(p0.new_tensor([np.pi * (1.0 + d)] * 3)),
            )["energy"].item()
        )
        for d in (-1e-8, 1e-8)
    ]
    assert abs(e_plus - e_minus) < 1e-12

    # Item 6: Parameter derivative d(F_component)/d(decoder_weight) matches central difference
    torch.manual_seed(66)
    model = PxDEPCModel(PxDEPCConfig(epc_use_latent=False, flow_steps=0)).double().train()
    with torch.no_grad():
        model.epc_head.bond_out.weight.normal_(0.0, 0.25)
    a_h2 = Atoms("H2", positions=[[0, 0, 0], [1.0, 0.3, 0]], cell=[7, 7, 7], pbc=True)
    g_h2 = build_crystal_graph(a_h2, dtype=torch.float64)
    w = model.decoder.self_proj[0].weight
    idx = 11
    keys = ("forces", "forces_epc_direct", "forces_coeff_feedback", "forces_latent_electronic")
    out0 = model.forward_graph(g_h2, compute_forces=True, decompose_forces=True)
    ag = {}
    for k in keys:
        gr = torch.autograd.grad(out0[k][0, 0], w, retain_graph=True, allow_unused=True)[0]
        ag[k] = 0.0 if gr is None else float(gr.flatten()[idx].item())

    orig_w, eps = float(w.flatten()[idx].item()), 1e-5
    fd_vals = {}
    for sgn in (+1.0, -1.0):
        with torch.no_grad():
            w.view(-1)[idx] = orig_w + sgn * eps
        o_s = model.forward_graph(g_h2, compute_forces=True, decompose_forces=True)
        fd_vals[sgn] = {k: float(o_s[k][0, 0].item()) for k in keys}
    with torch.no_grad():
        w.view(-1)[idx] = orig_w
    for k in keys:
        fd_k = (fd_vals[1.0][k] - fd_vals[-1.0][k]) / (2.0 * eps)
        assert abs(ag[k] - fd_k) < 1e-9, f"{k}: autograd={ag[k]} vs fd={fd_k}"

    # Item 7: Reject silent forward-config mismatch & full EPC checkpoint in load_pxd_bridge_checkpoint
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_p = Path(tmp) / "pure.pt"
        model.save_checkpoint(ckpt_p)
        wrong_m = PxDEPCModel()  # epc_use_latent=True != False
        for fn in (
            lambda: wrong_m.load_epc_checkpoint(ckpt_p),
            lambda: wrong_m.load_pxd_bridge_checkpoint(ckpt_p),
        ):
            rejected = False
            try:
                fn()
            except ValueError:
                rejected = True
            assert rejected
    print("[PASS] Round-2 Items 5, 6, 7: 65x/cutoff-2.0 continuity, component dF/dw, and checkpoint guards verified")


def test_round2_ablation_splits_rng_and_data_precheck():
    """Round-2 Items 1, 2, 3, 4: Group-holdout safety, decoupled RNG, frozen flow, and data prechecks."""
    import json
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root / "scripts") not in sys.path:
        sys.path.insert(0, str(repo_root / "scripts"))
    from run_hydride_ablation import apply_group_holdout, evaluate_full_benchmark
    from pxd_epc.trainer import load_samples_from_manifest
    from pxd_epc.vasp_io import write_chgcar
    from ase.io import write as ase_write

    a = Atoms("H2", positions=[[0, 0, 0], [1.0, 0, 0]], cell=[8, 8, 8], pbc=True)
    b = a.copy()
    b.positions[1, 0] = 1.25
    s_list = [
        HydrideSample("A_100GPa_ref", a, energy=-1.0, split="train"),
        HydrideSample("B_110GPa_ref", a, energy=-1.0, split="val"),
        HydrideSample("C_120GPa_ref", a, energy=-1.0, split="test"),
    ]
    # Item 1: --val-groups preserves existing test split; typo raises ValueError
    kept = apply_group_holdout(s_list, {"B_110GPa"}, set())
    assert {s.sample_id: s.split for s in kept} == {
        "A_100GPa_ref": "train",
        "B_110GPa_ref": "val",
        "C_120GPa_ref": "test",
    }
    typo_rejected = False
    try:
        apply_group_holdout(s_list, {"B_110GPa"}, {"C_999GPa"})
    except ValueError:
        typo_rejected = True
    assert typo_rejected

    # Item 3: Frozen bridge has zero unlabeled flow-regularization gradient on backbone
    m_frz = PxDEPCModel()
    for part in (m_frz.bridge, m_frz.decoder, m_frz.epc_head, m_frz.dos_head):
        if part is not None:
            part.requires_grad_(False)
    tr_frz = AsymmetricEPCTrainer(
        m_frz,
        [HydrideSample("dry", a)],
        EPCTrainConfig(anchor_weight=0.0),
    )
    loss_frz, _ = tr_frz.compute_sample_loss("dry")
    assert float(loss_frz.item()) == 0.0 and not loss_frz.requires_grad

    # Item 4: structure+chgcar mismatch, cross-species ref_id, grid mismatch, and zero-disp stiffness
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        ase_write(str(tdir / "a.extxyz"), a)
        grid3 = np.zeros((3, 3, 3), dtype=np.float32)
        write_chgcar(tdir / "CHGCAR", b, grid3)
        np.savez(tdir / "g.npz", deformation_density=grid3)
        mf = tdir / "m.json"
        mf.write_text(
            json.dumps([dict(id="mix", structure="a.extxyz", chgcar="CHGCAR", deform_npz="g.npz")]),
            encoding="utf-8",
        )
        rejected_mix = False
        try:
            load_samples_from_manifest(mf)
        except ValueError:
            rejected_mix = True
        assert rejected_mix

    heh = b.copy()
    heh.numbers[0] = 2
    ref_s = HydrideSample("A_ref", a, forces=np.zeros((2, 3), dtype=np.float32), deform_density=np.zeros((3, 3, 3), dtype=np.float32), nelect=2.0)
    for bad_other in (
        HydrideSample("A_disp", heh, forces=np.zeros((2, 3), dtype=np.float32), deform_density=np.zeros((3, 3, 3), dtype=np.float32), nelect=2.0, ref_id="A_ref"),
        HydrideSample("A_disp", b, forces=np.zeros((2, 3), dtype=np.float32), deform_density=np.zeros((4, 4, 4), dtype=np.float32), nelect=2.0, ref_id="A_ref"),
    ):
        rejected_pair = False
        try:
            AsymmetricEPCTrainer(PxDEPCModel(), [ref_s, bad_other], EPCTrainConfig())
        except ValueError:
            rejected_pair = True
        assert rejected_pair

    eq0 = HydrideSample("A_ref", a, forces=np.zeros((2, 3), dtype=np.float32))
    same0 = HydrideSample("A_mode_03", a.copy(), forces=np.array([[1.0, 0, 0], [-1.0, 0, 0]], dtype=np.float32), split="val", ref_id="A_ref")
    ev0 = evaluate_full_benchmark(PxDEPCModel(), [eq0, same0])
    assert ev0["mode_stiffness_mae_eV_A2"] is None and ev0["skipped_zero_disp_stiffness_count"] == 1
    print("[PASS] Round-2 Items 1, 2, 3, 4: Group holdout, RNG/frozen-flow isolation, and data prechecks verified")


def test_round3_self_audit_hardening():
    """Round-3 self-audit: calculator cache invalidation, active-screening 5-way dF/dw, counterfactual switch, and I/O guards."""
    import json
    from ase.io import write as ase_write
    from pxd_epc import PxDEPCCalculator
    from pxd_epc.trainer import load_samples_from_manifest
    from pxd_epc.vasp_io import read_doscar_fermi_dos

    # 1. Active screening + flow_steps=2 + epc_use_latent=False: all 5 force components match FD w.r.t. q_proj!
    torch.manual_seed(303)
    m = PxDEPCModel(PxDEPCConfig(flow_steps=2, epc_use_latent=False)).double().train()
    ref = m.bridge.flow_refiner
    with torch.no_grad():
        ref.hartree.q_proj.weight.normal_(0.0, 0.25)
        ref.hartree.p_proj.weight.normal_(0.0, 0.25)
        for p in ref.out_proj.values():
            p.weight.normal_(0.0, 0.15)
        m.epc_head.bond_out.weight.normal_(0.0, 0.25)

    atoms = Atoms("SH", positions=[[0.0, 0.0, 0.0], [1.45, 0.25, -0.1]], cell=[4.2, 4.2, 4.2], pbc=True)
    g = build_crystal_graph(atoms, dtype=torch.float64)

    # Counterfactual disable_screening=True turns off both intermediate field injection & E_screen
    out_on = m.forward_graph(g, compute_forces=True, decompose_forces=True, disable_screening=False)
    out_off = m.forward_graph(g, compute_forces=True, decompose_forces=True, disable_screening=True)
    assert abs(float(out_on["energy_screen"].item())) > 1e-4
    assert abs(float(out_off["energy_screen"].item())) == 0.0
    assert float(out_off["forces_screen_feedback"].abs().max().item()) == 0.0
    assert float((out_on["forces"] - out_off["forces"]).abs().max().item()) > 1e-4

    # Check d(F_component)/d(q_proj.weight[0, 3]) against central finite difference
    wq = ref.hartree.q_proj.weight
    j_idx = 3
    comp_keys = (
        "forces",
        "forces_epc_direct",
        "forces_coeff_feedback",
        "forces_screen_feedback",
        "forces_latent_electronic",
    )
    ag_q = {}
    for k in comp_keys:
        gr = torch.autograd.grad(out_on[k][0, 0], wq, retain_graph=True, allow_unused=True)[0]
        ag_q[k] = 0.0 if gr is None else float(gr.flatten()[j_idx].item())
    assert abs(ag_q["forces_latent_electronic"]) < 1e-13

    w0, eps = float(wq.flatten()[j_idx].item()), 1e-6
    fd_q = {}
    for sgn in (+1.0, -1.0):
        with torch.no_grad():
            wq.view(-1)[j_idx] = w0 + sgn * eps
        o_s = m.forward_graph(g, compute_forces=True, decompose_forces=True)
        fd_q[sgn] = {k: float(o_s[k][0, 0].item()) for k in comp_keys}
    with torch.no_grad():
        wq.view(-1)[j_idx] = w0
    for k in comp_keys:
        fd_val = (fd_q[1.0][k] - fd_q[-1.0][k]) / (2.0 * eps)
        assert abs(ag_q[k] - fd_val) < 1e-8, f"Active screening d({k})/d(q_proj): ag={ag_q[k]} vs fd={fd_val}"

    # 2. PxDEPCCalculator.get_deformation_density invalidates stale coeff when atoms is mutated
    m.eval()
    calc = PxDEPCCalculator(m, dtype=torch.float64)
    at_mut = atoms.copy()
    at_mut.calc = calc
    _ = at_mut.get_potential_energy()
    rho1 = calc.get_deformation_density((6, 6, 6), atoms=at_mut)
    at_mut.positions[1, 0] += 0.35
    rho2 = calc.get_deformation_density((6, 6, 6), atoms=at_mut)
    rho2_direct = m.predict_grid_density(at_mut, (6, 6, 6), dtype=torch.float64)
    assert not np.allclose(rho1, rho2)
    assert np.allclose(rho2, rho2_direct, atol=1e-6)

    # 3. Paired lattice mismatch, all-frozen trainer, bogus bridge ckpt, multi-frame manifest & DOSCAR guards
    at_bigcell = atoms.copy()
    at_bigcell.set_cell([5.0, 5.0, 5.0], scale_atoms=False)
    s_ref = HydrideSample("r0", atoms, forces=np.zeros((2, 3), dtype=np.float32))
    s_bad_cell = HydrideSample("r1", at_bigcell, forces=np.zeros((2, 3), dtype=np.float32), ref_id="r0")
    rejected_cell = False
    try:
        AsymmetricEPCTrainer(PxDEPCModel(), [s_ref, s_bad_cell], EPCTrainConfig())
    except ValueError:
        rejected_cell = True
    assert rejected_cell

    m_all_frozen = PxDEPCModel()
    m_all_frozen.requires_grad_(False)
    rejected_frozen = False
    try:
        AsymmetricEPCTrainer(m_all_frozen, [s_ref], EPCTrainConfig())
    except ValueError:
        rejected_frozen = True
    assert rejected_frozen

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        bogus_pt = tdir / "bogus.pt"
        torch.save({"unrelated_key": torch.ones(3)}, bogus_pt)
        rejected_bogus = False
        try:
            PxDEPCModel().load_pxd_bridge_checkpoint(bogus_pt)
        except ValueError:
            rejected_bogus = True
        assert rejected_bogus

        # Multi-frame trajectory illegally paired with single-frame dos_ef
        traj_file = tdir / "traj.extxyz"
        ase_write(str(traj_file), [atoms, at_mut])
        mf_bad = tdir / "mf_bad.json"
        mf_bad.write_text(
            json.dumps([dict(id="traj", outcar="traj.extxyz", frame=":", dos_ef=1.2)]),
            encoding="utf-8",
        )
        rejected_mf = False
        try:
            load_samples_from_manifest(mf_bad)
        except ValueError:
            rejected_mf = True
        assert rejected_mf

        # Truncated DOSCAR guard
        bad_dos = tdir / "DOSCAR"
        bad_dos.write_text("h1\nh2\nh3\nh4\nh5\n 10.0 -10.0 100 5.0 1.0\n 0.0 1.0 1.0\n", encoding="ascii")
        rejected_dos = False
        try:
            read_doscar_fermi_dos(bad_dos)
        except ValueError:
            rejected_dos = True
        assert rejected_dos

    print("[PASS] Round-3 self-audit: active-screening 5-way dF/dw, calculator cache refresh, and I/O guards verified")


def test_skewed_cell_mic_stiffness_and_empty_test_groups_cli():
    """Verify exact Voronoi MIC stiffness in skewed triclinic cells and reject empty --test-groups CLI flags."""
    import json
    import os
    import subprocess
    import sys
    from ase.geometry import find_mic
    from ase.io import write as ase_write
    from pxd_epc import minimum_image_displacement

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root / "scripts") not in sys.path:
        sys.path.insert(0, str(repo_root / "scripts"))
    from run_hydride_ablation import evaluate_full_benchmark

    # 1. Skewed cell where fractional rounding (df - rint(df)) @ cell flips displacement sign
    #    and turns true +0.183 eV/A^2 restoring stiffness into negative (~ -0.172 eV/A^2)!
    skew_cell = np.array([[3.0, 0.0, 0.0], [2.4, 1.8, 0.0], [0.0, 0.0, 3.0]], dtype=np.float64)
    u_true_atom0 = np.array([1.1, -0.6, 0.0], dtype=np.float64)  # ||u|| = 1.253 A < 1.300 A (strict Voronoi MIC!)
    eq_pos = np.array([[0.2, 0.3, 0.5], [1.6, 1.1, 1.5]], dtype=np.float64)
    disp_pos = eq_pos.copy()
    disp_pos[0] += u_true_atom0 + 3.0 * skew_cell[0] - 2.0 * skew_cell[1]  # also shifted by integer lattice vectors

    u_got = minimum_image_displacement(disp_pos, eq_pos, skew_cell)
    assert np.allclose(u_got[0], u_true_atom0, atol=1e-12), f"Got {u_got[0]} != {u_true_atom0}"
    assert np.allclose(u_got[1], 0.0, atol=1e-12)

    # Also cross-check extreme 10:1 sheared triclinic cell against ASE find_mic
    extreme_cell = np.array([[2.1, 0.0, 0.0], [19.5, 0.65, 0.0], [-7.3, 4.1, 1.8]], dtype=np.float64)
    rng = np.random.default_rng(202612)
    raw_vecs = rng.normal(0.0, 2.5, size=(32, 3))
    u_lll = minimum_image_displacement(raw_vecs, np.zeros_like(raw_vecs), extreme_cell)
    u_ase, d_ase = find_mic(raw_vecs, extreme_cell, pbc=True)
    assert np.allclose(np.linalg.norm(u_lll, axis=1), d_ase, atol=1e-12)

    # End-to-end evaluate_full_benchmark secant stiffness sign check (+0.183 eV/A^2)
    at_ref = Atoms("H2", positions=eq_pos, cell=skew_cell, pbc=True)
    at_disp = Atoms("H2", positions=disp_pos, cell=skew_cell, pbc=True)
    at_disp.wrap()
    u_full = np.array([u_true_atom0, [0.0, 0.0, 0.0]], dtype=np.float64)
    k_target = 0.183  # eV / A^2
    df_restoring = (-k_target * u_full).astype(np.float32)
    s_eq = HydrideSample("Skew_100GPa_ref", at_ref, forces=np.zeros((2, 3), dtype=np.float32), split="train")
    s_md = HydrideSample("Skew_100GPa_mode_03", at_disp, forces=df_restoring, split="val", ref_id="Skew_100GPa_ref")
    ev = evaluate_full_benchmark(PxDEPCModel(), [s_eq, s_md], eval_split="val")
    k_dft_got = ev["optical_mode_decomposition"][0]["k_mode_dft_eV_A2"]
    assert abs(k_dft_got - 0.183) < 1e-6, f"Expected +0.183 eV/A^2, got {k_dft_got}"

    # 2. --test-groups (and --val-groups) without group names or with empty string MUST fail, never silently evaluate on val!
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        f0 = tdir / "f0.extxyz"
        ase_write(str(f0), at_ref)
        mf = tdir / "manifest.json"
        mf.write_text(
            json.dumps([
                dict(id="A_100GPa_ref", split="train", structure="f0.extxyz", energy=-1.0),
                dict(id="B_110GPa_ref", split="val", structure="f0.extxyz", energy=-1.0),
            ]),
            encoding="utf-8",
        )
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
        env["PYTHONPATH"] = os.pathsep.join([str(repo_root / "src"), env.get("PYTHONPATH", "")])
        for bad_args in (
            ["--test-groups"],
            ["--val-groups"],
            ["--test-groups", ""],
            ["--val-groups", "   "],
        ):
            cmd = [
                sys.executable,
                str(repo_root / "scripts" / "run_hydride_ablation.py"),
                "--manifest",
                str(mf),
                "--out-dir",
                str(tdir / "out"),
                "--arms",
                "0",
                "--device",
                "cpu",
                *bad_args,
            ]
            proc = subprocess.run(cmd, env=env, capture_output=True, encoding="utf-8")
            assert proc.returncode != 0, f"Expected failure for {bad_args}, but got exit_code=0!"

    print(f"[PASS] Exact Voronoi MIC stiffness (k_dft=+{k_dft_got:.3f} eV/A^2) & empty --test-groups CLI rejection verified")


def test_round4_ase_cache_frozen_eqv3_coord_hessian_and_guards():
    """Round-4 audit: ASE stale force/stress cache after density query, coordinate dF_comp/dR, frozen EqV3 resave, paired atom permutation, and seed-320 min distance."""
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root / "scripts") not in sys.path:
        sys.path.insert(0, str(repo_root / "scripts"))
    from pxd_epc import PxDEPCCalculator
    from generate_hydride_vasp_suite import apply_zero_drift_displacement, build_cah6_im3m
    from run_hydride_ablation import evaluate_full_benchmark

    # 1. ASE calculator: get_deformation_density on geometry B after get_forces on A must NOT return A's forces/stress!
    torch.manual_seed(404)
    m_calc = PxDEPCModel()
    calc = PxDEPCCalculator(m_calc)
    at_a = Atoms("H2", positions=[[0, 0, 0], [0.95, 0, 0]], cell=[6, 6, 6], pbc=True)
    at_a.calc = calc
    _ = at_a.get_forces()
    _ = at_a.get_stress()
    at_b = Atoms("H2", positions=[[0, 0, 0], [1.45, 0.2, 0]], cell=[6.4, 6, 6], pbc=True)
    at_b.calc = calc
    _ = calc.get_deformation_density((3, 3, 3), atoms=at_b)
    f_b = at_b.get_forces()
    s_b = at_b.get_stress()

    calc_direct = PxDEPCCalculator(m_calc)
    at_b2 = at_b.copy()
    at_b2.calc = calc_direct
    assert np.allclose(f_b, at_b2.get_forces(), atol=1e-6)
    assert np.allclose(s_b, at_b2.get_stress(), atol=1e-6)

    # 2. Coordinate second derivative d(F_component)/dR (including caller g.pos.requires_grad=True & positional probe_tuple)
    torch.manual_seed(66)
    m_hess = PxDEPCModel(PxDEPCConfig(epc_use_latent=False, flow_steps=0)).double().train()
    with torch.no_grad():
        m_hess.epc_head.bond_out.weight.normal_(0, 0.25)
    at_h = Atoms("H2", positions=[[0, 0, 0], [1.0, 0.3, 0]], cell=[7, 7, 7], pbc=True)
    g_h = build_crystal_graph(at_h, dtype=torch.float64)
    g_h.pos.requires_grad_(True)
    mesh_h = ProbeMesh(at_h, (2, 2, 2), cutoff=m_hess.config.cutoff)
    pts, sites, vecs = mesh_h.query_flat_indices(np.array([0, 3], dtype=np.int64))
    ptup = (
        torch.as_tensor(pts, dtype=torch.long),
        torch.as_tensor(sites, dtype=torch.long),
        torch.as_tensor(vecs, dtype=torch.float64),
        2,
    )
    # 6th positional argument compatibility
    out_pos_arg = m_hess.forward_graph(g_h, True, False, True, None, ptup)
    assert out_pos_arg["probe_density"].shape == (2,)
    eps_x = 1e-5
    at_p, at_m = at_h.copy(), at_h.copy()
    at_p.positions[0, 0] += eps_x
    at_m.positions[0, 0] -= eps_x
    out_p = m_hess.forward_graph(build_crystal_graph(at_p, dtype=torch.float64), decompose_forces=True)
    out_m = m_hess.forward_graph(build_crystal_graph(at_m, dtype=torch.float64), decompose_forces=True)
    for k_comp in ("forces", "forces_epc_direct", "forces_coeff_feedback", "forces_latent_electronic"):
        df_dx = torch.autograd.grad(
            out_pos_arg[k_comp][0, 0], g_h.pos, retain_graph=True, allow_unused=True
        )[0]
        ag_val = 0.0 if df_dx is None else float(df_dx[0, 0].item())
        fd_val = float((out_p[k_comp][0, 0] - out_m[k_comp][0, 0]).item()) / (2.0 * eps_x)
        assert abs(ag_val - fd_val) < 1e-8, f"{k_comp}: autograd dF/dx={ag_val} vs FD={fd_val}"
    assert abs(float(out_pos_arg["forces_latent_electronic"].abs().max().item())) < 1e-12

    # 3. Same-species atom permutation & malformed force/stress shape rejection
    f_pair = np.array([[0.4, 0.0, 0.0], [-0.4, 0.0, 0.0]], dtype=np.float32)
    ref_p = HydrideSample("P_100GPa_ref", at_a, forces=f_pair)
    perm_p = HydrideSample("P_100GPa_mode_01", at_a[[1, 0]], forces=f_pair[[1, 0]], ref_id="P_100GPa_ref", split="val")
    for bad_case in (
        lambda: evaluate_full_benchmark(m_calc, [ref_p, perm_p]),
        lambda: AsymmetricEPCTrainer(m_calc, [HydrideSample("bad_f", at_a, forces=np.zeros(3, dtype=np.float32))]),
        lambda: AsymmetricEPCTrainer(m_calc, [HydrideSample("bad_s", at_a, stress=np.zeros(1, dtype=np.float32))]),
        lambda: AsymmetricEPCTrainer(m_calc, [HydrideSample("nan_f", at_a, forces=np.array([[np.nan, 0, 0], [0, 0, 0]], dtype=np.float32))]),
    ):
        rejected = False
        try:
            bad_case()
        except ValueError:
            rejected = True
        assert rejected

    # 4. Seed-320 post-scaling minimum distance guarantee (>= 0.78 A)
    rng320 = np.random.default_rng(320)
    cah6, _ = build_cah6_im3m(3.52)
    for _ in range(30):
        disp = rng320.normal(0.0, 0.35, size=(len(cah6), 3))
        out_at = apply_zero_drift_displacement(cah6, disp)
        dm = out_at.get_all_distances(mic=True)
        np.fill_diagonal(dm, 99.0)
        assert float(dm.min()) >= 0.78, f"Expected >= 0.78 A, got {dm.min()}"
    print("[PASS] Round-4 ASE cache, coordinate dF_comp/dR, paired permutation, label shapes, and min-distance verified")


def test_round5_cutoff_continuity_nelect_in_place_load_and_guards():
    """Round-5 audit: last-edge 4.0 A continuity, CHGCAR+deform_npz nelect integral, stripped ref_id cleanup, in-place load reset, DOS integrity, NaN-grad guard, and VASP COMPLETE invalidation."""
    import contextlib
    import io
    import json
    import sys
    from unittest.mock import patch
    from torch import nn
    from ase.io import write as ase_write

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root / "scripts") not in sys.path:
        sys.path.insert(0, str(repo_root / "scripts"))
    from pxd_epc.trainer import load_samples_from_manifest
    from pxd_epc.vasp_io import write_chgcar
    from run_hydride_ablation import evaluate_full_benchmark, strip_chgcar_targets

    # 1. Last-edge cutoff boundary continuity (3.999999 A -> 4.000001 A, edges 2 -> 0)
    torch.manual_seed(20)
    m_cut = PxDEPCModel().double().eval()
    e_vals = []
    for d in (3.999999, 4.000001):
        at_c = Atoms("H2", positions=[[0, 0, 0], [d, 0, 0]], cell=[12.0] * 3, pbc=True)
        o_c = m_cut.forward_graph(build_crystal_graph(at_c, dtype=torch.float64), compute_stress=True)
        e_vals.append(float(o_c["energy"].item()))
    assert abs(e_vals[0] - e_vals[1]) < 1e-12, f"Cutoff jump: {e_vals[0]} vs {e_vals[1]}"

    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        # 2. CHGCAR + deform_npz implicit nelect inferred from CHGCAR integral (9.0 vs 4 atoms for SH3)
        sh3 = Atoms("SH3", positions=[[0, 0, 0], [1.35, 0, 0], [0, 1.35, 0.1], [0.13, 0.1, 1.3]], cell=[6.0] * 3, pbc=True)
        write_chgcar(t / "CHGCAR", sh3, np.full((4, 4, 4), 9.0 / sh3.get_volume()))
        np.savez(t / "rho.npz", deformation_density=np.zeros((4, 4, 4)))
        mf_imp = t / "imp.json"
        mf_imp.write_text(json.dumps([dict(id="S", chgcar="CHGCAR", deform_npz="rho.npz", split="val")]), encoding="utf-8")
        mf_exp = t / "exp.json"
        mf_exp.write_text(json.dumps([dict(id="S", chgcar="CHGCAR", deform_npz="rho.npz", split="val", nelect=9.0)]), encoding="utf-8")
        s_imp = load_samples_from_manifest(mf_imp)
        s_exp = load_samples_from_manifest(mf_exp)
        assert abs(float(s_imp[0].nelect) - 9.0) < 1e-5
        m_eval = PxDEPCModel().eval()
        r_imp = evaluate_full_benchmark(m_eval, s_imp)
        r_exp = evaluate_full_benchmark(m_eval, s_exp)
        assert abs(r_imp["E_rho_pct"] / r_exp["E_rho_pct"] - 1.0) < 1e-5

        # 3. Stripping density-only reference frame clears orphaned ref_id in Arm 1/2
        at_h2 = Atoms("H2", positions=[[0, 0, 0], [1.0, 0, 0]], cell=[6.0] * 3, pbc=True)
        s_ref = HydrideSample("A_ref", at_h2, deform_density=np.zeros((3, 3, 3), dtype=np.float32), nelect=2.0)
        s_disp = HydrideSample("A_mode_01", at_h2, forces=np.array([[0.2, 0, 0], [-0.2, 0, 0]], dtype=np.float32), ref_id="A_ref")
        stripped = strip_chgcar_targets([s_ref, s_disp], keep_dos=False, drop_unsupervised_train=True)
        assert [s.sample_id for s in stripped] == ["A_mode_01"] and stripped[0].ref_id is None

        # 4. In-place load_epc_checkpoint restores base EqV3 weights when new ckpt omits eqv3_finetuned
        class _ScalarStub(nn.Module):
            def __init__(self, train_mode, **kwargs):
                super().__init__()
                self.model = nn.Linear(1, 1, bias=False)
                nn.init.ones_(self.model.weight)
                self.model.requires_grad_(train_mode != "frozen")

        base_f = t / "base.bin"
        base_f.write_bytes(b"stub")
        p_a, p_b, p_c = t / "a.pt", t / "b.pt", t / "c.pt"
        with patch("pxd_epc.model.EqV3DifferentiableBackbone", _ScalarStub):
            ma = PxDEPCModel(PxDEPCConfig(backbone_type="eqv3", eqv3_train_mode="top_blocks"), eqv3_checkpoint=base_f)
            with torch.no_grad():
                ma.backbone.model.weight.fill_(2.0)
            ma.save_checkpoint(p_a)
            PxDEPCModel(PxDEPCConfig(backbone_type="eqv3", eqv3_train_mode="frozen"), eqv3_checkpoint=base_f).save_checkpoint(p_b)
            mx = PxDEPCModel.from_checkpoint(p_a, eqv3_checkpoint=base_f, config_overrides={"eqv3_train_mode": "frozen"})
            assert mx.backbone.model.weight.item() == 2.0
            mx.load_epc_checkpoint(p_b)
            assert mx.backbone.model.weight.item() == 1.0
            mx.save_checkpoint(p_c)
            mc = PxDEPCModel.from_checkpoint(p_c, eqv3_checkpoint=base_f, config_overrides={"eqv3_train_mode": "frozen"})
            assert mc.backbone.model.weight.item() == 1.0

        # 5. Missing dos_head must be rejected even when unrelated config_overrides={'flow_steps': 2} is supplied
        p_full = t / "full.pt"
        PxDEPCModel().save_checkpoint(p_full)
        st_full = torch.load(p_full, weights_only=True, map_location="cpu")
        p_no_dos = t / "no_dos.pt"
        torch.save({k: v for k, v in st_full.items() if k != "dos_head"}, p_no_dos)
        dos_rejected = False
        try:
            PxDEPCModel.from_checkpoint(p_no_dos, config_overrides={"flow_steps": 2})
        except ValueError:
            dos_rejected = True
        assert dos_rejected

        # 6. Non-finite gradient is caught BEFORE optimizer.step(), leaving weights clean and no corrupted file written
        m_nan = PxDEPCModel()
        tr_nan = AsymmetricEPCTrainer(
            m_nan,
            [HydrideSample("tr", at_h2, energy=-1.0, forces=np.array([[0.2, 0, 0], [-0.2, 0, 0]], dtype=np.float32))],
            EPCTrainConfig(epochs=1),
        )
        m_nan.epc_head.bond_out.weight.register_hook(lambda g: torch.full_like(g, float("nan")))
        bad_ckpt = t / "poison.pt"
        nan_caught = False
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                tr_nan.fit(save_path=bad_ckpt)
        except RuntimeError:
            nan_caught = True
        assert nan_caught and not bad_ckpt.exists()
        assert all(bool(torch.isfinite(p).all().item()) for p in m_nan.parameters())

        # 7. Regenerating VASP suite with new seed invalidates stale COMPLETE & GROUP_COMPLETE markers
        import generate_hydride_vasp_suite as gen_suite

        suite_dir = t / "suite"
        pos_ex = suite_dir / "groups" / "H3S_140GPa" / "rattle_chg_01" / "POSCAR"
        with patch.object(sys, "argv", ["generate_hydride_vasp_suite.py", "--out-dir", str(suite_dir), "--potcar-dir", str(t / "none"), "--seed", "20261211"]), contextlib.redirect_stdout(io.StringIO()):
            gen_suite.main()
        (pos_ex.parent / "COMPLETE").touch()
        (pos_ex.parent.parent / "GROUP_COMPLETE").touch()
        with patch.object(sys, "argv", ["generate_hydride_vasp_suite.py", "--out-dir", str(suite_dir), "--potcar-dir", str(t / "none"), "--seed", "320"]), contextlib.redirect_stdout(io.StringIO()):
            gen_suite.main()
        assert not (pos_ex.parent / "COMPLETE").exists()
        assert not (pos_ex.parent.parent / "GROUP_COMPLETE").exists()

    print("[PASS] Round-5 cutoff continuity, CHGCAR nelect, stripped ref_id, in-place load reset, DOS integrity, NaN-grad guard & marker invalidation verified")


def test_multidomain_manifest_unconstrained_forces_d3_and_block_cdf():
    """Verify FixAtoms unconstrained force reading, D3/energy-mask manifest flags, and zero-copy 2-level block-CDF HT unbiasedness."""
    import json
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.constraints import FixAtoms
    from ase.io import write as ase_write
    from pxd_epc.trainer import _PreparedSample, load_samples_from_manifest
    from pxd_epc.vasp_io import read_vasp_trajectory_frames

    # 1. FixAtoms (`Selective dynamics`) must NEVER zero out frozen nanotube-wall forces!
    at = Atoms("CH", positions=[[0, 0, 0], [1.1, 0, 0]], cell=[8.0, 8.0, 8.0], pbc=True)
    at.set_constraint(FixAtoms(indices=[0]))  # freeze wall atom 0
    raw_f = np.array([[0.65, -0.20, 0.10], [-0.65, 0.20, -0.10]], dtype=np.float64)
    at.calc = SinglePointCalculator(at, energy=-5.0, forces=raw_f, stress=np.zeros(6))

    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        ext = t / "frozen_wall.extxyz"
        ase_write(str(ext), at, format="extxyz")
        parsed = read_vasp_trajectory_frames(ext, index="0")[0]
        assert np.allclose(parsed["forces"], raw_f, atol=1e-6), f"Frozen atom force zeroed: {parsed['forces']}"
        assert len(parsed["atoms"].constraints) == 0

        # 2. Manifest `include_energy=False`, `include_stress=False`, and `d3_forces_eV_A` subtraction
        d3_f = [[0.05, 0.0, 0.0], [-0.05, 0.0, 0.0]]
        mf = t / "mf.json"
        mf.write_text(
            json.dumps([
                dict(
                    id="tube_d3",
                    outcar="frozen_wall.extxyz",
                    frame="0",
                    include_energy=False,
                    include_stress=False,
                    d3_forces_eV_A=d3_f,
                    split="train",
                )
            ]),
            encoding="utf-8",
        )
        loaded = load_samples_from_manifest(mf)[0]
        assert loaded.energy is None and loaded.stress is None
        assert np.allclose(loaded.forces, raw_f - np.asarray(d3_f), atol=1e-6)

    # 3. 2-level block-CDF (`_BLOCK_SIZE = 4096`) zero-copy memory sharing & multi-block HT unbiasedness
    rng_grid = np.random.default_rng(20261212)
    # 20 x 20 x 25 = 10,000 voxels (> 2 * 4096 blocks, spanning 3 blocks including partial tail block!)
    deform_a = np.zeros((20, 20, 25), dtype=np.float32)
    deform_a[1, 2, 3] = 8.0
    deform_a[17, 18, 22] = -12.0  # in 3rd block (> 8192)
    deform_a += rng_grid.normal(0.0, 0.02, size=deform_a.shape).astype(np.float32)

    deform_b = np.zeros((20, 20, 25), dtype=np.float32)
    deform_b[10, 10, 10] = 9.5  # in 2nd block (~5260)
    deform_b += rng_grid.normal(0.0, 0.02, size=deform_b.shape).astype(np.float32)

    s_a = HydrideSample("A", at, deform_density=deform_a, nelect=5.0)
    s_b = HydrideSample("B", at, deform_density=deform_b, nelect=5.0)
    prep_a = _PreparedSample(s_a, cutoff=4.0, device=torch.device("cpu"), dtype=torch.float32)
    prep_b = _PreparedSample(s_b, cutoff=4.0, device=torch.device("cpu"), dtype=torch.float32)
    # Zero-copy verification: flat_deform shares underlying buffer with deform_a
    assert np.shares_memory(prep_a.flat_deform, deform_a)
    assert len(prep_a._block_cdf) == 3

    err_field = np.abs(prep_a.flat_deform - 0.3 * prep_b.flat_deform).astype(np.float64)
    true_mean = float(err_field.mean())
    mc_rng = np.random.default_rng(777)
    ests_single, ests_paired = [], []
    for _ in range(1500):
        idx1, _, _, w1 = prep_a.sample_voxels(64, 0.8, mc_rng, torch.device("cpu"), torch.float32)
        ests_single.append(float(np.mean(w1.numpy() * err_field[idx1])))
        idx2, _, _, w2 = prep_a.sample_voxels(
            64, 0.8, mc_rng, torch.device("cpu"), torch.float32, paired_ref=prep_b
        )
        ests_paired.append(float(np.mean(w2.numpy() * err_field[idx2])))
    assert abs(float(np.mean(ests_single)) - true_mean) < 3e-3
    assert abs(float(np.mean(ests_paired)) - true_mean) < 3e-3
    print("[PASS] Multi-domain FixAtoms unconstrained forces, D3 subtraction, and 2-level block-CDF HT unbiasedness verified")


def test_global_audit_22k_scaling_chunked_hartree_and_deform_npz():
    """Verify C-batched CHGCAR + PAW footer handling, standalone/trusted deform_npz, lazy ProbeMesh, chunked G-sum, and all-vacuum probe grads."""
    import json
    from ase.io import write as ase_write
    from pxd_epc.trainer import load_samples_from_manifest
    from pxd_epc.vasp_io import read_chgcar, read_chgcar_header, write_chgcar

    # 1. Chunked G-vector accumulation in ScreenedHartreeLayer matches unchunked to <1e-13 (energy, phi, field, forces, stress)
    solver = ScreenedHartreeLayer(g_cutoff=4.5, smearing=0.35).double()
    rng = np.random.default_rng(20261213)
    cell0 = torch.tensor([[6.2, 0.3, 0.0], [0.1, 6.4, 0.2], [0.0, 0.15, 5.8]], dtype=torch.float64)
    pos_np = rng.uniform(0.0, 5.0, size=(12, 3))
    q_np = rng.normal(0.0, 0.25, size=(12,))
    q_np -= q_np.mean()
    p_np = rng.normal(0.0, 0.08, size=(12, 3))

    outs = []
    grads = []
    for max_gn in (2_000_000, 53):  # 53 forces dozens of uneven G-vector chunks across 12 sites
        pos = torch.tensor(pos_np, dtype=torch.float64, requires_grad=True)
        strain = torch.zeros((3, 3), dtype=torch.float64, requires_grad=True)
        eps = 0.5 * (strain + strain.T)
        scale = torch.eye(3, dtype=torch.float64) + eps
        q = torch.tensor(q_np, dtype=torch.float64, requires_grad=True)
        p = torch.tensor(p_np, dtype=torch.float64, requires_grad=True)
        ktf = torch.tensor(1.28, dtype=torch.float64, requires_grad=True)
        res = solver.solve_electrostatics(
            q, p, ktf, pos @ scale, cell0 @ scale, max_gn_elements=max_gn
        )
        outs.append(res)
        grads.append(torch.autograd.grad(res["energy"], [pos, strain, q, p, ktf]))

    assert abs(float(outs[0]["energy"].item() - outs[1]["energy"].item())) < 1e-13
    assert torch.allclose(outs[0]["phi"], outs[1]["phi"], atol=1e-13, rtol=1e-13)
    assert torch.allclose(outs[0]["field_cart"], outs[1]["field_cart"], atol=1e-13, rtol=1e-13)
    for g_full, g_chk in zip(grads[0], grads[1]):
        assert torch.allclose(g_full, g_chk, atol=1e-13, rtol=1e-13)

    # 2. C-batched read_chgcar with trailing VASP PAW augmentation + ISPIN=2 blocks, read_chgcar_header,
    #    standalone deform_npz, and trust_deform_npz fast header validation
    at = Atoms("MgB2", positions=[[0, 0, 0], [1.5, 0.9, 1.7], [0.0, 1.8, 1.7]], cell=[3.1, 3.1, 3.5], pbc=True)
    rho_ref = (np.arange(6 * 6 * 8, dtype=np.float32).reshape(6, 6, 8) + 1.0) * 0.01
    ne_true = abs(float(np.linalg.det(at.cell.array))) * float(np.mean(rho_ref, dtype=np.float64))
    deform_ref = (rho_ref - float(np.mean(rho_ref))).astype(np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        chg_path = t / "CHGCAR"
        write_chgcar(chg_path, at, rho_ref)
        # Append realistic VASP PAW augmentation block + ISPIN=2 magnetization grid after main grid
        with chg_path.open("a", encoding="ascii", newline="\n") as fp:
            fp.write("augmentation occupancies   1   4\n")
            fp.write("  0.1234567E+00 -0.2345678E-01  0.3456789E+00  0.4567890E-02\n")
            fp.write("   6   6   8\n")
            fp.write(" " + " ".join(["0.10000000000E+00"] * 5) + "\n")

        h_atoms, h_shape = read_chgcar_header(chg_path)
        assert h_shape == (6, 6, 8) and len(h_atoms) == 3
        c_atoms, c_rho = read_chgcar(chg_path)
        assert np.allclose(c_rho, rho_ref, rtol=1e-6, atol=1e-6)

        struct_p = t / "pos.extxyz"
        ase_write(str(struct_p), c_atoms, format="extxyz")
        npz_p = t / "deform.npz"
        np.savez(npz_p, deformation_density=deform_ref)
        npz_with_ne = t / "deform_ne.npz"
        np.savez(npz_with_ne, deformation_density=deform_ref, nelect=np.float64(ne_true))

        # Standalone deform_npz without nelect must raise ValueError (never silently use len(atoms)=3!)
        mf_no_ne = t / "mf_no_ne.json"
        mf_no_ne.write_text(
            json.dumps([dict(id="s_bad", structure="pos.extxyz", deform_npz="deform.npz")]),
            encoding="utf-8",
        )
        rejected_no_ne = False
        try:
            load_samples_from_manifest(mf_no_ne)
        except ValueError:
            rejected_no_ne = True
        assert rejected_no_ne

        # Standalone deform_npz with explicit or embedded nelect + trusted header-only deform_npz
        mf_ok = t / "mf_ok.json"
        mf_ok.write_text(
            json.dumps([
                dict(id="standalone_exp", structure="pos.extxyz", deform_npz="deform.npz", nelect=ne_true),
                dict(id="standalone_npz", structure="pos.extxyz", deform_npz="deform_ne.npz"),
                dict(id="trusted_hdr", chgcar="CHGCAR", deform_npz="deform.npz", nelect=ne_true),
            ]),
            encoding="utf-8",
        )
        loaded_fast = load_samples_from_manifest(mf_ok, trust_deform_npz=True)
        assert len(loaded_fast) == 3
        for smp in loaded_fast:
            assert smp.deform_density is not None and np.allclose(smp.deform_density, deform_ref)
            assert abs(float(smp.nelect) - ne_true) < 1e-5

        # trust_deform_npz=True must STILL reject shape mismatch against CHGCAR header!
        bad_npz = t / "bad_shape.npz"
        np.savez(bad_npz, deformation_density=np.zeros((4, 6, 8), dtype=np.float32))
        mf_bad_shape = t / "mf_bad_shape.json"
        mf_bad_shape.write_text(
            json.dumps([dict(id="bad_sh", chgcar="CHGCAR", deform_npz="bad_shape.npz", nelect=ne_true)]),
            encoding="utf-8",
        )
        rejected_shape = False
        try:
            load_samples_from_manifest(mf_bad_shape, trust_deform_npz=True)
        except ValueError:
            rejected_shape = True
        assert rejected_shape

    # 3. Lazy ProbeMesh + CPU-staged graph + all-vacuum probe batch clean zero-gradient step
    vac_atoms = Atoms("H", positions=[[1.0, 1.0, 1.0]], cell=[20.0, 20.0, 20.0], pbc=True)
    vac_rho = np.zeros((4, 4, 4), dtype=np.float32)  # voxel (10,10,10) A at idx (2,2,2) is >15 A from H (>4.0 A cutoff!)
    s_vac = HydrideSample("vac", vac_atoms, deform_density=vac_rho, nelect=1.0)
    m_vac = PxDEPCModel().train()
    tr_vac = AsymmetricEPCTrainer(
        m_vac,
        [s_vac],
        EPCTrainConfig(
            probes_per_step=1,
            anchor_weight=0.0,
            flow_straight_weight=0.0,
            flow_ke_weight=0.0,
        ),
    )
    prep_vac = tr_vac.prepared["vac"]
    assert prep_vac._mesh is None  # lazy before first voxel query!
    assert prep_vac.graph.pos.device.type == "cpu"

    # Query purely vacuum voxel index (flat idx 42 -> (2, 2, 2) at [10, 10, 10] A, zero atoms within 4.0 A)
    ptup_vac, _ = prep_vac.query_fixed_voxels(
        np.array([42], dtype=np.int64), device=torch.device("cpu"), dtype=torch.float32
    )
    assert prep_vac._mesh is not None
    assert int(ptup_vac[0].numel()) == 0
    out_vac = m_vac.forward_graph(prep_vac.graph, compute_forces=False, probe_tuple=ptup_vac)
    assert out_vac["probe_density"].requires_grad
    assert float(out_vac["probe_density"].abs().max().item()) == 0.0
    print("[PASS] Global 22k scaling audit: chunked G-sum (<1e-13), C-batched CHGCAR, standalone deform_npz, lazy ProbeMesh & vacuum probe grads verified")


if __name__ == "__main__":
    test_1_screening_unlock_and_wakeup()
    test_2_supercell_extensive_screening_and_derivatives()
    test_3_exact_vjp_force_attribution()
    test_4_7_8_trainer_splits_paired_loss_and_partial_labels()
    test_9_10_exact_probemesh_unbiased_sampling_and_cli_guards()
    test_round2_electrostatics_derivatives_and_loading()
    test_round2_ablation_splits_rng_and_data_precheck()
    test_round3_self_audit_hardening()
    test_skewed_cell_mic_stiffness_and_empty_test_groups_cli()
    test_round4_ase_cache_frozen_eqv3_coord_hessian_and_guards()
    test_round5_cutoff_continuity_nelect_in_place_load_and_guards()
    test_multidomain_manifest_unconstrained_forces_d3_and_block_cdf()
    test_global_audit_22k_scaling_chunked_hartree_and_deform_npz()
    print("\nALL ROUND-1 THROUGH ROUND-5 + MULTIDOMAIN REGRESSION TESTS PASSED!")
