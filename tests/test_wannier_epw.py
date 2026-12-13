"""Rigorous physics, O(3)-equivariance, and audit regression unit tests for `pxd_epc.wannier_epw`."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

from ase import Atoms
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pxd_epc import (
    EquivariantWannierHead,
    PxDEPCCalculator,
    PxDEPCConfig,
    PxDEPCModel,
    WannierBasisSpec,
    allen_dynes_tc,
    bloch_bands_and_velocities,
    canonicalize_vasp_hr_to_poscar,
    compute_epw_tc_and_conductivity,
    enumerate_lattice_r_vectors,
    read_wannier90_hr,
    shift_hr_onsite_energy,
    solve_fermi_level,
    write_wannier90_hr,
)
from pxd_epc.cli import epw_main, predict_main
from pxd_epc.wannier_epw import HBAR_EV_S


def _make_distorted_hydride() -> Atoms:
    cell = np.array(
        [
            [3.02, 0.08, -0.04],
            [0.05, 2.96, 0.06],
            [-0.03, 0.04, 3.05],
        ],
        dtype=np.float64,
    )
    scaled = np.array(
        [
            [0.01, 0.02, -0.01],  # La (tests s, p, d, f up to ell=3!)
            [0.51, 0.48, 0.52],   # S  (tests s, p, d)
            [0.49, 0.02, 0.01],   # H  (tests s)
            [0.02, 0.51, -0.02],  # H
            [-0.01, 0.03, 0.48],  # H
        ],
        dtype=np.float64,
    )
    return Atoms(symbols=["La", "S", "H", "H", "H"], scaled_positions=scaled, cell=cell, pbc=True)


def _init_nonzero_weights(module: torch.nn.Module, seed: int = 1234):
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(0.12 * torch.randn(p.shape, generator=gen, dtype=p.dtype))


def test_o3_equivariance_permutation_and_hermiticity():
    torch.manual_seed(7)
    atoms = _make_distorted_hydride()
    cfg = PxDEPCConfig(
        width=64,
        use_odd=True,
        cutoff=3.8,
        flow_steps=2,
        backbone_type="standalone",
        decoder_type="native",
    )
    model = PxDEPCModel(config=cfg, device="cpu").to(torch.float64)
    basis = WannierBasisSpec({"La": (0, 1, 2, 3), "S": (0, 1, 2), "H": (0,)})
    whead = model.attach_wannier_head(basis_spec=basis, tb_cutoff=4.6, n_rbf=10, edge_hidden=48).to(torch.float64)
    _init_nonzero_weights(whead, seed=2026)
    model.eval()
    whead.eval()

    r_vecs, deg, h_r = model.predict_wannier_hr(atoms, dtype=torch.float64)
    assert h_r.shape[1] == 16 + 9 + 3  # 28 orbitals

    # 1. Exact real-space conjugate-R Hermiticity: H(+R) == H(-R)^T
    r_map = {(int(r[0]), int(r[1]), int(r[2])): i for i, r in enumerate(r_vecs)}
    max_herm_err = 0.0
    for idx, r in enumerate(r_vecs):
        neg_idx = r_map[(-int(r[0]), -int(r[1]), -int(r[2]))]
        err = float((h_r[idx] - h_r[neg_idx].transpose(0, 1)).abs().max().item())
        max_herm_err = max(max_herm_err, err)
    assert max_herm_err < 1e-13, f"Hermiticity violation: {max_herm_err}"

    # 2. Subset / asymmetric / duplicate R-vector query invariance
    query_r = np.array([[0, 0, 0], [1, 0, 0], [1, -1, 0], [0, 0, 0]], dtype=np.int64)
    _, _, h_sub = model.predict_wannier_hr(atoms, r_vectors=query_r, dtype=torch.float64)
    for q_i, q_vec in enumerate(query_r):
        full_i = r_map[(int(q_vec[0]), int(q_vec[1]), int(q_vec[2]))]
        sub_err = float((h_sub[q_i] - h_r[full_i]).abs().max().item())
        assert sub_err < 1e-13, f"Subset R query mismatch on {q_vec}: {sub_err}"

    k_test = np.array(
        [
            [0.13, -0.27, 0.31],
            [-0.41, 0.19, 0.23],
            [0.07, 0.33, -0.17],
        ],
        dtype=np.float64,
    )
    eigs_0, _, vels_0 = bloch_bands_and_velocities(h_r, r_vecs, deg, k_test, atoms.cell.array)

    # 3. Proper SO(3) rotation AND improper O(3) roto-inversion!
    rng = np.random.default_rng(99)
    q_rot, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(q_rot) < 0:
        q_rot[:, 0] *= -1.0
    q_rotoinv = -q_rot  # det = -1 (spatial inversion * rotation)

    from pxd_epc.wannier_epw import _w90_real_harmonics_cartesian

    directions = torch.tensor(rng.normal(size=(60, 3)), dtype=torch.float64)
    directions = torch.nn.functional.normalize(directions)
    for label, q_mat in (("SO(3) rotation", q_rot), ("inversion", -np.eye(3)),
                         ("O(3) roto-inversion", q_rotoinv)):
        atoms_q = atoms.copy()
        atoms_q.set_cell(atoms.cell.array @ q_mat.T, scale_atoms=False)
        atoms_q.set_positions(atoms.positions @ q_mat.T)
        _, _, h_r_q = model.predict_wannier_hr(atoms_q, r_vectors=r_vecs, dtype=torch.float64)
        # Bands alone cannot detect an inconsistent orbital gauge. Recover
        # D_l directly from the W90 Cartesian polynomials on a generic sphere.
        d = {}
        for ell in range(4):
            y = _w90_real_harmonics_cartesian(directions, ell)
            y_rot = _w90_real_harmonics_cartesian(directions @ torch.tensor(q_mat.T), ell)
            d[ell] = torch.linalg.lstsq(y, y_rot).solution.T
            if label == "inversion":
                torch.testing.assert_close(d[ell], (-1)**ell * torch.eye(2 * ell + 1, dtype=y.dtype))
        rotation = torch.block_diag(*(d[sl.ell] for sl in basis.layout_for_z(atoms.numbers)[0]))
        torch.testing.assert_close(h_r_q, rotation @ h_r @ rotation.T, rtol=0, atol=1e-10)
        eigs_q, _, vels_q = bloch_bands_and_velocities(h_r_q, r_vecs, deg, k_test, atoms_q.cell.array)

        band_err = float((eigs_q - eigs_0).abs().max().item())
        assert band_err < 1e-9, f"{label} band eigenvalue invariance failed: {band_err}"

        # Check covariant transformation of group velocities at non-degenerate bands: v' = v @ Q^T
        gaps = torch.min(
            torch.cat(
                [
                    torch.full((eigs_0.shape[0], 1), 1.0, dtype=torch.float64),
                    eigs_0[:, 1:] - eigs_0[:, :-1],
                ],
                dim=1,
            ),
            torch.cat(
                [
                    eigs_0[:, 1:] - eigs_0[:, :-1],
                    torch.full((eigs_0.shape[0], 1), 1.0, dtype=torch.float64),
                ],
                dim=1,
            ),
        )
        nondeg = gaps > 1e-3
        q_t = torch.as_tensor(q_mat.T, dtype=torch.float64)
        vels_expected = vels_0 @ q_t
        rel_v_err = float(
            (vels_q[nondeg] - vels_expected[nondeg]).abs().max().item()
            / max(float(vels_expected[nondeg].abs().max().item()), 1.0)
        )
        assert rel_v_err < 1e-8, f"{label} group velocity covariance failed: {rel_v_err}"

    # 4. Atom permutation equivariance: H'(R) == P_orb @ H(R) @ P_orb^T and Bloch invariance
    perm = [2, 1, 4, 0, 3]
    atoms_perm = atoms[perm]
    _, _, h_r_perm = model.predict_wannier_hr(atoms_perm, r_vectors=r_vecs, dtype=torch.float64)
    layout_orig, nw = basis.layout_for_z(atoms.numbers)
    layout_perm, _ = basis.layout_for_z(atoms_perm.numbers)
    orig_slices_by_atom: dict[int, list[int]] = {}
    for sl in layout_orig:
        orig_slices_by_atom.setdefault(sl.atom_idx, []).extend(range(sl.orb_start, sl.orb_end))
    perm_orb_idx: list[int] = []
    for new_a, old_a in enumerate(perm):
        perm_orb_idx.extend(orig_slices_by_atom[old_a])
    assert len(perm_orb_idx) == nw and len(layout_perm) == len(layout_orig)
    p_idx_t = torch.tensor(perm_orb_idx, dtype=torch.long)
    h_r_expected = h_r[:, p_idx_t, :][:, :, p_idx_t]
    perm_hr_err = float((h_r_perm - h_r_expected).abs().max().item())
    assert perm_hr_err < 1e-12, f"Permutation equivariance failed on H(R): {perm_hr_err}"
    eigs_perm, _, _ = bloch_bands_and_velocities(h_r_perm, r_vecs, deg, k_test, atoms_perm.cell.array)
    assert float((eigs_perm - eigs_0).abs().max().item()) < 1e-11
    print("[PASS] O(3) rotation + roto-inversion + permutation equivariance, subset R invariance & Hermiticity")


def test_analytical_bloch_velocity_canonicalize_and_hr_io():
    atoms = _make_distorted_hydride()
    r_vecs, deg = enumerate_lattice_r_vectors(atoms.cell.array, cutoff=4.2)
    rng = np.random.default_rng(42)
    nw = 28
    raw = rng.standard_normal((len(r_vecs), nw, nw)) * 0.25
    r_map = {(int(r[0]), int(r[1]), int(r[2])): i for i, r in enumerate(r_vecs)}
    neg = [r_map[(-int(r[0]), -int(r[1]), -int(r[2]))] for r in r_vecs]
    h_sym = 0.5 * (raw + np.swapaxes(raw[neg], 1, 2))

    with tempfile.TemporaryDirectory() as td:
        hr_file = Path(td) / "wannier90_hr.dat"
        write_wannier90_hr(hr_file, r_vecs, deg, h_sym)
        r2, d2, h2 = read_wannier90_hr(hr_file)
        assert np.array_equal(r_vecs, r2)
        assert np.allclose(deg, d2)
        assert np.max(np.abs(h_sym - h2)) < 1e-7

    # Verify VASP [-0.5, 0.5) unwrapping preserves Bloch eigenvalues identically even across s=0.52 > 0.5
    basis = WannierBasisSpec({"La": (0, 1, 2, 3), "S": (0, 1, 2), "H": (0,)})
    r_can, d_can, h_can = canonicalize_vasp_hr_to_poscar(atoms, basis, r_vecs, deg, h_sym)
    k_pts = np.array([[0.17, -0.23, 0.31], [-0.37, 0.41, -0.19]], dtype=np.float64)
    e_raw, _, _ = bloch_bands_and_velocities(
        torch.as_tensor(h_sym, dtype=torch.float64), r_vecs, deg, k_pts, atoms.cell.array
    )
    e_can, _, _ = bloch_bands_and_velocities(
        torch.as_tensor(h_can, dtype=torch.float64), r_can, d_can, k_pts, atoms.cell.array
    )
    assert float((e_raw - e_can).abs().max().item()) < 1e-12

    h_t = torch.as_tensor(h_sym, dtype=torch.float64)
    k0 = k_pts[:1]
    _, _, v_ana = bloch_bands_and_velocities(h_t, r_vecs, deg, k0, atoms.cell.array)

    # Central finite difference in Cartesian wavevector k_cart
    dk_cart = 1e-6  # 1/Angstrom
    cell_np = atoms.cell.array
    v_fd = np.zeros((nw, 3), dtype=np.float64)
    for a in range(3):
        e_hat = np.zeros(3, dtype=np.float64)
        e_hat[a] = dk_cart
        dk_frac = (e_hat / (2.0 * np.pi)) @ cell_np.T
        ep, _, _ = bloch_bands_and_velocities(h_t, r_vecs, deg, k0 + dk_frac[None, :], cell_np)
        em, _, _ = bloch_bands_and_velocities(h_t, r_vecs, deg, k0 - dk_frac[None, :], cell_np)
        de_dk_ev_a = (ep[0].numpy() - em[0].numpy()) / (2.0 * dk_cart)
        v_fd[:, a] = de_dk_ev_a * (1.0e-10 / HBAR_EV_S)

    rel_err = np.max(np.abs(v_ana[0].numpy() - v_fd)) / np.max(np.abs(v_fd))
    assert rel_err < 1e-8, f"Analytical velocity FD mismatch: {rel_err}"
    print(f"[PASS] Analytical Bloch velocity vs FD rel_err = {rel_err:.3e}, VASP canonicalize & HR I/O")


def test_tb_cutoff_continuity_and_checkpoint_guards():
    # 1. Verify C^1 smoothness across tb_cutoff (no jump at 0 neighbors <-> 1 neighbor)
    cfg = PxDEPCConfig(width=64, use_odd=True, cutoff=3.8, flow_steps=1, backbone_type="standalone")
    model = PxDEPCModel(config=cfg, device="cpu").to(torch.float64)
    basis = WannierBasisSpec({"H": (0,)})
    tb_rc = 4.2
    whead = model.attach_wannier_head(basis_spec=basis, tb_cutoff=tb_rc, n_rbf=8, edge_hidden=32).to(torch.float64)
    _init_nonzero_weights(whead, seed=77)
    model.eval()
    whead.eval()

    box = np.eye(3, dtype=np.float64) * 14.0
    a_inside = Atoms("H2", positions=[[0.0, 0.0, 0.0], [tb_rc - 1e-6, 0.0, 0.0]], cell=box, pbc=True)
    a_outside = Atoms("H2", positions=[[0.0, 0.0, 0.0], [tb_rc + 1e-6, 0.0, 0.0]], cell=box, pbc=True)
    r_q = np.array([[0, 0, 0]], dtype=np.int64)
    _, _, h_in = model.predict_wannier_hr(a_inside, r_vectors=r_q, dtype=torch.float64)
    _, _, h_out = model.predict_wannier_hr(a_outside, r_vectors=r_q, dtype=torch.float64)
    jump = float((h_in - h_out).abs().max().item())
    assert jump < 1e-9, f"Discontinuity across tb_cutoff={tb_rc}: {jump}"

    # 2. Verify from_checkpoint, ASE calculator get_wannier_hr, in-place non-Wannier reset, and NaN guard
    with tempfile.TemporaryDirectory() as td:
        w_ckpt = Path(td) / "with_wannier.pt"
        no_w_ckpt = Path(td) / "without_wannier.pt"
        model.save_checkpoint(w_ckpt)

        m_from = PxDEPCModel.from_checkpoint(w_ckpt, device="cpu").to(torch.float64)
        assert m_from.wannier_head is not None
        calc = PxDEPCCalculator(m_from, dtype=torch.float64)
        a_inside.calc = calc
        _ = a_inside.get_potential_energy()
        _, _, h_calc = a_inside.calc.get_wannier_hr(r_vectors=r_q)
        assert float((h_calc - h_in).abs().max().item()) < 1e-12

        # Save a non-Wannier checkpoint and verify in-place load clears `wannier_head`
        m_plain = PxDEPCModel(config=cfg, device="cpu").to(torch.float64)
        m_plain.save_checkpoint(no_w_ckpt)
        m_from.load_epc_checkpoint(no_w_ckpt)
        assert m_from.wannier_head is None

        # Verify corrupt non-finite Wannier weights are rejected by save_checkpoint
        with torch.no_grad():
            next(model.wannier_head.parameters()).fill_(float("nan"))
        with pytest.raises(RuntimeError, match="non-finite tensor 'wannier_head"):
            model.save_checkpoint(Path(td) / "corrupt.pt")
    print("[PASS] tb_cutoff boundary continuity, from_checkpoint, in-place reset & NaN save guard")


def test_epw_tc_conductivity_and_checkpoint_roundtrip():
    # Benchmark Allen-Dynes Tc formula on a synthetic H3S-like bimodal spectrum (lambda ~ 2.0, w_log ~ 115 meV)
    w = np.linspace(1.0, 220.0, 600)
    a2f = 1.4 * (0.75 * np.exp(-0.5 * ((w - 85.0) / 14.0) ** 2) + 1.45 * np.exp(-0.5 * ((w - 155.0) / 18.0) ** 2))
    tc_res = allen_dynes_tc(w, a2f, mu_star=0.10)
    assert 1.5 < tc_res["lambda_epc"] < 2.6
    assert 150.0 < tc_res["tc_allen_dynes_K"] < 260.0
    assert tc_res["tc_allen_dynes_K"] > tc_res["tc_mcmillan_K"]

    # End-to-end PxD-EPW pipeline on an H3S unit cell
    cell = np.eye(3) * 2.98
    scaled = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ]
    )
    atoms = Atoms("S2H6", scaled_positions=scaled, cell=cell, pbc=True)
    cfg = PxDEPCConfig(width=64, use_odd=True, cutoff=3.8, flow_steps=2, backbone_type="standalone")
    model = PxDEPCModel(config=cfg, device="cpu")
    _init_nonzero_weights(model.backbone, seed=11)
    basis = WannierBasisSpec({"S": (0, 1, 2), "H": (0,)})
    whead = model.attach_wannier_head(basis_spec=basis, tb_cutoff=4.5, n_rbf=8, edge_hidden=32)
    _init_nonzero_weights(whead, seed=22)

    # Set Fermi level at median band energy so metallic Fermi surface exists
    r_v, d_v, hr_init = model.predict_wannier_hr(atoms)
    e_sample, _, _ = bloch_bands_and_velocities(
        hr_init, r_v, d_v, np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]), cell
    )
    ef_test = float(e_sample.median().item())

    epw = compute_epw_tc_and_conductivity(
        model,
        whead,
        atoms,
        fermi_eV=ef_test,
        k_mesh=(4, 4, 4),
        temperatures_K=(100.0, 200.0, 300.0),
        fs_smearing_eV=0.5,
        min_phonon_meV=0.5,
    )
    assert epw["N_EF_total_states_eV_cell"] > 0.0
    sigmas = [row["sigma_isotropic_S_m"] for row in epw["epc_conductivity_vs_T"]]
    rhos = [row["resistivity_uOhm_cm"] for row in epw["epc_conductivity_vs_T"]]
    assert all(s > 0.0 for s in sigmas)
    assert rhos[2] >= rhos[0], f"Expected metallic resistivity to increase with T, got {rhos}"

    # Verify unified checkpoint save & reload preserves Wannier head bitwise!
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "combined.pt"
        model.save_checkpoint(ckpt)
        m2 = PxDEPCModel.from_checkpoint(ckpt, device="cpu")
        assert m2.wannier_head is not None
        _, _, hr_reload = m2.predict_wannier_hr(atoms, r_vectors=r_v)
        assert float((hr_reload - hr_init).abs().max().item()) < 1e-7
    print("[PASS] End-to-end PxD-EPW Tc + EPC conductivity sigma(T) + unified checkpoint round-trip")


def test_auto_fermi_solver_shift_invariance_and_blind_cli():
    from ase.io import write as ase_write
    import json

    # 1. Exact electron conservation & global electrostatic shift invariance across all 3 schemes
    atoms = _make_distorted_hydride()  # La + S + 3 H -> 9 + 6 + 3 = 18 active Wannier electrons
    cfg = PxDEPCConfig(width=64, use_odd=True, cutoff=3.8, flow_steps=1, backbone_type="standalone")
    model = PxDEPCModel(config=cfg, device="cpu").to(torch.float64)
    basis = WannierBasisSpec(
        {"La": (0, 1, 2, 3), "S": (0, 1, 2), "H": (0,)},
        valence_electrons_by_symbol={"La": 9.0, "S": 6.0, "H": 1.0},
        fermi_aligned=True,
    )
    whead = model.attach_wannier_head(basis_spec=basis, tb_cutoff=4.4, n_rbf=8, edge_hidden=32).to(torch.float64)
    _init_nonzero_weights(whead, seed=314)

    r_v, deg_v, hr_0 = model.predict_wannier_hr(atoms, dtype=torch.float64)
    shift_ev = 13.725
    hr_shifted = shift_hr_onsite_energy(r_v, hr_0, shift_ev, deg=deg_v)

    k_grid = np.array(
        [(i / 6, j / 6, l / 6) for i in range(6) for j in range(6) for l in range(6)],
        dtype=np.float64,
    )
    eigs_0, _, _ = bloch_bands_and_velocities(hr_0, r_v, deg_v, k_grid, atoms.cell.array)
    eigs_s, _, _ = bloch_bands_and_velocities(hr_shifted, r_v, deg_v, k_grid, atoms.cell.array)
    assert float((eigs_s - (eigs_0 + shift_ev)).abs().max().item()) < 1e-12

    ne_expect, src = basis.wannier_electrons_for_z(atoms.numbers)
    assert ne_expect == 18.0 and src == "basis_spec_valence"

    for scheme in ("gaussian", "fermi-dirac", "methfessel-paxton"):
        sol_0 = solve_fermi_level(eigs_0, nelect_wannier=ne_expect, smearing_eV=0.20, scheme=scheme)
        sol_s = solve_fermi_level(eigs_s, nelect_wannier=ne_expect, smearing_eV=0.20, scheme=scheme)
        assert abs(sol_0["nelect_integrated"] - ne_expect) < 1e-10
        assert abs((sol_s["fermi_eV"] - sol_0["fermi_eV"]) - shift_ev) < 1e-11, (
            f"Shift invariance failed for {scheme}: {sol_s['fermi_eV'] - sol_0['fermi_eV']} vs {shift_ev}"
        )

    # Guard against out-of-range electron counts and ambiguous transition-metal semi-core defaults
    with pytest.raises(ValueError, match="nelect_wannier"):
        solve_fermi_level(eigs_0, nelect_wannier=2.0 * eigs_0.shape[1] + 2.0)
    ambig_spec = WannierBasisSpec({"Ti": (0, 1, 2), "H": (0,)})
    with pytest.raises(ValueError, match="Cannot automatically infer active Wannier electron count for element 'Ti'"):
        ambig_spec.wannier_electrons_for_z(np.array([22, 1]))
    ne_ovr, src_ovr = ambig_spec.wannier_electrons_for_z(np.array([22, 1]), valence_override="Ti=4,H=1")
    assert ne_ovr == 5.0 and src_ovr == "valence_override"

    # 2. Model/Calculator band+Fermi API and electrostatic-offset invariance of blind EPW T_c & sigma(T)
    _init_nonzero_weights(model.backbone, seed=315)
    k_path = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [0.5, 0.0, 0.5]], dtype=np.float64)
    bf_0 = model.predict_wannier_bands_and_fermi(atoms, k_mesh=(6, 6, 6), k_points=k_path, dtype=torch.float64)
    assert bf_0["nelect_wannier"] == 18.0

    # Shift baseline onsite_level of all elements by +9.5 eV and verify blind EPW observables stay identical!
    # Run on a 2-atom distorted LaH cell in float64 so full finite-difference dH/du completes quickly
    lah_small = Atoms(
        symbols=["La", "H"],
        scaled_positions=[[0.01, -0.02, 0.01], [0.49, 0.51, 0.48]],
        cell=atoms.cell.array,
        pbc=True,
    )
    epw_0 = compute_epw_tc_and_conductivity(
        model,
        whead,
        lah_small,
        fermi_eV=None,
        k_mesh=(4, 4, 4),
        temperatures_K=(100.0, 300.0),
        fs_smearing_eV=0.45,
        min_phonon_meV=0.5,
    )
    with torch.no_grad():
        whead.onsite_level.weight.add_(9.5)
    bf_s = model.predict_wannier_bands_and_fermi(atoms, k_mesh=(6, 6, 6), k_points=k_path, dtype=torch.float64)
    assert abs((bf_s["fermi_eV"] - bf_0["fermi_eV"]) - 9.5) < 1e-11
    assert float((bf_s["eigs_k_rel_fermi"] - bf_0["eigs_k_rel_fermi"]).abs().max().item()) < 1e-11

    epw_s = compute_epw_tc_and_conductivity(
        model,
        whead,
        lah_small,
        fermi_eV=None,
        k_mesh=(4, 4, 4),
        temperatures_K=(100.0, 300.0),
        fs_smearing_eV=0.45,
        min_phonon_meV=0.5,
    )
    assert abs((epw_s["fermi_eV"] - epw_0["fermi_eV"]) - 9.5) < 1e-10
    assert abs(
        epw_s["superconductivity"]["mu_star_0.10"]["tc_allen_dynes_K"]
        - epw_0["superconductivity"]["mu_star_0.10"]["tc_allen_dynes_K"]
    ) < 1e-9
    assert abs(
        epw_s["epc_conductivity_vs_T"][-1]["sigma_isotropic_S_m"]
        - epw_0["epc_conductivity_vs_T"][-1]["sigma_isotropic_S_m"]
    ) / max(epw_0["epc_conductivity_vs_T"][-1]["sigma_isotropic_S_m"], 1.0) < 1e-10

    # 3. Blind CLI (`pxd-epw` without `--fermi` and `pxd-epc-predict --hr-out`) + enriched WannierBasisSpec round-trip
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        poscar_p = td_p / "POSCAR"
        ckpt_p = td_p / "wannier_auto_ef.pt"
        epw_json = td_p / "epw.json"
        pred_json = td_p / "pred.json"
        hr_dat = td_p / "wannier90_hr.dat"

        # Test on lightweight 2-atom H2 cell so CLI end-to-end finishes in < 1s
        h2 = Atoms("H2", scaled_positions=[[0.0, 0.0, 0.0], [0.48, 0.50, 0.52]], cell=np.eye(3) * 2.6, pbc=True)
        ase_write(poscar_p, h2, format="vasp")
        m_cli = PxDEPCModel(config=cfg, device="cpu")
        _init_nonzero_weights(m_cli.backbone, seed=5)
        wh_cli = m_cli.attach_wannier_head(
            basis_spec=WannierBasisSpec(
                {"H": (0, 1)},
                valence_electrons_by_symbol={"H": 1.0},
                fermi_aligned=True,
            ),
            tb_cutoff=3.8,
            n_rbf=6,
            edge_hidden=24,
        )
        _init_nonzero_weights(wh_cli, seed=6)
        m_cli.save_checkpoint(ckpt_p)

        epw_main(
            [
                str(poscar_p),
                "--ckpt",
                str(ckpt_p),
                "--kmesh",
                "4",
                "4",
                "4",
                "--temps",
                "100",
                "300",
                "--json-out",
                str(epw_json),
                "--device",
                "cpu",
            ]
        )
        epw_rep = json.loads(epw_json.read_text(encoding="utf-8"))
        assert epw_rep["fermi_source"] == "auto_basis_spec_valence"
        assert epw_rep["nelect_wannier_cell"] == 2.0

        predict_main(
            [
                str(poscar_p),
                "--ckpt",
                str(ckpt_p),
                "--hr-out",
                str(hr_dat),
                "--json-out",
                str(pred_json),
                "--device",
                "cpu",
            ]
        )
        pred_rep = json.loads(pred_json.read_text(encoding="utf-8"))
        assert pred_rep["wannier_nelect"] == 2.0
        assert np.isfinite(pred_rep["wannier_fermi_eV"])
        assert hr_dat.is_file()
    print("[PASS] Auto-Fermi electron conservation, electrostatic shift invariance & blind CLI")


def _wannier_training_script(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import train_hydride_wannier_epw
    return train_hydride_wannier_epw


def _write_wannier_training_group(root, *, distances=(1.0, 3.3, 1.3, 1.4)):
    import json
    from ase.io import write

    group = root / "groups" / "H2"
    group.mkdir(parents=True, exist_ok=True)
    records = []
    k = np.array([[0., 0., 0.], [0.25, 0., 0.]])
    for i, distance in enumerate(distances):
        cfg = "ref" if i == 0 else f"mode_{i}"
        split = ("train", "train", "val", "test")[i]
        atoms = Atoms("H2", cell=[4] * 3, positions=[[0, 0, 0], [distance, 0, 0]], pbc=True)
        poscar = group / f"{cfg}.vasp"
        write(poscar, atoms, format="vasp")
        path = group / f"{cfg}.npz"
        sid = f"H2_{cfg}"
        ref_id = "H2_ref" if i else ""
        ef = 4.0 + i
        hr = np.array([[ef - 1, 0.2], [0.2, ef + 1]])
        eigs = np.tile(np.linalg.eigvalsh(hr), (2, 1))
        np.savez(path, sample_id=sid, ref_id=ref_id, split=split, k_points=k, dft_eigs=eigs,
                 fermi_eV=ef, r_vectors=np.zeros((1, 3), dtype=int), deg=np.ones(1), h_r=hr[None])
        if not i:
            np.savez(group / "ref_dft_path.npz", k_path=k, dft_path_eigs=eigs, fermi_eV=ef)
        records.append(dict(id=sid, cfg=cfg, split=split, ref_id=ref_id,
                            poscar=str(poscar), wannier_npz=str(path)))
    report = dict(group="H2", family="H2", num_wann=2, records=records, projections=["H: s"])
    (group / "group_validation.json").write_text(json.dumps(report))
    return group, report


def test_wannier_training_rejects_split_leaks_and_truncated_metrics(tmp_path, monkeypatch):
    import json

    script = _wannier_training_script(monkeypatch)
    group, report = _write_wannier_training_group(tmp_path)
    path = group / "group_validation.json"
    for idx, fields, error in (
        (0, {"split": "test"}, "ref_id"),
        (0, {"split": "val"}, "ref_id"),
        (3, {"id": "H2_ref"}, "duplicate"),
        (1, {"ref_id": "H2_mode_3"}, "ref_id"),
        (1, {"ref_id": "missing"}, "ref_id"),
        (1, {"split": "dev"}, "split"),
    ):
        data = json.loads(json.dumps(report))
        data["records"][idx].update(fields)
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match=error):
            script._group_reports(tmp_path)
    with pytest.raises(ValueError, match="Cannot match"):
        script.injective_window_metrics_np(np.array([[0., 1.]]), np.array([[0.]]), 0)
    with pytest.raises(ValueError, match="No DFT"):
        script.injective_window_metrics_np(np.array([[10.]]), np.array([[0.]]), 0)


def test_wannier_training_cache_validates_state_config_and_atoms(tmp_path, monkeypatch):
    script = _wannier_training_script(monkeypatch)
    _write_wannier_training_group(tmp_path, distances=(1.0,))
    model = PxDEPCModel().double()
    cache = tmp_path / "cached_h1_s1.pt"
    torch.save({"H2_ref": {}}, cache)  # unversioned cache must not be trusted
    calls = []
    forward = model.forward_graph

    def counted(*args, **kwargs):
        calls.append(1)
        return forward(*args, **kwargs)

    monkeypatch.setattr(model, "forward_graph", counted)

    def sample(aligned=False):
        return script.load_and_cache_wannier_dataset(model, tmp_path, 1.8, cache, aligned)[0][0]

    original, aligned = sample(), sample(True)
    assert len(calls) == 1
    assert aligned.pos.dtype == aligned.h_1.dtype == aligned.h_r_target.dtype == torch.float64
    assert aligned.fermi_eV == 0.0
    torch.testing.assert_close(aligned.w90_grid_eigs, original.w90_grid_eigs - 4.)
    np.testing.assert_allclose(aligned.dft_grid_eigs, original.dft_grid_eigs - 4.)
    torch.testing.assert_close(aligned.h_r_target[aligned.r0_idx],
                               original.h_r_target[original.r0_idx] - 4. * torch.eye(2))
    _write_wannier_training_group(tmp_path, distances=(1.5,))
    assert sample().pos[1, 0].item() == pytest.approx(1.5)
    assert len(calls) == 2
    model.config.cutoff = 3.5
    sample()
    assert len(calls) == 3
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    assert sample().h_1.abs().max().item() == 0.
    assert len(calls) == 4


def test_wannier_training_and_eval_only_round_trip(tmp_path, monkeypatch):
    import hashlib
    import json

    script = _wannier_training_script(monkeypatch)
    _write_wannier_training_group(tmp_path)
    base, out = tmp_path / "base.pt", tmp_path / "run"
    model = PxDEPCModel()
    model.save_checkpoint(base)
    samples, _, _ = script.load_and_cache_wannier_dataset(model, tmp_path, 1.8, align_fermi=True)
    ref, moved = samples[:2]
    assert len(ref.r_vectors) == 1 and len(moved.r_vectors) == 3
    assert moved.h_r_target[(moved.r_vectors == [-1, 0, 0]).all(1), 0, 1].item() == pytest.approx(0.2)
    torch.testing.assert_close(moved.ref_hr_target[moved.r0_idx], ref.h_r_target[ref.r0_idx])
    torch.testing.assert_close(moved.w90_grid_eigs, ref.w90_grid_eigs)
    argv = ["train", "--device", "cpu", "--epc-ckpt", str(base), "--out-dir", str(out),
            "--wannier-root", str(tmp_path), "--skip-epw"]
    monkeypatch.setattr(sys, "argv", argv + ["--eval-only"])
    with pytest.raises(FileNotFoundError, match="evaluation"):
        script.main()

    seen = []
    evaluate = script.evaluate_wannier_predictions

    def observe(head, inputs, *args, **kwargs):
        seen.append((kwargs.get("split", "val"), {s.split for s in inputs}))
        return evaluate(head, inputs, *args, **kwargs)

    monkeypatch.setattr(script, "evaluate_wannier_predictions", observe)
    monkeypatch.setattr(sys, "argv", argv + ["--epochs", "1", "--align-fermi", "--tb-cutoff", "1.8"])
    script.main()
    assert seen == [("val", {"train", "val"}), ("val", {"train", "val"}), ("test", {"train", "test"})]
    trained = json.loads((out / "wannier_validation.json").read_text())
    assert trained["ml_test"]["n_test_structures"] == trained["ml_validation"]["n_val_structures"] == 1
    checkpoint = out / "PxD-ERC-Wannier-Hyd81.pt"
    sha = hashlib.sha256(checkpoint.read_bytes()).digest()
    monkeypatch.setattr(sys, "argv", argv + ["--eval-only", "--no-align-fermi"])
    with pytest.raises(SystemExit):
        script.main()
    monkeypatch.setattr(sys, "argv", argv + ["--eval-only", "--epc-ckpt", "missing-base.pt"])
    script.main()
    result = json.loads((out / "wannier_validation.json").read_text())
    assert result["training_history"] == [] and result["basis_spec"]["fermi_aligned"]
    assert result["tb_cutoff_A"] == 1.8 and result["ml_validation"] == trained["ml_validation"]
    assert hashlib.sha256(checkpoint.read_bytes()).digest() == sha



def test_interleaved_projection_reindexing_precedes_center_shifts():
    atoms = Atoms(["H", "S", "H"], scaled_positions=[[.8, 0, 0], [.2, 0, 0], [.3, 0, 0]],
                  cell=np.eye(3), pbc=True)
    basis = WannierBasisSpec({"H": (0,), "S": (0,)})
    r = np.zeros((1, 3), dtype=int)
    h = np.diag([10., 1., 2.])[None].astype(complex)
    h[0, 1, 0] = 3 + 4j
    h[0, 0, 1] = 3 - 4j
    with pytest.raises(ValueError, match="projections"):
        canonicalize_vasp_hr_to_poscar(atoms, basis, r, [2], h)
    for bad in (["S:s", "S:s"], ["H:s"], ["H:s", "S:p"], ["S:sp3", "H:s"]):
        with pytest.raises(ValueError, match="projection"):
            canonicalize_vasp_hr_to_poscar(atoms, basis, r, [2], h, projections=bad)
    rr, dd, hh = canonicalize_vasp_hr_to_poscar(atoms, basis, r, [2], 2*h,
                                                projections=["S:s", "H:s"])
    np.testing.assert_array_equal(dd, np.ones(3))
    np.testing.assert_array_equal(rr, [[-1, 0, 0], [0, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(hh[1], np.diag([1., 10., 2.]))
    assert hh[2, 0, 1] == 3+4j and hh[0, 1, 0] == 3-4j
    np.testing.assert_array_equal(hh, hh[::-1].conj().transpose(0, 2, 1))
    atoms.positions[0, 0] = .5 - 5e-10
    rr, _, hh = canonicalize_vasp_hr_to_poscar(atoms, basis, r, [1], h, projections=["S:s", "H:s"])
    assert len(rr) == 1 and hh[0, 0, 1] == 3+4j
    # Unsorted shell metadata, multiple sites per projection line, and
    # species order both different from the requested output order.
    basis = WannierBasisSpec({"H": (1, 0), "S": (0,)})
    order = basis.orbital_indices_from_projections(atoms, ["S:s", "H:p;s"])
    np.testing.assert_array_equal(order, [2, 3, 4, 1, 0, 6, 7, 8, 5])
    with pytest.raises(ValueError, match="num_wann"):
        canonicalize_vasp_hr_to_poscar(atoms, basis, r, [1], h, projections=["S:s", "H:p;s"])


def test_wannier_hr_singleton_complex_roundtrip_and_invalid_blocks(tmp_path):
    p = tmp_path / "wannier90_hr.dat"
    write_wannier90_hr(p, [[0, 0, 0]], [1], np.array([[[1.25]]]))
    assert read_wannier90_hr(p)[2].item() == 1.25
    r = [[0, 0, 0], [9999, -10240, 0], [-9999, 10240, 0]]
    h = np.array([[[1, 1j], [-1j, 2]], [[0, 1-2j], [0, 0]], [[0, 0], [1+2j, 0]]])
    write_wannier90_hr(p, r, [1, 2, 2], h)
    rr, dd, hh = read_wannier90_hr(p)
    np.testing.assert_array_equal(rr, r)
    np.testing.assert_array_equal(dd, [1, 2, 2])
    np.testing.assert_array_equal(hh, h)
    lines = p.read_text().splitlines()
    for col, value in ((0, "1"), (3, "0"), (3, "2"), (3, "1.5"), (5, "nan"), (6, "inf")):
        fields = lines[4].split()
        fields[col] = value
        p.write_text("\n".join(lines[:4] + [" ".join(fields)] + lines[5:]))
        with pytest.raises(ValueError):
            read_wannier90_hr(p)
    for invalid_deg in ([0], [1.2], [np.nan], [1, 1]):
        with pytest.raises(ValueError, match="deg"):
            write_wannier90_hr(p, r[:1], invalid_deg, h[:1])
    with pytest.raises(ValueError, match="distinct"):
        write_wannier90_hr(p, r[:1]*2, [1, 1], h[:2])


def test_wannier_validation_and_semicore_guards():
    from pxd_epc import parse_valence_spec

    for invalid in ({}, {"X": (0,)}, {"H": ()}, {"H": (0, 0)}, {"H": (1.5,)},
                    {"H": (-1,)}, {"H": (4,)}, {"H": (False,)}):
        with pytest.raises(ValueError):
            WannierBasisSpec(invalid)
    for invalid in ("H=1,H=2", "X=1", "H=NaN", "La=-1", "H=0", {"H": True}):
        with pytest.raises(ValueError):
            parse_valence_spec(invalid)
    with pytest.raises(ValueError, match="fermi_aligned"):
        WannierBasisSpec.from_dict({"shells": {"La": [0]}, "fermi_aligned": "false"})
    with pytest.raises(ValueError, match="Valence metadata"):
        WannierBasisSpec({"H": (0,)}, {"S": 6})
    for symbol, z in (("La", 57), ("Ca", 20), ("Sr", 38), ("Ba", 56)):
        with pytest.raises(ValueError, match="semi-core"):
            WannierBasisSpec({symbol: (0,)}).wannier_electrons_for_z(np.array([z]))
    hyd = WannierBasisSpec.from_dict({"H": [0], "S": [0, 1, 2], "Ca": [0, 1, 2], "La": [0, 1, 2, 3]})
    assert hyd.wannier_electrons_for_z([20, 57, 1]) == (12., "default_valence_table")
    for z in ([0], [1.1], [999], [], [[1]], [np.nan]):
        with pytest.raises(ValueError):
            hyd.layout_for_z(z)
    for invalid in ({"n_rbf": 0}, {"edge_hidden": 0}, {"tb_cutoff": np.nan}, {"tb_cutoff": 0}):
        with pytest.raises(ValueError):
            EquivariantWannierHead(hyd, **invalid)
    assert np.isfinite(EquivariantWannierHead(WannierBasisSpec({"H": (0,)}), tb_cutoff=.75).rbf_gamma)


def test_wannier_skew_and_unwrapped_r_completeness_and_cutoff_gradients():
    from itertools import product

    cell = np.array([[1., 0, 0], [9., 1, 0], [.3, .4, 2.]])
    r0, _ = enumerate_lattice_r_vectors(cell, 1.5, np.zeros((1, 3)))
    assert len(r0) == 9 and (-10, 1, 0) in map(tuple, r0)
    flat = np.array([[1., 0, 0], [1., .001, 0], [0., 0., 2.]])
    conservative, _ = enumerate_lattice_r_vectors(flat, 1.5)
    assert len(conservative) < 100000 and (1500, -1500, 0) in map(tuple, conservative)
    pos = np.array([[0., 0., 0.], [17.1, -1.7, .95]])
    expected = set()
    for shift in product(range(-60, 61), range(-4, 5), range(-2, 3)):
        disp = pos[:, None] - pos[None] + shift @ cell
        if np.linalg.norm(disp, axis=-1).min() <= 1.5:
            expected.add(shift)
    r, _ = enumerate_lattice_r_vectors(cell, 1.5, pos)
    assert set(map(tuple, r)) == expected
    for bad_cell in (np.zeros((3, 3)), np.full((3, 3), np.nan)):
        with pytest.raises(ValueError, match="cell"):
            enumerate_lattice_r_vectors(bad_cell, 1.5, pos)
    head = EquivariantWannierHead(WannierBasisSpec({"H": (0,)}), tb_cutoff=1.5).double()
    _init_nonzero_weights(head, 13)
    features = torch.zeros((2, 842), dtype=torch.float64)
    common = (features, features[:, :64], torch.tensor([1, 1]))
    args = (*common, torch.tensor(pos), torch.tensor(cell))
    all_hr = head(*args, r)
    subset = [len(r)-1, 2, 0, 2]
    torch.testing.assert_close(head(*args, r[subset]), all_hr[subset], atol=0, rtol=0)
    torch.testing.assert_close(all_hr, all_hr.flip(0).transpose(1, 2), atol=0, rtol=0)
    for bad_r in (r + .5, np.full((1, 3), np.nan), [[1, 2]]):
        with pytest.raises(ValueError, match="r_vectors"):
            head(*args, bad_r)
    # A learnable constant on-site term still has a zero position gradient.
    for x in (1.5 - 1e-7, 1.5, 1.5 + 1e-7):
        p = torch.tensor([[0., 0, 0], [x, 0, 0]], dtype=torch.float64, requires_grad=True)
        hr = head(*common, p, 8 * torch.eye(3, dtype=p.dtype), [[0, 0, 0]])
        grad, = torch.autograd.grad(hr.sum(), p)
        if x < 1.5:
            assert 0 < grad.abs().max() < 1e-6
        else:
            assert torch.count_nonzero(grad) == 0


def test_wannier_export_projection_order_cache_and_poscar(tmp_path, monkeypatch):
    import gzip
    import json
    import shutil
    from ase.io import write

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import export_hydride_wannier_suite as export

    win = tmp_path / "test.win"
    win.write_text("begin projections\nH: s\nS: s;p;d\nend projections\n")
    with pytest.raises(ValueError, match="projection order"):
        export.validate_projections(win, ["S: s;p;d", "H: s"])
    # The VASP negative scale represents volume, and Selective dynamics
    # inserts a line before the coordinate mode.
    poscar = tmp_path / "POSCAR"
    poscar.write_text("HSH\n-8\n1 0 0\n0 1 0\n0 0 1\nH S H\n1 1 1\nSelective dynamics\n"
                      "Direct\n0 0 0 T T T\n0.5 0 0 T T T\n0 0.5 0 F F F\n")
    cell, rows = export.parse_poscar_for_win(poscar)
    np.testing.assert_allclose(cell, np.eye(3)*2)
    assert [s for s, _ in rows] == ["H", "S", "H"]
    np.testing.assert_allclose(rows[1][1], [1, 0, 0])

    group = "H3S_synthetic"
    out = tmp_path / "output"
    gdir = tmp_path / "groups" / group
    records = []
    for name, x in (("ref", .499), ("moved", .501)):
        source = gdir / name
        source.mkdir(parents=True)
        xyz = np.array([[x, 0, 0], [.1, 0, 0], [.2, 0, 0], [.3, 0, 0],
                        [.4, 0, 0], [.6, 0, 0], [.7, 0, 0], [.8, 0, 0]])
        atoms = Atoms("HS2H5", scaled_positions=xyz, cell=np.eye(3)*8, pbc=True)
        write(source / "POSCAR", atoms, format="vasp", direct=True)
        (source / "CHGCAR.gz").write_bytes(gzip.compress(b"mock density"))
        (source / "OUTCAR").write_text("E-fermi : 2.0E+00 eV")
        records.append(dict(id=f"{group}_{name}", split="train" if name == "ref" else "val",
                            ref_id=None if name == "ref" else group+"_ref", chgcar="CHGCAR.gz"))
    (gdir / "POTCAR").write_text("VRHFIN =H:\nVRHFIN =S:\nVRHFIN =H:\n")
    (tmp_path / "manifest.json").write_text(json.dumps(records))

    def mock_vasp(wdir, *args, **kwargs):
        if wdir.name == "_scratch_path":
            (wdir / "EIGENVAL").write_text("\n"*5+"18 151 1\n\n"+("0 0 0 1\n1 2 1\n"*151))
        else:
            (wdir / "wannier90.win").write_text("begin projections\nS: s;p;d\nH: s\nend projections\n"
                                                "begin kpoints\n0 0 0\nend kpoints\n")
            np.savetxt(wdir / "wannier90.eig", [[i, 1, i+1] for i in range(1, 25)])
            for suffix in ("amn", "mmn"):
                (wdir / f"wannier90.{suffix}").touch()

    def mock_fit(*args, cwd, **kwargs):
        hr = np.diag(np.arange(2., 26.))[None]
        write_wannier90_hr(cwd / "wannier90_hr.dat", [[0, 0, 0]], [1], hr)
        (cwd / "wannier90.wout").touch()

    monkeypatch.setattr(export, "run_vasp", mock_vasp)
    monkeypatch.setattr(export.subprocess, "run", mock_fit)
    monkeypatch.setattr(export.os, "symlink", shutil.copyfile)
    monkeypatch.setattr(sys, "argv", ["export", "--group", group, "--suite-root", str(tmp_path),
                                     "--out-root", str(out), "--kgrid", "1"])
    export.main()
    export.main()
    report = json.loads((out / "groups" / group / "group_validation.json").read_text())
    assert report["gauge_continuity"][0]["pearson_corr_canonical"] == 1.
    assert report["ref_path_near_EF_metrics"]["mae_meV"] == 0.
    with np.load(report["records"][0]["wannier_npz"]) as labels:
        assert labels["projections"].tolist() == report["projections"] == ["S: s;p;d", "H: s"]
    (gdir / "moved" / "POSCAR").write_text((gdir / "moved" / "POSCAR").read_text()+"\n")
    with pytest.raises(ValueError, match="stale"):
        export.main()
    training = _wannier_training_script(monkeypatch)
    with pytest.raises(ValueError, match="POSCAR no longer matches"):
        training.load_and_cache_wannier_dataset(PxDEPCModel(), out, 3.5)
    records[0]["split"] = "test"
    (tmp_path / "manifest.json").write_text(json.dumps(records))
    with pytest.raises(ValueError, match="split"):
        export.main()
    records[0]["split"] = "train"
    (tmp_path / "manifest.json").write_text(json.dumps(records))
    (gdir / "POTCAR").write_text("VRHFIN =H:\nVRHFIN =S:\n")
    with pytest.raises(ValueError, match="POTCAR"):
        export.main()



def test_wannier_model_precision_device_and_live_ase_atoms(tmp_path):
    model = PxDEPCModel(PxDEPCConfig(flow_steps=0))
    head = model.attach_wannier_head(WannierBasisSpec({"H": (0,)}), tb_cutoff=2.3)
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.95, 0, 0]], cell=[5] * 3, pbc=True)
    calc = PxDEPCCalculator(model)
    atoms.calc = calc
    model.double()
    _init_nonzero_weights(head, seed=174)
    head.eval()
    r0 = torch.tensor([[0, 0, 0]])
    initial = calc.get_wannier_hr(r0)[2]
    assert initial.dtype == torch.float64
    assert model.training and not head.training
    atoms.get_potential_energy()  # ASE now has a separate snapshot of this geometry
    atoms.positions[1, 0] += 0.35
    current = calc.get_wannier_hr(r0)[2]
    assert not torch.allclose(initial, current)
    assert torch.equal(current, model.predict_wannier_hr(atoms, r0)[2])
    result = calc.get_wannier_bands_and_fermi(
        k_mesh=(2, 1, 1), velocity_direction=[0, 1, 0], k_points=[[0.25, 0, 0]]
    )
    assert result["eigs_k"].dtype == torch.float64
    assert result["fermi_solver"]["nelect_integrated"] == pytest.approx(2)
    with pytest.raises(ValueError, match="dtype"):
        model.predict_wannier_hr(atoms, r0, dtype=torch.float32)
    with pytest.raises(ValueError, match="integer"):
        calc.get_wannier_hr([[0.5, 0, 0]])
    with pytest.raises(ValueError, match="k_mesh"):
        calc.get_wannier_bands_and_fermi(k_mesh=(1.5, 2, 2))
    with pytest.raises(ValueError, match="valence_override"):
        calc.get_wannier_bands_and_fermi(nelect_wannier=2, valence_override="H=1")
    path = tmp_path / "double.pt"
    model.save_checkpoint(path)
    reloaded = PxDEPCModel.from_checkpoint(path)
    assert torch.equal(reloaded.predict_wannier_hr(atoms, r0)[2], current)
    assert PxDEPCModel.from_checkpoint(path, dtype=torch.float32).predict_wannier_hr(atoms, r0)[2].dtype == torch.float32
    if torch.cuda.is_available():
        model.cuda()
        assert calc.get_wannier_hr(r0)[2].is_cuda
        model.cpu()
        assert calc.get_wannier_hr(r0)[2].device.type == "cpu"
    model.to("meta")  # exercise migration on CPU-only runners as well
    assert model.dev == next(model.bridge.parameters()).device == torch.device("meta")


def test_wannier_checkpoint_rejects_corruption_before_replacing_live_head(tmp_path):
    model = PxDEPCModel().eval()
    head = model.attach_wannier_head(WannierBasisSpec({"H": (0,)}))
    assert not head.training
    path = tmp_path / "model.pt"
    for name in ("wannier_head", "wannier_meta", "bridge", "config"):
        with pytest.raises(ValueError, match="reserved"):
            model.save_checkpoint(path, extra={name: {}})
    model.save_checkpoint(path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    base_key, base_param = next(model.bridge.named_parameters())
    original = base_param.detach().clone()
    state["bridge"][base_key].add_(1)
    meta = state.pop("wannier_meta")
    torch.save(state, path)
    with pytest.raises(ValueError, match="incomplete Wannier"):
        model.load_epc_checkpoint(path)
    state["wannier_meta"] = dict(meta, tb_cutoff=4.0)
    torch.save(state, path)
    with pytest.raises(ValueError, match="tb_cutoff"):
        model.load_epc_checkpoint(path)
    state["wannier_meta"] = meta
    state["wannier_head"]["z_embed.weight"][0, 0] = torch.nan
    torch.save(state, path)
    with pytest.raises(RuntimeError, match="non-finite tensor 'wannier_head"):
        model.load_epc_checkpoint(path)
    assert head is model.wannier_head and torch.equal(original, base_param)
    state["wannier_head"]["z_embed.weight"] = state["wannier_head"]["z_embed.weight"].double()
    state["wannier_head"]["z_embed.weight"][0, 0] = 1e60
    torch.save(state, path)
    with pytest.raises(RuntimeError, match="non-finite tensor 'wannier_head"):
        PxDEPCModel.from_checkpoint(path, dtype=torch.float32)
    assert PxDEPCModel.from_checkpoint(path).wannier_head.z_embed.weight[0, 0].item() == 1e60


def test_wannier_hyd81_released_state_dicts(tmp_path):
    import hashlib

    # Check the actual released state without requiring fairchem or EdenGNN.
    model = PxDEPCModel()
    for name in ("PxD-ERC-Hyd81.pt", "PxD-ERC-Wannier-Hyd81.pt"):
        path = ROOT / "checkpoints" / name
        if not path.is_file():
            pytest.skip(f"Optional release artifact {name} not present")
        state = torch.load(path, map_location="cpu", weights_only=True)
        assert ("wannier_head" in state) == ("Wannier" in name)
        for module in ("bridge", "epc_head", "dos_head"):
            getattr(model, module).load_state_dict(state[module], strict=True)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "7b127f7f31fdfedc9135aac1da7cceefb8876396b417be5f7c6c697e62012524"
    meta = dict(state["wannier_meta"])
    basis = WannierBasisSpec.from_dict(meta.pop("basis_spec"))
    head = model.attach_wannier_head(basis, **meta)
    assert isinstance(head, EquivariantWannierHead)
    head.load_state_dict(state["wannier_head"], strict=True)
    standalone = tmp_path / "hybrid.pt"
    model.save_checkpoint(standalone)
    loaded = PxDEPCModel.from_checkpoint(standalone).wannier_head
    for module in (head, loaded):
        restored = module.state_dict()
        assert restored.keys() == state["wannier_head"].keys()
        for key, expected in state["wannier_head"].items():
            assert expected.dtype == restored[key].dtype and torch.equal(expected, restored[key]), key


@pytest.mark.parametrize("entry,options", [
    (epw_main, ["--fermi", "nan"]),
    (epw_main, ["--fermi", "0", "--nelect", "2"]),
    (epw_main, ["--fermi", "1", "--fermi-scheme", "gaussian"]),
    (epw_main, ["--nelect", "2", "--valence", "H=1"]),
    (epw_main, ["--temps", "300", "inf"]),
    (epw_main, ["--supercell", "1", "0", "1"]),
    (epw_main, ["--smearing", "0"]),
    (epw_main, ["--hr-out", "missing.pt"]),
    (predict_main, ["--hr-out", "hr.dat", "--json-out", "./hr.dat"]),
    (predict_main, ["--nelect", "1"]),
    (predict_main, ["--hr-out", "hr.dat", "--fermi-smearing", "nan"]),
    (predict_main, ["--hr-out", "hr.dat", "--kmesh", "0", "2", "2"]),
])
def test_wannier_cli_rejects_invalid_args_before_io(entry, options):
    with pytest.raises(ValueError, match="--"):
        entry(["missing", "--ckpt", "missing.pt", *options])


def test_wannier_cli_export_consistent_fermi_and_supercell(tmp_path):
    import json
    from pxd_epc import bloch_eigvalsh_fast

    atoms = Atoms("H", positions=[[0, 0, 0]], cell=[2.5] * 3, pbc=True)
    poscar, checkpoint = tmp_path / "POSCAR", tmp_path / "wannier.pt"
    hr, js = tmp_path / "export.dat", tmp_path / "report.json"
    atoms.write(poscar, format="vasp")
    model = PxDEPCModel(PxDEPCConfig(flow_steps=0)).double()
    head = model.attach_wannier_head(WannierBasisSpec({"H": (0,)}, fermi_aligned=True), tb_cutoff=3.0)
    _init_nonzero_weights(head)
    model.save_checkpoint(checkpoint)
    common = [str(poscar), "--ckpt", str(checkpoint), "--device", "cpu", "--hr-out", str(hr),
              "--kmesh", "3", "1", "1", "--fermi-scheme", "fermi-dirac",
              "--fermi-smearing", "0.04", "--json-out", str(js)]
    with pytest.raises(ValueError, match="nelect_wannier"):
        predict_main(common + ["--nelect", "1000"])
    assert not hr.exists() and not js.exists()
    predict_main(common)
    output = json.loads(js.read_text(encoding="utf-8"))
    assert output["wannier_fermi_aligned"] and output["wannier_k_mesh"] == [3, 1, 1]
    assert output["wannier_fermi_solver"]["scheme"] == "fermi-dirac"
    assert output["wannier_fermi_solver"]["smearing_eV"] == 0.04
    assert np.isclose(output["wannier_fermi_eV"], model.predict_wannier_bands_and_fermi(
        atoms, (3, 1, 1), smearing_eV=0.04, scheme="fermi-dirac"
    )["fermi_eV"], rtol=0, atol=1e-12)
    epw_main(common + ["--supercell", "2", "1", "1", "--nelect", "1"])
    output = json.loads(js.read_text(encoding="utf-8"))
    assert output["nelect_wannier_cell"] == output["num_wann"] == 2
    r, d, h = read_wannier90_hr(hr)
    assert h.shape == (output["nrpts"], 2, 2)
    bands = bloch_eigvalsh_fast(torch.as_tensor(h), r, d, [[i / 3, 0, 0] for i in range(3)])
    ef = solve_fermi_level(bands, 2, smearing_eV=0.04, scheme="fermi-dirac")
    assert output["fermi_eV"] == pytest.approx(ef["fermi_eV"], abs=1e-12)



@pytest.mark.parametrize("scheme", ["gaussian", "fermi-dirac", "methfessel-paxton"])
def test_weighted_filling_and_extreme_sigmas(scheme):
    from scipy.special import erfc, expit

    # Compute the target independently, using the VASP SIGMA convention.
    energies = np.array([[-0.1, 0.2], [-0.08, 0.03], [1e8, 1e9]])
    weights = np.array([0.75, 0.25, 0.])
    x = (energies - 0.017) / 0.2
    occupation = expit(-x) if scheme == "fermi-dirac" else 0.5 * erfc(x)
    if scheme == "methfessel-paxton":
        occupation -= x * np.exp(-x**2) / (2 * np.sqrt(np.pi))
    n = 2 * weights @ occupation.sum(axis=1)
    result = solve_fermi_level(energies, n, 0.2, scheme, k_weights=weights * 1e308)
    assert result["scheme"] == scheme
    assert result["fermi_eV"] == pytest.approx(0.017, abs=1e-12)
    assert result["nelect_integrated"] == pytest.approx(n, abs=1e-12)
    for sigma in [1e-15, 1e8]:
        result = solve_fermi_level([[0.]], 0.5, sigma, scheme)
        assert result["nelect_integrated"] == pytest.approx(0.5, abs=1e-12)
        assert result["dos_ef_total_states_eV_cell"] > 0
    single = solve_fermi_level([[0.]], 1., 0.2, scheme)
    expected = {"gaussian": 10 / np.sqrt(np.pi), "fermi-dirac": 2.5,
                "methfessel-paxton": 15 / np.sqrt(np.pi)}
    assert single["dos_ef_total_states_eV_cell"] == pytest.approx(expected[scheme])


def test_fermi_gap_nonmonotone_mp_and_input_guards():
    for energies, n, sigma in [([[-100., -1., 1.]], 4., 0.1), ([[-0.3, 0.3]], 2., 0.2)]:
        result = solve_fermi_level(energies, n, sigma, "methfessel-paxton")
        assert result["fermi_eV"] == 0
        assert result["scheme"] == "gaussian" and result["fallback_used"]
        assert result["nelect_integrated"] == pytest.approx(n)
        assert result["dos_ef_total_states_eV_cell"] > 0
    for weights in [[np.inf, 1], [np.nan, 1], [-1, 2], [0, 0], [[1, 2]]]:
        with pytest.raises(ValueError):
            solve_fermi_level([[0], [1]], 1., k_weights=weights)
    for n in (0., 2., -1., np.nan):
        with pytest.raises(ValueError):
            solve_fermi_level([[0]], n)
    with pytest.raises(ValueError):
        solve_fermi_level([[np.nan]], 1.)
    for r, shift, d in [([[0., 0., .1]], 1., [1]), ([[0, 0, 0]], np.inf, [1]),
                        ([[0, 0, 0]], 1., [0]), ([[0, 0, 0]]*2, 1., [1, 1])]:
        with pytest.raises(ValueError):
            shift_hr_onsite_energy(r, np.zeros((len(r), 2, 2)), shift, d)


def test_degenerate_directional_slopes_complex_precision_and_autograd():
    from pxd_epc import bloch_eigvalsh_fast

    r = [[1, 0, 0], [-1, 0, 0]]
    h = torch.tensor([[[0., .5], [-.5, 0.]], [[0., -.5], [.5, 0.]]], dtype=torch.double)
    gamma = [[0., 0., 0.]]
    unit = 1e-10 / HBAR_EV_S
    # H(Gamma) = 0. In LAPACK's default basis diagonal velocities both vanish.
    for axis in np.eye(3):
        cell = np.roll(np.eye(3), int(axis.argmax()), axis=1)
        _, u, speed = bloch_bands_and_velocities(h, r, [1, 1], gamma, cell)
        np.testing.assert_allclose(speed[0] / unit, np.stack((-axis, axis)), atol=1e-14)
        torch.testing.assert_close(u.mH @ u, torch.eye(2, dtype=u.dtype)[None])
    # Select a direction perpendicular to the splitting, then resolve the tie.
    _, _, speed = bloch_bands_and_velocities(h, r, [1, 1], gamma, np.eye(3), velocity_direction=[0, 1, 0])
    np.testing.assert_allclose(speed[0, :, 0] / unit, [-1, 1])
    hc = h.to(torch.complex128).requires_grad_()
    k = torch.tensor([[.141, .21, 0.]], dtype=torch.double, requires_grad=True)
    e = bloch_eigvalsh_fast(hc, r, [1, 1], k)
    assert e.dtype == torch.float64
    assert torch.autograd.gradcheck(lambda a, b: bloch_eigvalsh_fast(a, r, [1, 1], b), (hc, k))
    moved = shift_hr_onsite_energy([[0, 0, 0]], hc[:1], 3.25, [4])
    assert (moved[0] - hc[0]).diag().real.tolist() == [13., 13.]
    moved.real.sum().backward()
    assert torch.isfinite(hc.grad).all()
    for bad in [[0, 1], [1, np.inf], [2.5, 2]]:
        with pytest.raises(ValueError):
            bloch_eigvalsh_fast(hc, r, bad, k)


def test_two_sided_asr_unequal_masses_and_normalized_spectra():
    from pxd_epc.wannier_epw import _optical_modes, _project_force_constants, _spectra

    raw = torch.arange(36, dtype=torch.double).reshape(6, 6)
    phi = _project_force_constants(raw)
    assert phi.reshape(6, 2, 3).sum(1).abs().max() < 1e-14
    gen = torch.Generator().manual_seed(36)
    raw = torch.randn((9, 9), generator=gen, dtype=torch.double)
    phi = _project_force_constants(raw)
    assert torch.equal(phi, phi.T)
    assert phi.reshape(9, 3, 3).sum(1).abs().max() < 1e-14
    torch.testing.assert_close(_project_force_constants(phi), phi)
    spring = torch.kron(torch.tensor([[1., -1.], [-1., 1.]]), torch.eye(3)).double()
    masses = torch.tensor([1., 4.], dtype=torch.double)
    hw, pol = _optical_modes(spring, masses)
    # Analytic diatomic oscillator, including its mass-weighted polarization.
    from scipy.constants import atomic_mass, electron_volt, hbar
    expected = (hbar / electron_volt) * np.sqrt(1.25 * electron_volt / (1e-20 * atomic_mass)) * 1e3
    np.testing.assert_allclose(hw, expected, rtol=1e-7)
    np.testing.assert_allclose(pol[:3] + 4 * pol[3:], 0, atol=1e-14)
    for energy in [0.01, 2., 18., 100.]:
        l = torch.ones(1, dtype=torch.double)
        grid, a, tr = _spectra(energy * l, l, 2 * l)
        tc = allen_dynes_tc(grid, a)
        assert tc["lambda_epc"] == pytest.approx(1, abs=1e-14)
        assert float(2 * torch.trapezoid(tr / grid, grid)) == pytest.approx(2, abs=1e-14)
    # A single narrow peak with an analytic shape factor of one.
    tc = allen_dynes_tc([0., 10., 20.], [0., 1., 0.])
    assert tc["lambda_epc"] == pytest.approx(2)
    assert tc["f1"] == pytest.approx((1 + (2 / (2.46 * 1.38))**1.5)**(1 / 3))
    assert tc["f2"] == pytest.approx(1)
    assert tc["tc_allen_dynes_K"] == pytest.approx(tc["f1"] * tc["tc_mcmillan_K"])
    for bad in ([-1, 0], [1, np.nan]):
        with pytest.raises(ValueError):
            allen_dynes_tc([1., 2.], bad)
    with pytest.raises(ValueError):
        allen_dynes_tc([1., 1.], [1., 1.])


def test_midgap_on_dense_mesh_with_nonuniform_weights():
    e = np.tile([-5., 5.], (1331, 1))
    for weights in [None, np.ones(len(e)), np.linspace(1., 2., len(e))]:
        result = solve_fermi_level(e, 2., 0.1, k_weights=weights)
        assert result["fermi_eV"] == 0.
        assert result["nelect_integrated"] == pytest.approx(2., abs=1e-12)


def _epw_hydrogen():
    config = PxDEPCConfig(width=64, use_odd=True, cutoff=3.8, flow_steps=1, backbone_type="standalone")
    model = PxDEPCModel(config=config, device="cpu").double()
    head = model.attach_wannier_head(WannierBasisSpec({"H": (0,)}), tb_cutoff=4, n_rbf=8, edge_hidden=32)
    return model, head


def test_epw_noncommuting_velocity_tensor_zpe_and_az_units():
    import math
    from scipy.constants import atomic_mass, electron_volt, hbar
    from pxd_epc.wannier_epw import KB_EV_PER_K

    model, head = _epw_hydrogen()
    at = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], cell=3*np.eye(3), masses=[1., 1.], pbc=True)
    sx = torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)
    sy = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128)
    sz = torch.diag(torch.tensor([1., -1.], dtype=torch.complex128))
    phi = np.zeros((6, 6))
    phi[::3, ::3] = [[1., -1.], [-1., 1.]]
    angle = 0.71
    rot = np.array([[np.cos(angle), 0., np.sin(angle)], [0., 1., 0.], [-np.sin(angle), 0., np.cos(angle)]])

    def evaluate(axes, u):
        atoms = at.copy()
        atoms.set_cell(at.cell.array @ axes, scale_atoms=True)
        r, _ = enumerate_lattice_r_vectors(atoms.cell.array, 4.008, atoms.positions)
        h = torch.zeros((len(r), 2, 2), dtype=torch.complex128)
        dh = torch.zeros((6, *h.shape), dtype=h.dtype)
        for i, (x, y, z) in enumerate(r):
            if abs(x) + abs(y) + abs(z) == 1:
                h[i] = -0.5j * u.mH @ (x * sx + y * sy) @ u
            if x == y == z == 0:
                dh[0, i] = u.mH @ sz @ u
                dh[3, i] = -dh[0, i]
        return compute_epw_tc_and_conductivity(
            model, head, atoms, k_mesh=(1, 1, 1), temperatures_K=(300.,), min_phonon_meV=0,
            fs_smearing_eV=0.2, mesh_broadening_eV=0., precomputed_dynamical=(phi, dh, h)
        )

    # At Gamma, v_x and v_y are two noncommuting Pauli matrices. The tensor
    # needs both traces. A list of diagonal expectations loses one direction.
    bare = evaluate(np.eye(3), torch.eye(2, dtype=sx.dtype))
    rotated = evaluate(rot, (sx + sy + sz) / np.sqrt(3))
    hw_ev = hbar / electron_volt * np.sqrt(2 * electron_volt / (atomic_mass * 1e-20))
    delta = 1 / (np.sqrt(np.pi) * 0.2)
    # Two opposite displacements with |dH/du|=1 eV/Angstrom on each site.
    g2 = hbar**2 / (atomic_mass * 1e-20 * electron_volt * hw_ev)
    lam = 2 * g2 * delta / hw_ev
    for report in [bare, rotated]:
        assert report["active_phonon_meV"] == pytest.approx([hw_ev * 1e3], rel=1e-7)
        assert report["mode_lambda"] == pytest.approx([lam], rel=1e-7)
        assert report["mode_lambda_transport"] == pytest.approx([2 * lam], rel=1e-7)
        assert report["superconductivity"]["mu_star_0.10"]["lambda_epc"] == pytest.approx(lam, rel=1e-7)
        assert report["N_EF_total_states_eV_cell"] == pytest.approx(4 * delta)
        assert report["fermi_solution"]["dos_ef_total_states_eV_cell"] == pytest.approx(4 * delta)
    row = bare["epc_conductivity_vs_T"][0]
    kbt = KB_EV_PER_K * 300
    drude = 2 * electron_volt / (27e-30) * 2 * (3e-10 / HBAR_EV_S)**2 / (4 * kbt)
    omega = np.array(bare["spectral_grid_meV"])
    y = omega * .001 / (2 * kbt)
    from scipy.integrate import trapezoid
    rate = 2 * math.pi * kbt * trapezoid(2 * np.array(bare["alpha2_F_transport"]) / omega
                                         * (y / np.sinh(y))**2, omega)
    sigma = np.diag([drude, drude, 0]) * HBAR_EV_S / rate
    assert row["tau_epc_fs"] == pytest.approx(1e15 * HBAR_EV_S / rate)
    assert row["resistivity_uOhm_cm"] == pytest.approx(3e8 / sigma.trace())
    np.testing.assert_allclose(row["sigma_tensor_S_m"], sigma, rtol=1e-12)
    np.testing.assert_allclose(rotated["epc_conductivity_vs_T"][0]["sigma_tensor_S_m"],
                               rot.T @ sigma @ rot, rtol=1e-12, atol=sigma.max() * 1e-13)


def test_epw_cache_guards_supercell_and_transport_limits():
    import json

    model, head = _epw_hydrogen()
    atoms = Atoms("H", positions=[[0, 0, 0]], cell=3*np.eye(3), pbc=True)
    r, _ = enumerate_lattice_r_vectors(atoms.cell.array, 4.008, atoms.positions)
    h = torch.as_tensor((r[:, 0]**2 == 1) & (np.linalg.norm(r, axis=1) == 1), dtype=torch.double)[:, None, None]
    raw = (np.zeros((3, 3)), torch.zeros((3, *h.shape), dtype=h.dtype), h)

    def run(a=atoms, cached=raw, mesh=(4, 1, 1), **kw):
        return compute_epw_tc_and_conductivity(model, head, a, k_mesh=mesh,
                                                precomputed_dynamical=cached, **kw)

    for ef, status, sigma, rho in [(0., "no_epc_scattering", None, 0.), (15., "no_fermi_surface", 0., None)]:
        result = run(fermi_eV=ef)
        json.dumps(result, allow_nan=False)
        assert result["phonon_frequencies_meV"] == [0., 0., 0.]
        assert result["superconductivity"]["mu_star_0.10"]["lambda_epc"] == 0
        row = result["epc_conductivity_vs_T"][0]
        assert row["transport_status"] == status
        assert row["sigma_isotropic_S_m"] == sigma and row["resistivity_uOhm_cm"] == rho
        assert row["tau_epc_fs"] is None and row["hbar_inv_tau_meV"] == 0.
    for bad in [dict(mesh=(2, 1)), dict(supercell=(1, 1.1, 1)), dict(fermi_eV=np.nan),
                dict(fermi_eV=0., nelect_wannier=1.), dict(nelect_wannier=2.), dict(temperatures_K=(0.,)),
                dict(disp_step_A=0.), dict(fs_smearing_eV=np.inf), dict(mesh_broadening_eV=-1.),
                dict(mu_star_values=(0.1, 0.101)), dict(min_phonon_meV=-1.), dict(fermi_smearing_eV=np.nan),
                dict(supercell=(2, 1, 1)), dict(cached=(np.eye(4), *raw[1:])),
                dict(cached=(raw[0], raw[1][:2], h)), dict(cached=(*raw[:2], h * np.nan))]:
        with pytest.raises(ValueError):
            run(**bad)
    sc = (2, 1, 1)
    first = run(cached=None, supercell=sc, nelect_wannier=0.75, return_dynamical_cache=True)
    assert first["nelect_wannier_cell"] == 1.5
    cache = first.pop("_dynamical_cache")
    assert cache.phi.shape == (6, 6)
    assert cache.phi.reshape(6, 2, 3).sum(1).abs().max() < 1e-12
    assert model.training and head.training
    second = run(cached=cache, supercell=sc, valence_override="H=0.75")
    assert second["fermi_eV"] == pytest.approx(first["fermi_eV"])
    model.float()
    with pytest.raises(ValueError, match="precomputed_dynamical"):
        run(cached=cache, supercell=sc)
    model.double()
    changed = atoms.copy()
    changed.cell[1, 1] += .01
    for structure, dims in [(changed, sc), (atoms, (1, 2, 1)), (atoms, (1, 1, 1))]:
        with pytest.raises(ValueError, match="precomputed_dynamical"):
            run(a=structure, cached=cache, supercell=dims)
    with torch.no_grad():
        next(head.parameters()).add_(1.)
    with pytest.raises(ValueError, match="precomputed_dynamical"):
        run(cached=cache, supercell=sc)


def test_dense_plateau_half_turn_and_low_temperature_numeric_limits():
    from pxd_epc.wannier_epw import _conductivity, _spectra

    energies = np.tile([-5.] * 8 + [5.] * 22, (22**3, 1))
    result = solve_fermi_level(energies[::-1], 16., 0.1)
    assert result["fermi_eV"] == 0.
    r = [[1, 0, 0], [-1, 0, 0]]
    h = torch.ones(2, 1, 1, dtype=torch.float32)
    k = torch.tensor([[.5, 0., 0.]], requires_grad=True)
    _, _, v = bloch_bands_and_velocities(h, r, [1, 1], k, np.eye(3))
    assert torch.count_nonzero(v) == 0
    slope, = torch.autograd.grad(v.sum(), k)
    assert float(slope[0, 0]) == pytest.approx(4 * np.pi * 1e-10 / HBAR_EV_S, rel=1e-6)

    ones = torch.ones(1, dtype=torch.float64)
    w, _, tr = _spectra(150 * ones, ones, ones)
    row = _conductivity(1.9, torch.eye(3, dtype=torch.double) * 1e21, w, tr, 2.)
    assert row["transport_status"] in ("scattering_below_resolution", "no_epc_scattering")
    assert row["sigma_isotropic_S_m"] is None
    w, spec, _ = _spectra(1e-8 * ones, ones, ones)
    assert allen_dynes_tc(w, spec)["omega_log_meV"] == pytest.approx(1e-8, rel=.03)


def test_wannier_cli_only_skips_ambiguous_valence(tmp_path, monkeypatch):
    import json

    poscar, checkpoint = tmp_path / "POSCAR", tmp_path / "model.pt"
    hr, js = tmp_path / "h.dat", tmp_path / "output.json"
    atoms = Atoms("Ti", positions=[[0, 0, 0]], pbc=True, cell=[3] * 3)
    atoms.write(poscar, format="vasp")
    model = PxDEPCModel(PxDEPCConfig(flow_steps=0))
    model.attach_wannier_head(WannierBasisSpec({"Ti": (0, 1, 2)}), tb_cutoff=3.2)
    model.save_checkpoint(checkpoint)
    cmd = [str(poscar), "--ckpt", str(checkpoint), "--device", "cpu", "--hr-out", str(hr),
           "--json-out", str(js), "--kmesh", "2", "1", "1"]
    with pytest.warns(UserWarning, match="semi-core"):
        predict_main(cmd)
    report = json.loads(js.read_text(encoding="utf-8"))
    assert report["wannier_fermi_eV"] is None and hr.is_file()
    model.attach_wannier_head(
        WannierBasisSpec({"Ti": (0, 1, 2)}, valence_electrons_by_symbol={"Ti": 4}), tb_cutoff=3.2
    )
    model.save_checkpoint(checkpoint)

    def fail_solver(*args, **kwargs):
        raise ValueError("invalid spectrum")

    monkeypatch.setattr("pxd_epc.cli.solve_fermi_level", fail_solver)
    with pytest.raises(ValueError, match="invalid spectrum"):
        predict_main(cmd)


def test_wannier_r_plan_speedup_vacuum_invariance_and_multielement_training(tmp_path, monkeypatch):
    import json
    import time
    from ase.io import write
    from pxd_epc import MissingWannierValenceError

    # 1. Precomputed WannierRPlan & LRU cache: exact bitwise equality + >30x latency reduction
    atoms_bulk = _make_distorted_hydride()
    basis_bulk = WannierBasisSpec({"La": (0, 1, 2, 3), "S": (0, 1, 2), "H": (0,)})
    head_bulk = EquivariantWannierHead(basis_bulk, tb_cutoff=4.8, n_rbf=8, edge_hidden=32).double()
    _init_nonzero_weights(head_bulk, seed=901)
    r_bulk, _ = enumerate_lattice_r_vectors(atoms_bulk.cell.array, 4.8, atoms_bulk.positions)
    pos_t = torch.tensor(atoms_bulk.positions, dtype=torch.float64)
    cell_t = torch.tensor(atoms_bulk.cell.array, dtype=torch.float64)
    z_t = torch.tensor(atoms_bulk.numbers, dtype=torch.long)
    h1_t = torch.randn((len(atoms_bulk), 842), generator=torch.Generator().manual_seed(4), dtype=torch.float64)
    s1_t = h1_t[:, :64]

    hr_direct = head_bulk(h1_t, s1_t, z_t, pos_t, cell_t, r_bulk)
    plan = head_bulk.prepare_r_plan(r_bulk, pos_t, cell_t)
    hr_planned = head_bulk(h1_t, s1_t, z_t, pos_t, cell_t, r_bulk, r_plan=plan)
    assert torch.equal(hr_direct, hr_planned)

    t0 = time.perf_counter()
    for _ in range(500):
        head_bulk._prepare_eval_r_vectors(r_bulk, pos_t, cell_t)
    assert (time.perf_counter() - t0) < 0.25

    # 2. Vacuum-thickness immunity on a 2D MgB2 slab (`local_context_only=True`) + checkpoint round-trip
    def _mgb2_slab(vac_z: float) -> Atoms:
        cell = np.array([[3.08, 0.0, 0.0], [-1.54, 2.667, 0.0], [0.0, 0.0, vac_z]], dtype=np.float64)
        pos = np.array([[0.0, 0.0, 0.0], [0.0, 1.778, 1.75], [1.54, 0.889, 1.75]], dtype=np.float64)
        return Atoms("MgB2", positions=pos, cell=cell, pbc=True)

    slab_12 = _mgb2_slab(12.0)
    slab_40 = _mgb2_slab(40.0)
    cfg_slab = PxDEPCConfig(width=64, use_odd=True, cutoff=3.8, flow_steps=0, backbone_type="standalone")
    m_local = PxDEPCModel(cfg_slab, device="cpu").double()
    _init_nonzero_weights(m_local.backbone, seed=71)
    # Zero out long-range reciprocal Hartree screening (flow_steps=0 already skips it) and test local_context_only=True
    wh_local = m_local.attach_wannier_head(
        WannierBasisSpec({"Mg": (0, 1, 2), "B": (0, 1)}),
        tb_cutoff=4.2,
        n_rbf=8,
        edge_hidden=32,
        local_context_only=True,
    )
    _init_nonzero_weights(wh_local, seed=72)

    r_2d = np.array([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int64)
    _, _, hr_12 = m_local.predict_wannier_hr(slab_12, r_vectors=r_2d)
    _, _, hr_40 = m_local.predict_wannier_hr(slab_40, r_vectors=r_2d)
    assert float((hr_12 - hr_40).abs().max().item()) < 1e-13

    # Verify default DOS consistency (`fs_smearing_eV == fermi_smearing_eV == 0.20`) and checkpoint persistence
    ckpt_loc = tmp_path / "local_slab.pt"
    m_local.save_checkpoint(ckpt_loc)
    m_loc_reload = PxDEPCModel.from_checkpoint(ckpt_loc)
    assert m_loc_reload.wannier_head.local_context_only is True
    _, _, hr_40_reload = m_loc_reload.predict_wannier_hr(slab_40, r_vectors=r_2d)
    assert torch.equal(hr_40, hr_40_reload)

    # 3. Non-Hyd81 multi-element training (`MgB2` + `YH2` with `--valence Y=3`, default `--align-fermi`,
    #    frozen-window pseudo-band roll-off & paired Delta-E_nk loss)
    script = _wannier_training_script(monkeypatch)
    wroot = tmp_path / "multielem_w90"
    k_pts = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)

    for grp_name, fam, symbols, projs, nw, ef_base in (
        ("MgB2_0GPa", "MgB2", ["Mg", "B"], ["Mg: s;p", "B: s;p"], 8, 6.5),
        ("YH2_50GPa", "YH2", ["Y", "H"], ["Y: s;p;d", "H: s"], 10, 11.2),
    ):
        gdir = wroot / "groups" / grp_name
        gdir.mkdir(parents=True, exist_ok=True)
        recs = []
        for idx_c, (cfg_n, sp, dx) in enumerate((("ref", "train", 1.15), ("p1", "train", 1.21), ("p2", "val", 1.26))):
            at = Atoms(symbols, cell=[3.6, 3.6, 12.0], positions=[[0, 0, 0], [dx, 0.1, 0.0]], pbc=True)
            p_vasp = gdir / f"{cfg_n}.vasp"
            write(p_vasp, at, format="vasp")
            sid = f"{grp_name}_{cfg_n}"
            ref_id = "" if cfg_n == "ref" else f"{grp_name}_ref"
            ef_c = ef_base + 0.1 * idx_c
            diag_vals = np.linspace(ef_c - 2.5, ef_c + 6.0, nw)  # top states exceed froz_max = ef_c + 2.5!
            hr_mat = np.diag(diag_vals)
            hr_mat[0, 1] = hr_mat[1, 0] = 0.15 + 0.02 * idx_c
            eigs_c = np.tile(np.linalg.eigvalsh(hr_mat), (len(k_pts), 1))
            p_npz = gdir / f"{cfg_n}.npz"
            np.savez(
                p_npz,
                sample_id=sid,
                ref_id=ref_id,
                split=sp,
                projections=projs,
                num_wann=nw,
                k_points=k_pts,
                dft_eigs=eigs_c,
                fermi_eV=ef_c,
                froz_window_eV=np.array([ef_c - 8.0, ef_c + 2.5]),
                r_vectors=np.zeros((1, 3), dtype=int),
                deg=np.ones(1),
                h_r=hr_mat[None],
            )
            if cfg_n == "ref":
                np.savez(gdir / "ref_dft_path.npz", k_path=k_pts, dft_path_eigs=eigs_c, fermi_eV=ef_c)
            recs.append(
                dict(id=sid, cfg=cfg_n, split=sp, ref_id=ref_id, poscar=str(p_vasp), wannier_npz=str(p_npz))
            )
        (gdir / "group_validation.json").write_text(
            json.dumps(dict(group=grp_name, family=fam, num_wann=nw, projections=projs, records=recs))
        )

    base_ckpt = tmp_path / "base_epc.pt"
    out_run = tmp_path / "run_multielem"
    PxDEPCModel(cfg_slab).save_checkpoint(base_ckpt)

    base_argv = [
        "train",
        "--device",
        "cpu",
        "--epc-ckpt",
        str(base_ckpt),
        "--wannier-root",
        str(wroot),
        "--out-dir",
        str(out_run),
        "--epochs",
        "2",
        "--tb-cutoff",
        "3.2",
        "--local-context-only",
        "--skip-epw",
    ]
    # Without `--valence Y=3`, transition-metal semi-core ambiguity is caught immediately
    monkeypatch.setattr(sys, "argv", base_argv)
    with pytest.raises(MissingWannierValenceError, match="Y"):
        script.main()

    # With `--valence Y=3` (and omitting `--align-fermi` to verify default True!), training succeeds cleanly
    monkeypatch.setattr(sys, "argv", base_argv + ["--valence", "Y=3"])
    script.main()
    val_json = json.loads((out_run / "wannier_validation.json").read_text(encoding="utf-8"))
    assert val_json["basis_spec"]["fermi_aligned"] is True
    assert val_json["basis_spec"]["valence_electrons"] == {"Mg": 2.0, "B": 3.0, "Y": 3.0, "H": 1.0}
    assert np.isfinite(val_json["ml_validation"]["band_vs_dft_auto_fermi_near_EF_mae_meV"])

    trained_m = PxDEPCModel.from_checkpoint(out_run / "PxD-ERC-Wannier-Hyd81.pt")
    assert trained_m.wannier_head.local_context_only is True
    assert trained_m.wannier_head.basis_spec.fermi_aligned is True


def test_multidomain_fast_basis_and_stage4_schema(tmp_path):
    import ast
    import json
    from pxd_epc import MissingWannierValenceError, UNIFIED_WANNIER_SPECS

    # Read the producer's literal without importing or executing the fetch pipeline.
    source = (ROOT / "scripts" / "fetch_public_epc_databases.py").read_text(encoding="utf-8")
    stage4 = next(ast.literal_eval(node.value) for node in ast.parse(source).body
                  if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
                  and node.target.id == "UNIFIED_WANNIER_SPECS")
    assert len(stage4) == 57
    assert UNIFIED_WANNIER_SPECS == stage4
    hyd81 = {"H": ((0,), 1.), "S": ((0, 1, 2), 6.), "Ca": ((0, 1, 2), 2.), "La": ((0, 1, 2, 3), 9.)}
    assert {sym: stage4[sym] for sym in hyd81} == hyd81
    basis = WannierBasisSpec.unified_multidomain()
    assert basis.fermi_aligned
    assert basis.shells_by_symbol == {sym: pair[0] for sym, pair in stage4.items()}
    assert basis.valence_electrons_by_symbol == {sym: pair[1] for sym, pair in stage4.items()}
    subset = WannierBasisSpec.unified_multidomain(symbols=iter(["Y", "Nb"]), fermi_aligned=False)
    assert not subset.fermi_aligned and subset.valence_electrons_by_symbol == {"Y": 3., "Nb": 5.}
    with pytest.raises((ValueError, KeyError), match="Xe"):
        WannierBasisSpec.unified_multidomain(symbols=["H", "Xe"])
    with pytest.raises(MissingWannierValenceError):
        WannierBasisSpec(subset.shells_by_symbol).wannier_electrons_for_z(Atoms("YNb").numbers)

    path = tmp_path / "unified_wannier_basis_spec.json"
    path.write_text(json.dumps(dict(basis.to_dict(), fermi_aligned=False,
                                    default_mp_paw_pots={"Y": "Y_sv"})), encoding="utf-8")
    assert WannierBasisSpec.from_json(path).to_dict() == dict(basis.to_dict(), fermi_aligned=False)
    assert WannierBasisSpec.from_json(path, fermi_aligned=True).to_dict() == basis.to_dict()


def test_multidomain_fast_mesh_and_epw_cli(tmp_path, monkeypatch):
    import json
    from pxd_epc import auto_epw_k_mesh

    tube = Atoms("H", positions=[[10, 10, 0]], cell=[20, 20, 3.4], pbc=True)
    slab = Atoms("BN", positions=[[0, 0, 11], [1, 1, 11]], cell=[3.2, 3.2, 22], pbc=True)
    bulk = Atoms("Li", cell=[3.5] * 3, pbc=True)
    dense = bulk.repeat((1, 1, 6))
    assert auto_epw_k_mesh(tube) == (1, 1, 12)
    assert auto_epw_k_mesh(slab) == (14, 14, 1)
    assert auto_epw_k_mesh(bulk) == (12, 12, 12)
    assert auto_epw_k_mesh(dense) == (12, 12, 2)
    assert auto_epw_k_mesh(dense.cell.array) == (12, 12, 1)
    dense.pbc[0] = False
    assert auto_epw_k_mesh(dense, target_dk=2.) == (1, 4, 1)
    # A projection onto the cell normal is short even for these long, nearly parallel vectors.
    skew = np.array([[20., 0., 0.], [18., 3., 0.], [0., 0., 3.]])
    assert auto_epw_k_mesh(skew) == (12, 14, 14)
    for bad in (np.eye(2), np.zeros((3, 3)), np.full((3, 3), np.nan)):
        with pytest.raises(ValueError):
            auto_epw_k_mesh(bad)
    for bad in (dict(target_dk=0.), dict(vacuum_threshold_A=-1), dict(min_periodic_k=0), dict(max_k=3)):
        with pytest.raises(ValueError):
            auto_epw_k_mesh(tube, **bad)

    poscar, result = tmp_path / "POSCAR", tmp_path / "epw.json"
    tube.write(poscar, format="vasp")
    args = [str(poscar), "--ckpt", "unused.pt", "--device", "cpu", "--fermi", "0",
            "--json-out", str(result), "--kmesh"]
    monkeypatch.setattr(PxDEPCModel, "from_checkpoint", lambda *a, **kw: pytest.fail("premature I/O"))
    for bad in (["12", "12"], ["auto", "1"], ["2", "1", "0"]):
        with pytest.raises((SystemExit, ValueError)):
            epw_main(args + bad)

    # Run the real EPW integration with precomputed derivatives, avoiding model finite differences.
    model, head = _epw_hydrogen()
    r, _ = enumerate_lattice_r_vectors(tube.cell.array, head.tb_cutoff + .008, tube.positions)
    h = torch.as_tensor(np.abs(r[:, 2]), dtype=torch.double)[:, None, None]
    precomputed = (np.zeros((3, 3)), torch.zeros((3, *h.shape), dtype=h.dtype), h)
    tube.pbc = [False, False, True]
    assert compute_epw_tc_and_conductivity(model, head, tube, k_mesh=None, fermi_eV=0.,
                                          precomputed_dynamical=precomputed)["k_mesh"] == [1, 1, 12]
    assert tube.pbc.tolist() == [False, False, True]
    monkeypatch.setattr(PxDEPCModel, "from_checkpoint", lambda *a, **kw: model)
    monkeypatch.setattr("pxd_epc.cli.compute_epw_tc_and_conductivity",
                        lambda *a, **kw: compute_epw_tc_and_conductivity(*a, **kw, precomputed_dynamical=precomputed))
    for mesh, expected in [(["auto"], [1, 1, 12]), (["1", "1", "8"], [1, 1, 8])]:
        epw_main(args + mesh)
        assert json.loads(result.read_text(encoding="utf-8"))["k_mesh"] == expected


def test_multidomain_fast_mlwf_unitary_conversion(tmp_path, monkeypatch):
    import json
    from pxd_epc import extract_band_spectrum_from_hr

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import export_multidomain_wannier_suite as export

    atoms = Atoms("C", positions=[[10, 10, 0]], cell=[20, 20, 3.4], pbc=True)
    atoms.write(tmp_path / "POSCAR", format="vasp")
    rng = np.random.default_rng(201)
    unitary, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    hopping = rng.normal(size=(4, 4))
    h = np.stack([np.diag([-4., -1., .1, 2.]), hopping, hopping.T])
    mixed = unitary @ h @ unitary.conj().T
    assert np.max(np.abs(h - mixed)) > 1.
    r, deg = np.array([[0, 0, 0], [0, 0, 1], [0, 0, -1]]), np.array([1, 2, 2])
    k = np.array([[0., 0., 0.], [0., 0., .173], [0., 0., -.29]])
    phases = np.exp(2j * np.pi * (k @ r.T)) / deg
    expected = np.linalg.eigvalsh(np.einsum("kr,rij->kij", phases, h))
    records = []
    for tag, hr in [("original", h), ("rotated", mixed)]:
        data = extract_band_spectrum_from_hr(atoms, r, deg, hr, k_points=k, fermi_eV=.7)
        np.testing.assert_allclose(data["dft_eigs"], expected, rtol=0, atol=1e-11)
        path = tmp_path / tag / "wannier90_hr.dat"
        write_wannier90_hr(path, r, deg, hr)
        records.append(dict(id=tag, split="train", poscar="POSCAR", hr=str(path.relative_to(tmp_path)),
                            k_points=k.tolist(), fermi_eV=.7))
    stripped = extract_band_spectrum_from_hr(atoms, r, deg, mixed, k_points=k, fermi_eV=.7, n_semicore_bands=1)
    np.testing.assert_allclose(stripped["dft_eigs"], expected[:, 1:], rtol=0, atol=1e-11)
    index, out = tmp_path / "index.json", tmp_path / "converted"
    index.write_text(json.dumps(records), encoding="utf-8")
    export.main(["--mode", "convert-mlwf", "--mlwf-index", str(index), "--out-dir", str(out)])
    rows = json.loads((out / "manifest_wannier_bands.json").read_text(encoding="utf-8"))
    assert {row["id"] for row in rows} == {"original", "rotated"}
    for row in rows:
        assert not Path(row["band_npz"]).is_absolute()
        with np.load(out / row["band_npz"]) as band:
            assert set(band.files) == {"numbers", "cell", "scaled_positions", "k_points", "dft_eigs",
                                       "fermi_eV", "n_semicore_bands", "num_wann", "nelect_wannier"}
            assert band["fermi_eV"] == .7 and band["num_wann"] == band["nelect_wannier"] == 4
            np.testing.assert_allclose(band["dft_eigs"], expected, rtol=0, atol=1e-11)
    sidecar = tmp_path / "rotated" / "meta.json"
    sidecar.write_text(json.dumps(dict(fermi_eV=.7, split="test", atoms=dict(
        elements=["C"], lattice_mat=atoms.cell.array.tolist(), coords=[[.5, .5, 0.]],
    ))))
    records = export.main(["--mode", "convert-mlwf", "--mlwf-dir", str(sidecar.parent),
                           "--out-dir", str(tmp_path / "from_sidecars")])
    assert records[0]["split"] == "test" and records[0]["nkpts"] == 12


def test_multidomain_fast_stage5_run_and_harvest(tmp_path, monkeypatch):
    import gzip
    import hashlib
    import json
    import re
    import subprocess

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import export_multidomain_wannier_suite as export

    bundle = tmp_path / "06_hpc_wannier_export_bundle"
    pots = tmp_path / "pots"
    for block, species in [("Li_sv", "Li"), ("H", "H")]:
        (pots / block).mkdir(parents=True)
        (pots / block / "POTCAR").write_bytes(f"VRHFIN = {species}:\n".encode())
    density = b"test density\n"
    (bundle / "partA_nscf_from_mp_chgcar").mkdir(parents=True)
    (bundle / "CHGCAR.gz").write_bytes(gzip.compress(density))
    family, jobs, dirs = "mp-1_LiH", [], {}
    # Deliberately put the perturbation first in the index. Its H site changes VASP image.
    for cfg, x in [("opt01_p", .501), ("nscf", .499), ("ref", .499)]:
        nscf = cfg == "nscf"
        folder = (bundle / "partA_nscf_from_mp_chgcar" / family if nscf
                  else bundle / "partB_phonon_perturbed_pairs" / family / cfg)
        folder.mkdir(parents=True)
        dirs[cfg] = folder
        atoms = Atoms("LiH", cell=[4., 12., 12.], scaled_positions=[[.1, 0., 0.], [x, 0., 0.]], pbc=True)
        atoms.write(folder / "POSCAR", format="vasp", direct=True)
        (folder / "KPOINTS").write_text("Automatic\n0\nGamma\n2 1 1\n0 0 0\n")
        (folder / "INCAR").write_text(f"EDIFF = 1E-7\nNELM = 120\nICHARG = {11 if nscf else 2}\nNBANDS = 7\n")
        (folder / "wannier90.win.template").write_text("num_wann = 5\nnum_iter = 0\ndis_num_iter = 0\n")
        spec = dict(species_order=["Li", "H"], potcar_blocks=["Li_sv", "H"], kgrid=[2, 1, 1],
                    nbands_vasp=7, num_wann=5, n_semicore_bands=1,
                    mode="nscf_icharg11" if nscf else "scf_phonon_pair")
        entry = dict(split="train", chemsys="H-Li", nsites=2, num_wann=5, n_semicore_bands=1,
                     job_dir=folder.relative_to(bundle).as_posix())
        if nscf:
            spec.update(chgcar_gz_source="../../CHGCAR.gz")
            entry.update(part="partA_nscf", job_id=f"w90_nscf_{family}", material_id="mp-1",
                         formula="LiH", category="lowdim_hosts_hydrides", nelect_wannier=2.)
        else:
            entry.update(part="partB_phonon_scf", job_id=f"w90_ph_{family}_{cfg}", family=family, cfg=cfg,
                         ref_id=None if cfg == "ref" else f"w90_ph_{family}_ref")
        (folder / "job_spec.json").write_text(json.dumps(spec))
        jobs.append(entry)
    (bundle / "hpc_wannier_jobs_index.json").write_text(json.dumps(jobs))
    # Sharding the queue by groups must leave each displacement with its reference.
    assert sorted([row["job_id"] for row in group] for group in export.job_groups(bundle)) == [
        [jobs[1]["job_id"]], [jobs[2]["job_id"], jobs[0]["job_id"]]
    ]

    def setting(text, key):
        values = re.findall(rf"^\s*{key}\s*=\s*([^\n]+)", text, re.M | re.I)
        assert len(values) == 1, (key, text)
        return values[0].strip()

    vasp_runs, fits, interruptions = [], [], []
    levels = np.array([1., 2., 3.3, 3.7, 5.15, 8.])
    u = np.eye(5)
    u[np.ix_([0, 4], [0, 4])] = np.array([[1, 1], [-1, 1]]) / np.sqrt(2.)
    onsite = u @ np.diag(levels[:5]) @ u.T

    def mock_run(cmd, *, cwd, **kwargs):
        cwd = Path(cwd)
        vasp = str(cmd[0]) == "mpirun"
        cfg = next(key for key, path in dirs.items() if path == (cwd if vasp else cwd.parent))
        ef = 2.8 if cfg == "opt01_p" else 3.
        if vasp:
            vasp_runs.append(cfg)
            assert list(map(str, cmd[1:3])) == ["-np", "2"]
            assert (cwd / "POTCAR").read_bytes() == b"VRHFIN = Li:\nVRHFIN = H:\n"
            if cfg == "nscf":
                assert (cwd / "CHGCAR").read_bytes() == density
            incar, win_block = (cwd / "INCAR").read_text().split("WANNIER90_WIN", 1)
            for key, val in {"ISYM": "-1", "ISTART": "0", "LREAL": ".FALSE.", "LWANNIER90": ".TRUE.",
                             "LWRITE_MMN_AMN": ".TRUE.", "NUM_WANN": "5", "NELM": "120"}.items():
                assert setting(incar, key).upper() == val
            assert setting(win_block, "num_wann") == "5"
            assert "exclude_bands" in win_block.lower()
            assert setting(win_block, "search_shells") == "100"
            assert float(setting(win_block, "kmesh_tol")) == pytest.approx(1e-6)
            (cwd / "OUTCAR").write_text(f"E-fermi : {ef} eV\n")
            (cwd / "wannier90.win").write_text("begin projections\nLi: s;p\nH: s\nend projections\n"
                                               "begin kpoints\n0 0 0\n0.5 0 0\nend kpoints\n")
            np.savetxt(cwd / "wannier90.eig", [[i, k, e] for k in (1, 2) for i, e in enumerate(levels, 1)])
            for name in ("wannier90.amn", "wannier90.mmn", "WAVECAR"):
                (cwd / name).write_bytes(b"scratch")
        else:
            if not interruptions:
                interruptions.append(cfg)
                raise subprocess.CalledProcessError(1, cmd)
            fits.append(cfg)
            assert cwd.name == "fit_iter0" and cmd[-1] == "wannier90"
            win = (cwd / "wannier90.win").read_text()
            assert setting(win, "num_iter") == "0" and setting(win, "dis_num_iter") == "0"
            assert setting(win, "num_bands") == "6"
            assert setting(win, "mp_grid").split() == ["2", "1", "1"]
            # Ref is capped at 5.15 - .15 = 5.0, so opt01_p must inherit +2.0, not +3.5.
            assert float(setting(win, "dis_froz_max")) == pytest.approx(ef + 2.)
            assert float(setting(win, "dis_froz_min")) == pytest.approx(.5)
            hr = np.zeros((3, 5, 5))
            hr[0] = onsite
            if cfg == "opt01_p":
                hr[1, 0, 4] = hr[2, 4, 0] = onsite[0, 4]
                hr[0, 0, 4] = hr[0, 4, 0] = 0.
            write_wannier90_hr(cwd / "wannier90_hr.dat", [[0, 0, 0], [1, 0, 0], [-1, 0, 0]], [1]*3, hr)
            (cwd / "wannier90.wout").write_text("All done\n")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(export.subprocess, "run", mock_run)
    args = ["--mode", "run-and-harvest", "--bundle-dir", str(bundle), "--potcar-root", str(pots),
            "--np", "2", "--vasp-bin", "mock_vasp", "--w90-bin", "mock_w90"]
    (pots / "H" / "POTCAR").write_bytes(b"VRHFIN = He:\n")
    with pytest.raises(ValueError):
        export.main(args)
    assert not vasp_runs
    (pots / "H" / "POTCAR").write_bytes(b"VRHFIN = H:\n")
    with pytest.raises(subprocess.CalledProcessError):
        export.main(args)
    interrupted = dirs[interruptions[0]]
    assert (interrupted / "VASP_W90_DONE").is_file() and not (interrupted / "WANNIER_DONE").exists()
    export.main(args)
    export.main(args)  # A completed restart needs neither VASP nor the deleted scratch files.
    assert vasp_runs == fits and sorted(fits) == sorted(dirs)
    assert fits.index("ref") < fits.index("opt01_p")
    for folder in dirs.values():
        assert (folder / "WANNIER_DONE").exists()
        for name in ("CHGCAR", "WAVECAR", "wannier90.amn", "wannier90.mmn"):
            assert not (folder / name).exists()
    out = bundle / "exported_wannier_hr"
    rows = json.loads((out / "manifest_wannier_hr.json").read_text(encoding="utf-8"))
    assert {row["id"] for row in rows} == {job["job_id"] for job in jobs}
    for row in rows:
        assert all(not Path(row[key]).is_absolute() for key in ("wannier_npz", "poscar"))
        assert row["frozen_window_metrics"]["mae_meV"] == 0.
        with np.load(out / row["wannier_npz"]) as sample:
            assert {"sample_id", "split", "ref_id", "family", "cfg", "projections", "poscar_sha256",
                    "numbers", "cell", "positions", "fermi_eV", "froz_window_eV", "num_wann",
                    "nelect_wannier", "n_semicore_bands", "k_points", "dft_eigs", "r_vectors",
                    "deg", "h_r"} <= set(sample.files)
            assert sample["poscar_sha256"] == hashlib.sha256((out / row["poscar"]).read_bytes()).hexdigest()
            assert sample["nelect_wannier"] == 2. and sample["n_semicore_bands"] == 1
            np.testing.assert_allclose(sample["dft_eigs"], np.tile(levels, (2, 1)))
            atoms = Atoms(numbers=sample["numbers"], cell=sample["cell"], positions=sample["positions"], pbc=True)
            r, d, h = canonicalize_vasp_hr_to_poscar(atoms, WannierBasisSpec.unified_multidomain(),
                                                     sample["r_vectors"], sample["deg"], sample["h_r"],
                                                     projections=sample["projections"].tolist())
            phases = np.exp(2j * np.pi * (sample["k_points"] @ r.T)) / d
            bands = np.linalg.eigvalsh(np.einsum("kr,rij->kij", phases, h))
            np.testing.assert_allclose(bands, sample["dft_eigs"][:, :5], atol=1e-8, rtol=0)
    summary = json.loads((out / "summary_wannier_hr.json").read_text(encoding="utf-8"))
    assert summary["gauge_continuity"][0]["pearson_corr"] == pytest.approx(1.)
    # Confirm the producer's metadata and relative paths feed the trainer unchanged.
    script = _wannier_training_script(monkeypatch)
    groups, _ = script._dataset_sources(None, [out / "manifest_wannier_hr.json"], [])
    assert sorted(map(len, groups.values())) == [1, 2]
    ref_poscar = dirs["ref"] / "POSCAR"
    ref_poscar.write_bytes(ref_poscar.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="stale"):
        export.main(args)


def test_multidomain_fast_isolated_and_empty_frozen_windows(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import export_multidomain_wannier_suite as export

    job = export.Job(tmp_path, {}, {"num_wann": 1, "kgrid": [1, 1, 1]},
                     Atoms("H", cell=[4.] * 3, pbc=True), ["H: s"], 1.)
    win = tmp_path / "fit_iter0" / "wannier90.win"
    win.parent.mkdir()
    for energies in (np.array([[1.]]), np.array([[1., 1.05]])):
        # E_F is below even the lowest band, so the proposed frozen interval is inverted.
        window = export.fit_window(energies, job.nw, ef=-5., target_offset=3.5)
        export.write_fit_win(job, np.zeros((1, 3)), energies, window)
        text = win.read_text()
        assert "num_iter = 0" in text and "dis_froz_" not in text
        if energies.shape[1] == 1:
            assert "dis_" not in text
        else:
            assert "dis_num_iter = 0" in text and "dis_win_min" in text and "dis_win_max" in text


def test_multidomain_fast_taper_gradient_and_anchor_schedule(monkeypatch):
    script = _wannier_training_script(monkeypatch)
    basis = WannierBasisSpec.unified_multidomain(symbols=["C"])
    head = EquivariantWannierHead(basis, tb_cutoff=1.6, n_rbf=3, edge_hidden=8).double()
    with torch.no_grad():
        head.onsite_level.weight[6] = torch.tensor([-1., 2.])
    r = np.zeros((1, 3), dtype=np.int64)
    hr = head(torch.zeros(1, 842).double(), torch.zeros(1, 64).double(), torch.tensor([6]),
              torch.zeros(1, 3).double(), 10 * torch.eye(3).double(), r)
    eig = script.bloch_eigvalsh_fast(hr, r, [1], [[0., 0., 0.]])
    # Intruders include both in-range indices and a fifth column outside the finite basis.
    levels = torch.tensor([[-.5, 2.75, 4., 5., 6.]], dtype=eig.dtype)
    loss = script._dft_band_loss(hr, eig, levels, 0.)
    short = script._dft_band_loss(hr, eig, levels[:, :1], 0.)
    grads = torch.autograd.grad(loss, [eig, *head.parameters()], retain_graph=True, allow_unused=True)
    short_grads = torch.autograd.grad(short, head.parameters(), retain_graph=True, allow_unused=True)
    assert grads[0][0, 0] != 0 and torch.count_nonzero(grads[0][0, 1:]) == 0
    assert any(g is not None and g.abs().max() > 0 for g in grads[1:])
    for g, expected in zip(grads[1:], short_grads):
        if expected is not None:
            torch.testing.assert_close(g, expected, rtol=0, atol=0)
    empty = script._dft_band_loss(hr, eig, torch.full_like(eig, 4.), 0.)
    assert empty.item() == 0 and torch.count_nonzero(torch.autograd.grad(empty, hr)[0]) == 0
    offset = script._dft_band_loss(hr, eig, eig.detach() + 5., 5., align_fermi=False)
    assert offset.item() == pytest.approx(0., abs=1e-12)
    # Cosine taper half-weight on either side, and exact zero at both outer endpoints.
    dft = torch.tensor([[-14.5, -14.25, 2.5, 2.75]], dtype=eig.dtype)
    taper_loss = script._dft_band_loss(hr, eig, dft, 0.)
    w = (1 + 6 * torch.exp(-.5 * (dft / 2).square())) * torch.tensor([[0., .5, .5, 0.]])
    expected = (w * torch.nn.functional.smooth_l1_loss(eig, dft, beta=.015, reduction="none")).sum() / w.sum()
    torch.testing.assert_close(taper_loss, expected)
    rng = np.random.default_rng(3)
    order = script._epoch_samples(["a", "b"], list(range(23)), rng,
                                  max_bands_per_epoch=10, max_band_to_hr_ratio=2.)
    assert len(order) == 15 and set(order[::3]) == {"a", "b"}
    assert len({v for v in order if isinstance(v, int)}) == 10
    assert sorted(script._epoch_samples([], [1, 2], rng)) == [1, 2]


def test_multidomain_fast_manifest_guards_and_sibling_basis(tmp_path, monkeypatch):
    import json

    script = _wannier_training_script(monkeypatch)
    # The same periodic geometry can be stored in a different atom order and cell image.
    a = Atoms("YH", positions=[[0., 0., 0.], [1., 0., 0.]], cell=[4.] * 3, pbc=True)
    b = a[[1, 0]]
    b.positions[1] -= [4. + 1e-12, 0., 0.]
    raw, canonical = script._geometry_digests(a)
    raw2, canonical2 = script._geometry_digests(b)
    assert raw != raw2 and canonical == canonical2
    hr_path, band_path = tmp_path / "hr.json", tmp_path / "bands.json"
    for tag, atoms in [("a", a), ("b", b)]:
        np.savez(tmp_path / f"{tag}.npz", numbers=atoms.numbers, cell=atoms.cell.array,
                 positions=atoms.positions, scaled_positions=atoms.get_scaled_positions(wrap=False),
                 num_wann=10, nelect_wannier=4., n_semicore_bands=0)
    ref = dict(id="ref", split="test", cfg="ref", wannier_npz="a.npz")
    band = dict(id="bands", split="val", band_npz="b.npz")
    hr_path.write_text(json.dumps([ref]))
    band_path.write_text(json.dumps([band]))
    with pytest.raises(ValueError, match="geometry"):
        script._dataset_sources(None, [hr_path], [band_path])
    a.positions[1, 0] = 1.02
    np.savez(tmp_path / "opt.npz", numbers=a.numbers, cell=a.cell.array, positions=a.positions, num_wann=10)
    pert = dict(id="opt", split="val", cfg="opt01_p", ref_id="ref", wannier_npz="opt.npz")
    for ref_id in ("ref", "missing", "bands"):
        hr_path.write_text(json.dumps([dict(pert, ref_id=ref_id)] + ([ref] if ref_id == "ref" else [])))
        with pytest.raises(ValueError, match="ref_id"):
            script._dataset_sources(None, [hr_path], [] if ref_id == "ref" else [band_path])
    with pytest.raises(ValueError, match="uplicate sample ID"):
        script._dataset_sources(None, [], [band_path, band_path])

    groups, reports = script._dataset_sources(None, [], [band_path])
    path = tmp_path / "unified_wannier_basis_spec.json"
    path.write_text(json.dumps(dict(shells={"Y": [0, 1, 2]}, valence_electrons={"Y": 5.},
                                    fermi_aligned=False, default_mp_paw_pots={"Y": "Y_sv"})))
    spec, _ = script._resolve_basis(groups, reports, [], [band_path], "auto", None, True)
    assert spec.fermi_aligned and spec.valence_electrons_by_symbol == {"Y": 5., "H": 1.}
    explicit, _ = script._resolve_basis(groups, reports, [], [band_path], path, "Y=3", True)
    assert explicit.fermi_aligned and explicit.valence_electrons_by_symbol == {"Y": 3.}


def test_multidomain_fast_training_round_trip(tmp_path, monkeypatch):
    import hashlib
    import json
    from pxd_epc import write_band_spectrum_npz

    script = _wannier_training_script(monkeypatch)
    import train_multidomain_wannier_epw as train

    base, out = tmp_path / "base.pt", tmp_path / "run"
    model = PxDEPCModel(PxDEPCConfig(flow_steps=0, cutoff=2.3), device="cpu")
    model.save_checkpoint(base)
    hr_path = tmp_path / "manifest_wannier_hr.json"
    band_path = tmp_path / "manifest_wannier_bands.json"
    k = np.array([[0., 0., 0.], [.5, 0., 0.]])
    ref = Atoms("MgB2", cell=[4., 4., 20.], positions=[[0, 0, 10], [1.4, 0, 10], [0, 1.4, 10]], pbc=True)
    hr_rows = []
    for cfg, dx in [("opt01_p", -.02), ("ref", 0.)]:
        atoms = ref.copy()
        atoms.positions[2, 0] += dx
        atoms.wrap()
        poscar = tmp_path / (cfg + ".vasp")
        atoms.write(poscar, format="vasp", direct=True)
        sid = "MgB2_" + cfg
        ef = 5. + dx
        h = np.diag(ef + np.linspace(-3., 3., 17))
        h[0, 1] = h[1, 0] = .2 + dx
        kp = k[:1] if dx else k
        row = dict(id=sid, family="MgB2", split="train", cfg=cfg, ref_id="MgB2_ref" if dx else "",
                   wannier_npz=sid + ".npz", poscar=poscar.name, num_wann=17,
                   projections=["Mg: s;p;d", "B: s;p"], valence_electrons={"Mg": 2., "B": 3.})
        np.savez(tmp_path / row["wannier_npz"], sample_id=sid, split="train", ref_id=row["ref_id"],
                 numbers=atoms.numbers, cell=atoms.cell.array, positions=atoms.positions, num_wann=17,
                 projections=row["projections"], poscar_sha256=hashlib.sha256(poscar.read_bytes()).hexdigest(),
                 k_points=kp, dft_eigs=np.tile(np.linalg.eigvalsh(h), (len(kp), 1)), fermi_eV=ef,
                 r_vectors=np.zeros((1, 3), dtype=int), deg=np.ones(1), h_r=h[None],
                 nelect_wannier=8., n_semicore_bands=4, froz_window_eV=[ef-4., ef+2.5])
        hr_rows.append(row)
    hr_path.write_text(json.dumps(hr_rows))
    # Simulate relocation of the perturbation and retain the reference's live POSCAR.
    (tmp_path / hr_rows[0]["poscar"]).unlink()
    bands = []
    for tag, split, atoms, active in [
        ("mpband_MgB2", "train", ref, np.linspace(-2., 2., 17)),
        ("tube", "train", Atoms("Y", cell=[20, 20, 2.1], pbc=True), [-1., .2] + [4.] * 9),
        ("few", "train", Atoms("C", cell=[20, 20, 2.0], pbc=True), [-1., .3]),
        ("val_few", "val", Atoms("C", cell=[20, 20, 1.9], pbc=True), [-1., .4]),
        ("gap", "test", Atoms("C", cell=[20, 20, 1.8], pbc=True), [-6., 5.]),
    ]:
        kp = k + np.array([0., 0., .2])
        row = write_band_spectrum_npz(tmp_path / (tag + ".npz"), atoms, kp,
                                      3. + np.tile(active, (len(kp), 1)), fermi_eV=3., n_semicore_bands=2)
        row.update(id=tag, split=split, band_npz=tag + ".npz")
        bands.append(row)
    band_path.write_text(json.dumps([dict(bands[0], split="val")]))
    kwargs = dict(hr_manifest=[hr_path], band_manifest=[band_path], align_fermi=True, tb_cutoff=2.2)
    with pytest.raises(ValueError, match="geometry across data splits"):
        script.load_and_cache_wannier_dataset(model, **kwargs)
    band_path.write_text(json.dumps(bands))
    cache = out / "cached_h1_s1.pt"
    samples, _, _ = script.load_and_cache_wannier_dataset(model, cache_file=cache, **kwargs)
    by_id = {s.sample_id: s for s in samples}
    assert set(torch.load(cache, weights_only=True)["entries"]) == set(by_id)
    assert by_id["MgB2_ref"].has_hr and not by_id["mpband_MgB2"].has_hr
    moved = by_id["MgB2_opt01_p"]
    assert moved.atoms.positions[2, 0] == pytest.approx(-.02)
    assert moved.ref_w90_grid_eigs.shape == (1, 17)
    torch.testing.assert_close(moved.ref_hr_target[moved.r0_idx],
                               by_id["MgB2_ref"].h_r_target[by_id["MgB2_ref"].r0_idx])
    for s in samples:
        assert s.fermi_eV == 0.
        if not s.has_hr:
            assert s.h_r_target is s.w90_grid_eigs is s.active_r_mask is s.sig_elem_mask is None
            r, _ = enumerate_lattice_r_vectors(s.atoms.cell.array, 2.2, s.atoms.positions)
            np.testing.assert_array_equal(s.r_vectors, r)
    assert by_id["tube"].dft_grid_eigs.shape == (2, 11)
    np.testing.assert_allclose(by_id["few"].dft_grid_eigs[0], [-1., .3])

    argv = ["--device", "cpu", "--skip-epw", "--out-dir", str(out),
            "--hr-manifest", str(hr_path), "--band-manifest", str(band_path)]
    train.main(argv + ["--epc-ckpt", str(base), "--epochs", "2", "--tb-cutoff", "2.2",
                       "--n-rbf", "3", "--edge-hidden", "8", "--max-band-to-hr-ratio", "1"])
    ckpt = out / "PxD-ERC-Wannier-MultiDomain.pt"
    saved = torch.load(ckpt, weights_only=True)["wannier_meta"]
    assert saved["local_context_only"] and saved["basis_spec"]["fermi_aligned"]
    assert saved["basis_spec"]["valence_electrons"]["Y"] == 3.
    report = out / "wannier_validation.json"
    before = json.loads(report.read_text())
    assert len(before["training_history"]) == 2
    assert all(np.isfinite(e["train_loss"]) for e in before["training_history"])
    val = before["ml_validation"]
    assert val["n_val_hr_structures"] == 0 and val["n_val_band_only_structures"] == 1
    assert val["hr_active_cutoff_mae_meV"] is val["band_vs_w90_near_EF_mae_meV"] is None
    assert np.isfinite(val["band_vs_dft_near_EF_mae_meV"])
    assert before["ml_test"]["band_vs_dft_near_EF_mae_meV"] is None
    assert np.isfinite(before["ml_test"]["auto_fermi_mae_meV"])
    train.main(argv + ["--eval-only"])
    after = json.loads(report.read_text())
    assert after["training_history"] == [] and after["ml_validation"] == val
    assert after["ml_test"] == before["ml_test"]
    # Evaluate a mixed held-out split using a training reference on a different k mesh.
    from dataclasses import replace
    head = model.attach_wannier_head(WannierBasisSpec.from_dict(saved["basis_spec"]),
                                     tb_cutoff=2.2, n_rbf=3, edge_hidden=8, local_context_only=True)
    head.load_state_dict(torch.load(ckpt, weights_only=True)["wannier_head"], assign=True)
    mixed = script.evaluate_wannier_predictions(
        head, [by_id["MgB2_ref"], replace(moved, split="val"), by_id["val_few"]], align_fermi=True
    )
    assert mixed["n_val_hr_structures"] == mixed["n_val_band_only_structures"] == 1
    assert np.isfinite(mixed["delta_hr_active_mae_meV"]) and np.isfinite(mixed["delta_band_near_EF_mae_meV"])

    # A synthetic Tier 1-only run has no onsite labels. Reuse the same feature cache.
    train.main(["--device", "cpu", "--skip-epw", "--epc-ckpt", str(base), "--out-dir", str(out),
                "--band-manifest", str(band_path), "--epochs", "1", "--max-bands-per-epoch", "1",
                "--n-rbf", "3", "--edge-hidden", "8", "--tb-cutoff", "2.2", "--basis-spec", "unified",
                "--ckpt-name", "bands.pt", "--no-local-context-only"])
    assert (out / "bands.pt").is_file() and not json.loads(report.read_text())["local_context_only"]


def test_multidomain_audit_fixes_auto_k_predict_gapped_hr_and_minibatch(tmp_path, monkeypatch):
    import json
    from pxd_epc import PxDEPCCalculator, write_band_spectrum_npz

    script = _wannier_training_script(monkeypatch)
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import export_multidomain_wannier_suite as export
    import train_multidomain_wannier_epw as train

    # 1. `k_mesh="auto"` across `predict_wannier_bands_and_fermi`, `PxDEPCCalculator`, and `pxd-epc-predict --hr-out`
    model = PxDEPCModel(PxDEPCConfig(flow_steps=0, cutoff=2.3), device="cpu")
    spec = WannierBasisSpec.unified_multidomain(symbols=["C", "B", "N", "H", "Si"])
    model.attach_wannier_head(spec, tb_cutoff=2.2, n_rbf=3, edge_hidden=8, local_context_only=True)
    ckpt = tmp_path / "md_auto.pt"
    model.save_checkpoint(ckpt)

    tube = Atoms("CH", positions=[[10.0, 10.0, 0.2], [10.0, 10.0, 1.3]], cell=[20.0, 20.0, 3.4], pbc=True)
    bf = model.predict_wannier_bands_and_fermi(tube, k_mesh="auto")
    assert bf["k_mesh"] == [1, 1, 12] and bf["eigs_grid"].shape == (12, 5)
    calc = PxDEPCCalculator(model)
    tube_c = tube.copy()
    tube_c.calc = calc
    assert calc.get_wannier_bands_and_fermi(k_mesh="auto")["k_mesh"] == [1, 1, 12]

    poscar = tmp_path / "tube.vasp"
    hr_out = tmp_path / "tube_hr.dat"
    json_out = tmp_path / "pred.json"
    tube.write(poscar, format="vasp")
    predict_main([str(poscar), "--ckpt", str(ckpt), "--hr-out", str(hr_out), "--kmesh", "auto",
                  "--json-out", str(json_out), "--device", "cpu"])
    pred_rep = json.loads(json_out.read_text(encoding="utf-8"))
    assert pred_rep["wannier_k_mesh"] == [1, 1, 12] and hr_out.is_file()

    # 2. Stage-5 `manifest_hr` wide-gap / narrow-frozen-window negative control safety in validation
    hr_manifest = tmp_path / "hr_gapped.json"
    band_manifest = tmp_path / "band_extra.json"
    bn = Atoms("BN", positions=[[0.0, 0.0, 10.0], [1.45, 0.0, 10.0]], cell=[3.2, 3.2, 20.0], pbc=True)
    h_bn = np.diag([-7.5, -6.2, -5.8, -5.4, 5.2, 5.8, 6.4, 7.1])
    k2 = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    np.savez(
        tmp_path / "bn_val.npz",
        sample_id="w90_nscf_BN", split="val", ref_id="",
        numbers=bn.numbers, cell=bn.cell.array, positions=bn.positions, num_wann=8,
        projections=["B: s;p", "N: s;p"], k_points=k2,
        dft_eigs=np.tile(np.linalg.eigvalsh(h_bn), (2, 1)), fermi_eV=0.0,
        r_vectors=np.zeros((1, 3), dtype=int), deg=np.ones(1), h_r=h_bn[None],
        nelect_wannier=8.0, n_semicore_bands=0, froz_window_eV=[-8.0, -8.0],
    )
    np.savez(
        tmp_path / "bn_train.npz",
        sample_id="w90_nscf_BN_tr", split="train", ref_id="",
        numbers=bn.numbers, cell=np.diag([3.25, 3.25, 20.0]), positions=bn.positions, num_wann=8,
        projections=["B: s;p", "N: s;p"], k_points=k2,
        dft_eigs=np.tile(np.linalg.eigvalsh(h_bn), (2, 1)), fermi_eV=0.0,
        r_vectors=np.zeros((1, 3), dtype=int), deg=np.ones(1), h_r=h_bn[None],
        nelect_wannier=8.0, n_semicore_bands=0, froz_window_eV=[-8.0, 6.0],
    )
    hr_manifest.write_text(json.dumps([
        dict(id="w90_nscf_BN_tr", split="train", cfg="ref", wannier_npz="bn_train.npz",
             num_wann=8, projections=["B: s;p", "N: s;p"], valence_electrons={"B": 3.0, "N": 5.0}),
        dict(id="w90_nscf_BN", split="val", cfg="ref", wannier_npz="bn_val.npz",
             num_wann=8, projections=["B: s;p", "N: s;p"], valence_electrons={"B": 3.0, "N": 5.0}),
    ]), encoding="utf-8")

    # Tier-1 band sample: one colliding across splits with `bn` (val -> train) + one Tier-1-only element `Si`
    si = Atoms("Si", positions=[[0.0, 0.0, 0.0]], cell=[2.8, 2.8, 2.8], pbc=True)
    b_dup = write_band_spectrum_npz(tmp_path / "bn_dup.npz", bn, k2, np.tile(np.linalg.eigvalsh(h_bn), (2, 1)),
                                    fermi_eV=0.0, basis_spec=spec)
    b_dup.update(id="mpband_BN_dup", split="train", band_npz="bn_dup.npz")
    b_si = write_band_spectrum_npz(tmp_path / "si_band.npz", si, k2,
                                   np.tile(np.linspace(-3.0, 3.0, 9), (2, 1)), fermi_eV=0.0, basis_spec=spec)
    b_si.update(id="mpband_Si", split="train", band_npz="si_band.npz")
    band_manifest.write_text(json.dumps([b_dup, b_si]), encoding="utf-8")

    # Default strict leak check rejects cross-split duplicate; `--dedup-band-against-hr` drops only `b_dup`.
    with pytest.raises(ValueError, match="geometry across data splits"):
        script.load_and_cache_wannier_dataset(model, hr_manifest=[hr_manifest], band_manifest=[band_manifest],
                                              align_fermi=True, tb_cutoff=2.2)
    deduped, _, _ = script.load_and_cache_wannier_dataset(
        model, hr_manifest=[hr_manifest], band_manifest=[band_manifest],
        align_fermi=True, tb_cutoff=2.2, dedup_band_against_hr=True,
    )
    assert {s.sample_id for s in deduped} == {"w90_nscf_BN_tr", "w90_nscf_BN", "mpband_Si"}

    # 3. End-to-end mini-batch (`--batch-size 2`) training with gapped HR val + Tier-1-only `Si` shell init
    run_out = tmp_path / "audit_train"
    base_ckpt = tmp_path / "base_no_w90.pt"
    PxDEPCModel(PxDEPCConfig(flow_steps=0, cutoff=2.3), device="cpu").save_checkpoint(base_ckpt)
    train.main([
        "--device", "cpu", "--skip-epw", "--epc-ckpt", str(base_ckpt), "--out-dir", str(run_out),
        "--hr-manifest", str(hr_manifest), "--band-manifest", str(band_manifest),
        "--dedup-band-against-hr", "--batch-size", "2", "--epochs", "2",
        "--tb-cutoff", "2.2", "--n-rbf", "3", "--edge-hidden", "8",
    ])
    trained_sd = torch.load(run_out / "PxD-ERC-Wannier-MultiDomain.pt", weights_only=True)["wannier_head"]
    # Si (Z=14) was absent from HR data, so its s (l=0) and p (l=1) baseline levels inherited distinct shell means!
    si_lvls = trained_sd["onsite_level.weight"][14]
    assert float(abs(si_lvls[0] - si_lvls[1])) > 0.1
    val_rep = json.loads((run_out / "wannier_validation.json").read_text(encoding="utf-8"))["ml_validation"]
    assert val_rep["hr_active_cutoff_mae_meV"] is not None and val_rep["auto_fermi_mae_meV"] is not None

    # 4. HPC OpenMP oversubscription guard in `export_multidomain_wannier_suite._run`
    captured_omp = []
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(
        export.subprocess, "run",
        lambda cmd, **kw: (captured_omp.append(kw["env"]["OMP_NUM_THREADS"]),
                           export.subprocess.CompletedProcess(cmd, 0))[1],
    )
    export._run(["mpirun", "-np", "16", "vasp"], tmp_path, "v.log", default_omp_threads=1)
    export._run(["wannier90.x", "wannier90"], tmp_path, "w.log", default_omp_threads=4)
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    export._run(["wannier90.x", "wannier90"], tmp_path, "w2.log", default_omp_threads=4)
    assert captured_omp == ["1", "4", "2"]


def test_wannier_poison_quarantine_and_buffer_band_exclusion(tmp_path, monkeypatch):
    import json
    from pxd_epc import write_band_spectrum_npz, write_wannier90_hr

    script = _wannier_training_script(monkeypatch)
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import export_multidomain_wannier_suite as export

    # 1. outer_window_max excludes VASP's top 4 unconverged Davidson buffer bands and centers on a gap
    eigs = np.array([
        [-5.0, -2.0, 0.5, 2.2, 4.0, 5.2, 6.8, 9.5, 13.0, 14.2, 15.1, 16.4],
        [-4.8, -1.8, 0.7, 2.4, 4.3, 5.4, 7.0, 9.8, 12.8, 14.0, 15.3, 16.8],
    ])
    wmax_ref = export.outer_window_max(eigs, nw=5, ef=1.0)
    assert 4.35 <= wmax_ref <= 12.78  # strictly above band #5 (4.3) and strictly below top-4 buffer (12.8)
    assert float(np.min(np.abs(eigs - wmax_ref))) >= 0.15
    # Family-locked win_offset preserves outer window across small phonon E_F shift
    wmax_child = export.outer_window_max(eigs + 0.03, nw=5, ef=1.03, win_offset=wmax_ref - 1.0)
    assert wmax_child == pytest.approx(wmax_ref + 0.03)

    # 2. Poison-data quarantine gates in Stage-5 harvest (imag H(R), SCF NELM, near-EF MAE, pair jump, poisoned ref)
    bundle = tmp_path / "poison_bundle"
    bundle.mkdir()
    atoms = Atoms("H", positions=[[0.0, 0.0, 0.0]], cell=[4.0, 4.0, 4.0], pbc=True)
    index_rows = []

    def make_job(job_id, part, family, cfg, ref_id, *, imag=0.0, nelm_hit=False, eig_val=0.2, hr_val=0.2):
        jdir = bundle / job_id
        (jdir / "fit_iter0").mkdir(parents=True)
        atoms.write(jdir / "POSCAR", format="vasp", direct=True)
        spec = {
            "mode": "nscf_icharg11" if part == "partA_nscf" else "scf_phonon_pair",
            "species_order": ["H"], "potcar_blocks": ["H"], "kgrid": [1, 1, 1],
            "num_wann": 1, "n_semicore_bands": 0, "nbands_vasp": 2,
        }
        if part == "partA_nscf":
            spec["chgcar_gz_source"] = "CHGCAR.gz"
        (jdir / "job_spec.json").write_text(json.dumps(spec), encoding="utf-8")
        outcar = "E-fermi : 0.0 eV\n"
        if nelm_hit:
            outcar = "   NELM   =     60;\n--- Iteration    1(  60) ---\n" + outcar
        (jdir / "OUTCAR").write_text(outcar, encoding="utf-8")
        (jdir / "wannier90.win").write_text("begin projections\nH: s\nend projections\nbegin kpoints\n0 0 0\nend kpoints\n")
        (jdir / "fit_iter0" / "wannier90.win").write_text(
            "num_bands = 2\nnum_wann = 1\nnum_iter = 0\ndis_num_iter = 0\n"
            "dis_win_min = -2.0\ndis_win_max = 3.0\ndis_froz_min = -2.0\ndis_froz_max = 1.5\n"
        )
        np.savetxt(jdir / "wannier90.eig", [[1, 1, eig_val], [2, 1, 4.0]])
        hr = np.array([[[complex(hr_val, imag)]]], dtype=np.complex128)
        write_wannier90_hr(jdir / "wannier90_hr.dat", [[0, 0, 0]], [1], hr)
        row = {
            "job_id": job_id, "job_dir": job_id, "part": part, "split": "train",
            "num_wann": 1, "n_semicore_bands": 0, "nelect_wannier": 1.0,
        }
        if part == "partB_phonon_scf":
            row.update(family=family, cfg=cfg, ref_id=ref_id)
        index_rows.append(row)

    # Clean group + 4 distinct poison failure modes
    make_job("clean_nscf", "partA_nscf", "clean_nscf", "ref", None, eig_val=0.2, hr_val=0.2)
    make_job("bad_imag", "partA_nscf", "bad_imag", "ref", None, imag=0.25)
    make_job("bad_bands", "partA_nscf", "bad_bands", "ref", None, eig_val=0.2, hr_val=0.45)  # 250 meV MAE
    make_job("nelm_ref", "partB_phonon_scf", "fam_nelm", "ref", None, nelm_hit=True)
    make_job("nelm_child", "partB_phonon_scf", "fam_nelm", "opt01_p", "nelm_ref")  # skipped since ref quarantined
    make_job("jump_ref", "partB_phonon_scf", "fam_jump", "ref", None, eig_val=0.2, hr_val=0.2)
    make_job("jump_child", "partB_phonon_scf", "fam_jump", "opt01_p", "jump_ref", eig_val=3.2, hr_val=3.2)  # 3.0 eV jump
    (bundle / "hpc_wannier_jobs_index.json").write_text(json.dumps(index_rows), encoding="utf-8")

    out_hr = tmp_path / "harvested_clean"
    exported = export.main(["--mode", "harvest", "--bundle-dir", str(bundle), "--out-dir", str(out_hr)])
    assert [r["id"] for r in exported] == ["clean_nscf", "jump_ref"]
    summary = json.loads((out_hr / "summary_wannier_hr.json").read_text(encoding="utf-8"))
    q_ids = {q["id"] for q in summary["quarantined_poison_jobs"]}
    assert q_ids == {"bad_imag", "bad_bands", "nelm_ref", "jump_child"}
    assert summary["incomplete_or_missing_ref"] == ["nelm_child"]

    # 3. Tier-2 unsorted VASP 4-decimal rounding inversion is sorted on load, and unharvested pair jump is blocked
    model = PxDEPCModel(PxDEPCConfig(flow_steps=0, cutoff=2.3), device="cpu")
    spec = WannierBasisSpec.unified_multidomain(symbols=["C", "H"])
    c_atoms = Atoms("C", positions=[[0.0, 0.0, 0.0]], cell=[3.5, 3.5, 3.5], pbc=True)
    unsorted_eigs = np.array([[-4.0, 0.102, 0.100, 1.5]])  # 2 meV band-order inversion at k=0
    b_row = write_band_spectrum_npz(tmp_path / "c_inv.npz", c_atoms, np.zeros((1, 3)), unsorted_eigs,
                                    fermi_eV=0.0, basis_spec=spec)
    b_row.update(id="mpband_C_inv", split="train", band_npz="c_inv.npz")
    b_manifest = tmp_path / "bands_inv.json"
    b_manifest.write_text(json.dumps([b_row]), encoding="utf-8")
    loaded, _, _ = script.load_and_cache_wannier_dataset(model, band_manifest=[b_manifest], align_fermi=True, tb_cutoff=2.2)
    np.testing.assert_allclose(loaded[0].dft_grid_eigs[0], [-4.0, 0.100, 0.102, 1.5])

    # Unharvested manifest_hr pair with >3.5 eV jump must raise ValueError at dataset load
    for tag, val, ref_id in [("p_ref", 0.1, ""), ("p_bad", 5.5, "p_ref")]:
        h_mat = np.diag([val, val + 0.2, val + 0.4, val + 0.6])
        np.savez(
            tmp_path / f"{tag}.npz",
            sample_id=tag, split="train", ref_id=ref_id,
            numbers=c_atoms.numbers, cell=c_atoms.cell.array, positions=c_atoms.positions, num_wann=4,
            projections=["C: s;p"], k_points=np.zeros((1, 3)),
            dft_eigs=np.linalg.eigvalsh(h_mat)[None], fermi_eV=0.0,
            r_vectors=np.zeros((1, 3), dtype=int), deg=np.ones(1), h_r=h_mat[None],
            nelect_wannier=4.0, n_semicore_bands=0, froz_window_eV=[-5.0, 3.0],
        )
    bad_hr_manifest = tmp_path / "bad_pair_hr.json"
    bad_hr_manifest.write_text(json.dumps([
        dict(id="p_ref", family="fam_p", split="train", cfg="ref", ref_id="", wannier_npz="p_ref.npz",
             num_wann=4, projections=["C: s;p"], valence_electrons={"C": 4.0}),
        dict(id="p_bad", family="fam_p", split="train", cfg="opt01_p", ref_id="p_ref", wannier_npz="p_bad.npz",
             num_wann=4, projections=["C: s;p"], valence_electrons={"C": 4.0}),
    ]), encoding="utf-8")
    with pytest.raises(ValueError, match="poisoned phonon-pair"):
        script.load_and_cache_wannier_dataset(model, hr_manifest=[bad_hr_manifest], align_fermi=True, tb_cutoff=2.2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
