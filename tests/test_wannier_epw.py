"""Rigorous physics & O(3)-equivariance unit tests for `pxd_epc.wannier_epw`."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

from ase import Atoms
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pxd_epc import (
    EquivariantWannierHead,
    PxDEPCConfig,
    PxDEPCModel,
    WannierBasisSpec,
    allen_dynes_tc,
    bloch_bands_and_velocities,
    build_crystal_graph,
    compute_epw_tc_and_conductivity,
    enumerate_lattice_r_vectors,
    read_wannier90_hr,
    write_wannier90_hr,
)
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


def test_o3_equivariance_and_hermiticity():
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

    k_test = np.array(
        [
            [0.13, -0.27, 0.31],
            [-0.41, 0.19, 0.23],
            [0.07, 0.33, -0.17],
        ],
        dtype=np.float64,
    )
    eigs_0, _, vels_0 = bloch_bands_and_velocities(h_r, r_vecs, deg, k_test, atoms.cell.array)

    # 2. Proper SO(3) rotation AND improper O(3) roto-inversion!
    rng = np.random.default_rng(99)
    q_rot, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(q_rot) < 0:
        q_rot[:, 0] *= -1.0
    q_rotoinv = -q_rot  # det = -1 (spatial inversion * rotation)

    for label, q_mat in (("SO(3) rotation", q_rot), ("O(3) roto-inversion", q_rotoinv)):
        atoms_q = atoms.copy()
        atoms_q.set_cell(atoms.cell.array @ q_mat.T, scale_atoms=False)
        atoms_q.set_positions(atoms.positions @ q_mat.T)
        _, _, h_r_q = model.predict_wannier_hr(atoms_q, r_vectors=r_vecs, dtype=torch.float64)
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
    print("[PASS] O(3) rotation + spatial inversion equivariance & Hermiticity (up to f-shell!)")


def test_analytical_bloch_velocity_and_hr_io():
    atoms = _make_distorted_hydride()
    r_vecs, deg = enumerate_lattice_r_vectors(atoms.cell.array, cutoff=4.2)
    rng = np.random.default_rng(42)
    nw = 8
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

    h_t = torch.as_tensor(h_sym, dtype=torch.float64)
    k0 = np.array([[0.17, -0.23, 0.31]], dtype=np.float64)
    e0, _, v_ana = bloch_bands_and_velocities(h_t, r_vecs, deg, k0, atoms.cell.array)

    # Central finite difference in Cartesian wavevector k_cart:
    # k_cart = 2*pi * k_frac @ inv(cell)^T  =>  dk_frac = (dk_cart / (2*pi)) @ cell^T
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
    print(f"[PASS] Analytical Bloch velocity vs FD rel_err = {rel_err:.3e} & HR I/O round-trip")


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
    e_sample, _, _ = bloch_bands_and_velocities(hr_init, r_v, d_v, np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]), cell)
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
        m2 = PxDEPCModel(config=cfg, device="cpu")
        m2.load_epc_checkpoint(ckpt)
        assert m2.wannier_head is not None
        _, _, hr_reload = m2.predict_wannier_hr(atoms, r_vectors=r_v)
        assert float((hr_reload - hr_init).abs().max().item()) < 1e-7
    print("[PASS] End-to-end PxD-EPW Tc + EPC conductivity sigma(T) + unified checkpoint round-trip")


if __name__ == "__main__":
    test_o3_equivariance_and_hermiticity()
    test_analytical_bloch_velocity_and_hr_io()
    test_epw_tc_conductivity_and_checkpoint_roundtrip()
    print("\nALL WANNIER-EPW TESTS PASSED!")
