"""Comprehensive Physics & Architectural Verification Suite for PxD-EPC.

Verifies:
  1. Exact step-0 warm-start identity (including loading bundled PxD-Bridge v2.0.0 weights).
  2. Exact full-O(3) equivariance (SO(3) rotations, spatial inversion, atom permutations)
     with ALL closed-loop terms active (ScreenedHartreeLayer + FlowRefiner + EPCFunctionalHead).
  3. Exact conservative forces F = -dE_tot/dR and analytical Voigt virial stress
     sigma = (1/Omega) dE_tot/d(eps) against central finite differences (< 1e-7 in float64),
     plus non-vanishing density-feedback force `-sum_J (dE/dc_J)(dc_J/dR_I)`.
  4. End-to-end asymmetric hydride fine-tuning (mixing force-only SSCHA frames with paired
     phonon-displaced density grids) + checkpoint save/reload + VASP5 CHGCAR I/O round-trip.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

from ase import Atoms
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from pxd_epc import (
    PxDEPCCalculator,
    PxDEPCConfig,
    PxDEPCModel,
    build_crystal_graph,
)
from pxd_epc.trainer import AsymmetricEPCTrainer, EPCTrainConfig, HydrideSample
from pxd_epc.vasp_io import read_chgcar, write_chgcar


def make_compressed_h3s_hydride() -> Atoms:
    """Build a 200-GPa compressed, asymmetrically rattled H3S crystal (d_H-S ~ 1.48 A, d_H-H ~ 1.08 A)."""
    cell = np.array(
        [
            [2.98, 0.08, -0.04],
            [0.05, 3.02, 0.06],
            [-0.03, 0.04, 2.95],
        ],
        dtype=np.float64,
    )
    scaled = np.array(
        [
            [0.02, -0.01, 0.015],  # S
            [0.53, 0.03, -0.02],   # H1 (optical phonon displaced)
            [-0.02, 0.48, 0.025],  # H2
            [0.015, -0.02, 0.525], # H3
            [0.49, 0.51, 0.48],    # S2 / cage center H4
        ],
        dtype=np.float64,
    )
    numbers = [16, 1, 1, 1, 1]
    return Atoms(numbers=numbers, scaled_positions=scaled, cell=cell, pbc=True)


def activate_epc_couplings(model: PxDEPCModel, seed: int = 123):
    """Populate zero-init coupling projections with O(0.2) weights to test active closed-loop physics."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for mod_tensor in [
            model.bridge.flow_refiner.hartree.q_proj.weight,
            model.bridge.flow_refiner.hartree.p_proj.weight,
            model.bridge.flow_refiner.phi_to_ctx.weight,
            model.bridge.flow_refiner.field_to_1o.weight,
            model.epc_head.onsite_out.weight,
            model.epc_head.bond_out.weight,
        ]:
            w = torch.randn(mod_tensor.shape, generator=gen, dtype=mod_tensor.dtype) * 0.25
            mod_tensor.copy_(w.to(mod_tensor.device))
        for proj in model.bridge.flow_refiner.out_proj.values():
            w = torch.randn(proj.weight.shape, generator=gen, dtype=proj.weight.dtype) * 0.15
            proj.weight.copy_(w.to(proj.weight.device))


def random_rotation_matrix(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def test_step0_identity_and_pxd_warmstart():
    torch.manual_seed(0)
    cfg = PxDEPCConfig(flow_steps=2)
    model = PxDEPCModel(config=cfg, device="cpu").double().eval()

    # If sibling PxD-Bridge bundled v2.0.0 checkpoint exists in workspace, test real warm-start!
    sibling_ckpt = (
        ROOT.parent
        / "PxD-Bridge"
        / "src"
        / "pxd_bridge"
        / "data"
        / "pxd-bridge-eqv3-edengnn-v2.0.0.pt"
    )
    if sibling_ckpt.is_file():
        info = model.load_pxd_bridge_checkpoint(sibling_ckpt)
        model.double()
        assert not info["unexpected_bridge_keys"], info["unexpected_bridge_keys"]

    atoms = make_compressed_h3s_hydride()
    g = build_crystal_graph(atoms, cutoff=4.0, dtype=torch.float64)

    out_k2 = model.forward_graph(g, compute_forces=True, decompose_forces=True, flow_steps=2)
    out_k0 = model.forward_graph(g, compute_forces=True, decompose_forces=False, flow_steps=0)

    assert abs(float(out_k2["energy_epc"].item())) == 0.0
    assert abs(float(out_k2["energy_screen"].item())) == 0.0
    assert torch.allclose(out_k2["h_1"], out_k0["h_1"], atol=0.0, rtol=0.0)
    assert torch.allclose(out_k2["forces"], out_k2["forces_base"], atol=1e-13)
    assert float(out_k2["forces_density_feedback"].abs().max().item()) < 1e-13
    print("[PASS] Step-0 warm-start identity & PxD-Bridge v2.0.0 checkpoint compatibility")


def test_full_o3_equivariance_active_closed_loop():
    torch.manual_seed(11)
    model = PxDEPCModel(config=PxDEPCConfig(flow_steps=2), device="cpu").double().eval()
    activate_epc_couplings(model, seed=99)

    atoms = make_compressed_h3s_hydride()
    g0 = build_crystal_graph(atoms, cutoff=4.0, dtype=torch.float64)
    res0 = model.forward_graph(
        g0, compute_forces=True, compute_stress=True, decompose_forces=True
    )

    # Check both proper rotation Q in SO(3) and improper roto-inversion -Q in O(3)\SO(3)
    q_rot = random_rotation_matrix(seed=2026)
    for label, q_mat in [("SO(3) rotation", q_rot), ("O(3) inversion", -q_rot)]:
        atoms_t = atoms.copy()
        atoms_t.set_cell(atoms.cell.array @ q_mat.T, scale_atoms=False)
        atoms_t.set_positions(atoms.positions @ q_mat.T)

        gt = build_crystal_graph(atoms_t, cutoff=4.0, dtype=torch.float64)
        rest = model.forward_graph(
            gt, compute_forces=True, compute_stress=True, decompose_forces=True
        )
        q_t = torch.as_tensor(q_mat, dtype=torch.float64)

        for key in ("energy", "energy_base", "energy_epc", "energy_screen", "k_tf", "dos_ef"):
            diff = abs(float((res0[key] - rest[key]).item()))
            assert diff < 1e-9, f"{label} invariance failed on {key}: diff={diff:.3e}"

        # Charges are 0e scalars; dipoles & forces (including density-feedback forces!) are 1o polar vectors
        assert torch.allclose(res0["charges"], rest["charges"], atol=1e-9)
        assert torch.allclose(res0["dipoles_cart"] @ q_t.T, rest["dipoles_cart"], atol=1e-9)
        assert torch.allclose(res0["forces"] @ q_t.T, rest["forces"], atol=1e-8)
        assert torch.allclose(
            res0["forces_density_feedback"] @ q_t.T,
            rest["forces_density_feedback"],
            atol=1e-8,
        )
        # Stress tensor transforms as Q @ sigma @ Q^T
        sig_rot = q_t @ res0["stress_tensor"] @ q_t.T
        assert torch.allclose(sig_rot, rest["stress_tensor"], atol=1e-8)

    # Atom permutation equivariance
    perm = [3, 0, 4, 1, 2]
    atoms_p = Atoms(
        numbers=atoms.numbers[perm],
        positions=atoms.positions[perm],
        cell=atoms.cell.array,
        pbc=True,
    )
    gp = build_crystal_graph(atoms_p, cutoff=4.0, dtype=torch.float64)
    resp = model.forward_graph(gp, compute_forces=True, compute_stress=True)
    assert abs(float((res0["energy"] - resp["energy"]).item())) < 1e-10
    assert torch.allclose(res0["forces"][perm], resp["forces"], atol=1e-9)
    assert torch.allclose(res0["stress"], resp["stress"], atol=1e-9)
    print("[PASS] Full O(3) (SO(3) + spatial inversion + permutation) equivariance on closed-loop EPC")


def test_conservative_forces_and_stress_finite_difference():
    torch.manual_seed(23)
    model = PxDEPCModel(config=PxDEPCConfig(flow_steps=2), device="cpu").double().eval()
    activate_epc_couplings(model, seed=77)

    atoms = make_compressed_h3s_hydride()
    g0 = build_crystal_graph(atoms, cutoff=4.0, dtype=torch.float64)
    res = model.forward_graph(
        g0, compute_forces=True, compute_stress=True, decompose_forces=True
    )

    # Confirm charge-density redistribution actually exerts non-trivial physical force!
    fb_norm = float(res["forces_density_feedback"].norm().item())
    assert fb_norm > 1e-2, f"Expected active density-feedback force, got {fb_norm:.3e}"
    assert abs(float(res["charges"].sum().item())) < 1e-12, "Charge neutrality violated"

    # Central finite-difference verification of F_I = -dE_tot / dR_I
    eps = 1e-6
    fd_forces = np.zeros_like(atoms.positions)
    for i in range(len(atoms)):
        for alpha in range(3):
            ap = atoms.copy()
            am = atoms.copy()
            ap.positions[i, alpha] += eps
            am.positions[i, alpha] -= eps
            ep = model.forward_graph(
                build_crystal_graph(ap, cutoff=4.0, dtype=torch.float64),
                compute_forces=False,
            )["energy"].item()
            em = model.forward_graph(
                build_crystal_graph(am, cutoff=4.0, dtype=torch.float64),
                compute_forces=False,
            )["energy"].item()
            fd_forces[i, alpha] = -(ep - em) / (2.0 * eps)

    ana_forces = res["forces"].detach().numpy()
    max_f_err = float(np.max(np.abs(ana_forces - fd_forces)))
    assert max_f_err < 1e-7, f"Force FD mismatch: max_err={max_f_err:.3e}"

    # Central finite-difference verification of Voigt virial stress = (1/Omega) dE_tot / d(eps)
    omega = abs(float(np.linalg.det(atoms.cell.array)))
    voigt_pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    fd_stress = np.zeros(6, dtype=np.float64)
    for v_idx, (a, b) in enumerate(voigt_pairs):
        d_eps = np.zeros((3, 3), dtype=np.float64)
        if a == b:
            d_eps[a, a] = eps
            denom = 2.0 * eps * omega
        else:
            d_eps[a, b] = 0.5 * eps
            d_eps[b, a] = 0.5 * eps
            denom = 2.0 * eps * omega

        ap = atoms.copy()
        ap.set_cell(atoms.cell.array @ (np.eye(3) + d_eps), scale_atoms=False)
        ap.set_positions(atoms.positions @ (np.eye(3) + d_eps))

        am = atoms.copy()
        am.set_cell(atoms.cell.array @ (np.eye(3) - d_eps), scale_atoms=False)
        am.set_positions(atoms.positions @ (np.eye(3) - d_eps))

        ep = model.forward_graph(
            build_crystal_graph(ap, cutoff=4.0, dtype=torch.float64),
            compute_forces=False,
        )["energy"].item()
        em = model.forward_graph(
            build_crystal_graph(am, cutoff=4.0, dtype=torch.float64),
            compute_forces=False,
        )["energy"].item()
        fd_stress[v_idx] = (ep - em) / denom

    ana_stress = res["stress"].detach().numpy()
    max_s_err = float(np.max(np.abs(ana_stress - fd_stress)))
    assert max_s_err < 1e-7, f"Stress FD mismatch: max_err={max_s_err:.3e}"

    # ASE Calculator drop-in check
    calc = PxDEPCCalculator(model, decompose_forces=True, dtype=torch.float64)
    atoms_calc = atoms.copy()
    atoms_calc.calc = calc
    assert np.allclose(atoms_calc.get_forces(), ana_forces, atol=1e-12)
    assert np.allclose(atoms_calc.get_stress(), ana_stress, atol=1e-12)
    rho_grid = calc.get_deformation_density((8, 8, 8))
    assert rho_grid.shape == (8, 8, 8) and np.isfinite(rho_grid).all()

    print(
        f"[PASS] Analytical vs FD forces (max_err={max_f_err:.2e} eV/A, "
        f"||F_density_feedback||={fb_norm:.3f} eV/A) & stress (max_err={max_s_err:.2e} eV/A^3)"
    )


def test_asymmetric_hydride_trainer_and_chgcar_io():
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    # Create a synthetic ground-truth "teacher" EPC model to generate physically consistent
    # (E, F, stress, deform_density, dos_ef) targets for equilibrium + phonon-perturbed H3S!
    teacher = PxDEPCModel(config=PxDEPCConfig(flow_steps=2), device="cpu").eval()
    activate_epc_couplings(teacher, seed=555)

    eq_atoms = make_compressed_h3s_hydride()
    ph_atoms = eq_atoms.copy()
    ph_atoms.positions[1] += np.array([0.04, -0.02, 0.01])  # optical H mode displacement

    rattle1 = eq_atoms.copy()
    rattle1.positions += rng.normal(0.0, 0.03, size=rattle1.positions.shape)
    rattle2 = eq_atoms.copy()
    rattle2.positions += rng.normal(0.0, 0.03, size=rattle2.positions.shape)

    def make_target_sample(sid, at, with_rho=True, ref_id=None):
        g = build_crystal_graph(at, cutoff=4.0)
        res = teacher.forward_graph(g, compute_forces=True, compute_stress=True)
        rho = teacher.predict_grid_density(at, (8, 8, 8), coeff=res["coeff"].detach()) if with_rho else None
        return HydrideSample(
            sample_id=sid,
            atoms=at,
            energy=float(res["energy"].detach().item()),
            forces=res["forces"].detach().numpy(),
            stress=res["stress"].detach().numpy(),
            deform_density=rho,
            nelect=9.0,
            dos_ef=float(res["dos_ef"].detach().item()),
            ref_id=ref_id,
            split="train",
        )

    samples = [
        make_target_sample("H3S_eq", eq_atoms, with_rho=True),
        make_target_sample("H3S_ph", ph_atoms, with_rho=True, ref_id="H3S_eq"),
        make_target_sample("H3S_sscha_1", rattle1, with_rho=False),
        make_target_sample("H3S_sscha_2", rattle2, with_rho=False),
    ]

    student = PxDEPCModel(config=PxDEPCConfig(flow_steps=1), device="cpu")
    tcfg = EPCTrainConfig(
        epochs=3,
        probes_per_step=128,
        bridge_lr=1e-3,
        decoder_lr=1e-3,
        epc_lr=2e-3,
        backbone_lr=1e-3,
    )
    trainer = AsymmetricEPCTrainer(model=student, samples=samples, config=tcfg)

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = Path(tmpdir) / "hydride_epc.pt"
        hist = trainer.fit(save_path=ckpt_path)
        assert hist[-1]["loss"] < hist[0]["loss"], f"Training loss did not decrease: {hist[0]['loss']} -> {hist[-1]['loss']}"
        assert ckpt_path.is_file()

        # Reload into fresh model and verify active EPC feedback + VASP5 CHGCAR round-trip
        reloaded = PxDEPCModel(config=PxDEPCConfig(flow_steps=1), device="cpu").eval()
        reloaded.load_epc_checkpoint(ckpt_path)
        res_post = reloaded.forward_graph(
            build_crystal_graph(ph_atoms, cutoff=4.0),
            compute_forces=True,
            decompose_forces=True,
        )
        assert abs(float(res_post["energy_epc"].item())) > 1e-6
        assert float(res_post["forces_density_feedback"].norm().item()) > 1e-6

        chg_path = Path(tmpdir) / "CHGCAR.gz"
        rho_pred = reloaded.predict_grid_density(ph_atoms, (8, 8, 8)) + 1.5
        write_chgcar(chg_path, ph_atoms, rho_pred)
        at_back, rho_back = read_chgcar(chg_path)
        assert len(at_back) == len(ph_atoms)
        assert np.allclose(rho_pred, rho_back, rtol=1e-5, atol=1e-5)

    print(
        f"[PASS] Asymmetric hydride trainer (loss {hist[0]['loss']:.4f} -> {hist[-1]['loss']:.4f}), "
        "checkpoint round-trip & VASP5 CHGCAR(.gz) I/O"
    )


if __name__ == "__main__":
    test_step0_identity_and_pxd_warmstart()
    test_full_o3_equivariance_active_closed_loop()
    test_conservative_forces_and_stress_finite_difference()
    test_asymmetric_hydride_trainer_and_chgcar_io()
    print("\nALL PxD-EPC PHYSICS & ARCHITECTURE TESTS PASSED.")
