"""Finite-field ASE integration, including cache and reference-cell handling."""

import numpy as np
import pytest
import torch

from test_variational_scf_physics import (
    _graph,
    _model,
    _small_matrix_threads as _small_matrix_threads,
    make_compressed_h3s_hydride,
)
from pxd_world import PxDWorldCalculator


def test_ase_field_without_heads():
    model = _model(tol=1e-13)
    model.scf_layer.config.pcg_tol = 1e-13
    atoms = make_compressed_h3s_hydride()
    field = np.array([0.04, -0.025, 0.03])
    atoms.calc = calc = PxDWorldCalculator(model, external_field=field)
    field[:] = 0
    e = atoms.get_potential_energy()
    calc.set(external_field=field)
    assert atoms.get_potential_energy() != e
    with pytest.raises(ValueError, match="external_field"):
        calc.set(external_field=[0, np.inf, 0])
    with pytest.raises(ValueError, match="field_ref_pos"):
        calc.set(field_ref_pos=[0, 0, 0])
    with pytest.raises(ValueError, match="PxDSCFModel"):
        PxDWorldCalculator(model.base, external_field=field)


def test_ase_field_and_reference_follow_variable_cell():
    model = _model(tol=1e-13)
    model.scf_layer.config.pcg_tol = 1e-13
    model.enable_dielectric_heads()
    atoms = make_compressed_h3s_hydride()
    field = torch.tensor([0.04, -0.025, 0.03], dtype=torch.float64)
    ref = atoms.positions.copy()
    atoms.calc = calc = PxDWorldCalculator(
        model, external_field=field, field_ref_pos=atoms.positions, decompose_forces=True
    )
    atoms.positions[0] += [0.01, -0.02, 0.03]
    strain = np.array([[1.03, 0.01, 0], [0.01, 0.97, 0], [0, 0, 1]])
    for transform in (np.eye(3), strain):
        atoms.set_cell(atoms.cell.array @ transform, scale_atoms=True)
        out = model.forward_graph(
            _graph(atoms), compute_stress=True, external_field=field,
            field_ref_pos=torch.from_numpy(ref @ transform),
        )
        assert atoms.get_potential_energy() == pytest.approx(out["energy"].item(), abs=1e-13)
        assert calc.results["electric_enthalpy"] == calc.results["energy"]
        for key in ("internal_energy", "legendre_energy"):
            assert calc.results[key] == pytest.approx(out[key].item(), abs=1e-13)
        atoms.get_stress()
        for key in ("forces", "stress", "macroscopic_dipole", "macroscopic_polarization"):
            np.testing.assert_allclose(calc.results[key], out[key].detach().numpy(), rtol=0, atol=1e-13)

    calc.set(external_field=None)
    assert not calc.results
    zero = model.forward_graph(_graph(atoms), compute_forces=False)
    assert atoms.get_potential_energy() == pytest.approx(zero["energy"].item(), abs=1e-13)
    assert "macroscopic_dipole" not in calc.results
    # Toggling E must preserve the original reference cell across ASE resets.
    calc.set(external_field=field.tolist())
    assert atoms.get_potential_energy() == pytest.approx(out["energy"].item(), abs=1e-13)
    calc.set(field_ref_pos=None)
    with pytest.raises(ValueError, match="field_ref_pos"):
        atoms.get_potential_energy()


def test_audit_fixes_pre_strain_ref_cell_optimizer_create_graph_and_density():
    from pxd_epc.trainer import AsymmetricEPCTrainer, EPCTrainConfig, HydrideSample

    model = _model(tol=1e-13)
    model.scf_layer.config.pcg_tol = 1e-13
    model.enable_dielectric_heads()
    atoms = make_compressed_h3s_hydride()
    field = torch.tensor([0.04, -0.025, 0.03], dtype=torch.float64)
    ref0 = atoms.positions.copy()

    # 1. Pre-strain cell deformation BEFORE first calculate() snapshots reference cell on attach
    strained = atoms.copy()
    strained.calc = calc = PxDWorldCalculator(
        model, external_field=field, field_ref_pos=ref0
    )
    strain = np.array([[1.04, 0.015, 0.0], [0.015, 0.96, 0.0], [0.0, 0.0, 1.02]])
    strained.positions[0] += [0.01, -0.02, 0.015]
    strained.set_cell(strained.cell.array @ strain, scale_atoms=True)
    expected = model.forward_graph(
        _graph(strained),
        compute_forces=False,
        external_field=field,
        field_ref_pos=torch.from_numpy(ref0 @ strain),
    )["energy"].item()
    assert strained.get_potential_energy() == pytest.approx(expected, abs=1e-13)

    # 2. predict_grid_density directly supports external_field & field_ref_pos
    rho_field = model.predict_grid_density(
        strained, (6, 6, 6), external_field=field, field_ref_pos=torch.from_numpy(ref0 @ strain)
    )
    rho_calc = calc.get_deformation_density((6, 6, 6))
    rho_zero = model.predict_grid_density(strained, (6, 6, 6))
    np.testing.assert_allclose(rho_field, rho_calc, rtol=0, atol=1e-13)
    assert np.abs(rho_field - rho_zero).max() > 1e-5

    # 3. create_graph=False overrides model.train()
    model.train()
    resp_no_graph = model.linear_dielectric_response(_graph(atoms), create_graph=False)
    assert not resp_no_graph["eps_inf"].requires_grad
    assert not resp_no_graph["born"].requires_grad
    model.eval()

    # 4. AsymmetricEPCTrainer includes born_head and eps_bg_head in optimizer
    sample = HydrideSample("s0", atoms, energy=0.0, forces=np.zeros((len(atoms), 3), dtype=np.float64))
    trainer = AsymmetricEPCTrainer(model, [sample], EPCTrainConfig(epochs=1), dtype=torch.float64)
    opt_ids = {id(p) for grp in trainer.optimizer.param_groups for p in grp["params"]}
    assert all(id(p) in opt_ids for p in model.born_head.parameters())
    assert all(id(p) in opt_ids for p in model.eps_bg_head.parameters())
