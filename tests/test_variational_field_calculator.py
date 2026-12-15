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
