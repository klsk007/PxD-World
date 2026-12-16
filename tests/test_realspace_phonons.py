"""Real-space cell phase, harmonic force signs and variational relaxation."""
from dataclasses import replace
import json
from pathlib import Path
import sys

from ase import Atoms
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pxd_epc.realspace_phonons import (
    MEV_PER_SQRT_EV_AMU_A2, commensurate_modes, finite_displacement_phonons,
    scf_relaxation_form, softening_correlation,
)


def test_phase_and_unit_convention():
    # Diatomic chain with inequivalent intra- and inter-cell springs.
    phi = np.zeros((6, 6))
    for i in range(6):
        d = np.eye(6)[i] - np.eye(6)[(i + 1) % 6]
        phi += (1 + i % 2) * np.outer(d, d)
    modes = commensurate_modes(
        np.kron(phi, np.eye(3)), [1, 2], [0, 1] * 3,
        np.repeat([[0, 0, 0], [1, 0, 0], [2, 0, 0]], 2, axis=0), [3, 1, 1],
    )
    q = 2 * np.pi / 3
    coupling = -(1 + 2 * np.exp(-1j * q)) / np.sqrt(2)
    matrix = np.kron([[3, coupling], [coupling.conjugate(), 1.5]], np.eye(3))
    vecs = modes["eigenvectors"][1].reshape(6, 6).T
    w2 = (modes["energies_meV"][1] / MEV_PER_SQRT_EV_AMU_A2)**2
    np.testing.assert_allclose(matrix @ vecs, vecs * w2, atol=1e-13)
    np.testing.assert_allclose(modes["energies_meV"][2], modes["energies_meV"][1])
    np.testing.assert_allclose(modes["energies_meV"][0, :3], 0.)


def test_cubic_spring_force_constants():
    pytest.importorskip("phonopy")
    cell = Atoms("Si", cell=np.eye(3) * 3, pbc=True, masses=[2.])

    def force(atoms):
        u = atoms.positions - 3 * np.rint(atoms.positions / 3)
        delta = atoms.positions[:, None] - atoms.positions[None, :]
        delta -= np.rint(delta / 6) * 6
        adjacent = np.linalg.norm(delta, axis=2) < 3.5
        return 2 * (adjacent @ u - adjacent.sum(1, keepdims=True) * u)

    modes = finite_displacement_phonons(cell, force)
    assert len(modes["forces"]) == 2
    w2 = np.sum(modes["qpoints"] * 4, axis=1)
    expected = np.sqrt(w2) * MEV_PER_SQRT_EV_AMU_A2
    np.testing.assert_allclose(modes["energies_meV"], np.tile(expected[:, None], (1, 3)),
                               atol=1e-9)


def test_analytical_relaxation_matches_difference_of_clamped_and_relaxed_curvatures():
    from test_world_v21_scf import _model, _graph, make_compressed_h3s_hydride

    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        model = _model().requires_grad_(False)
        graph = _graph(make_compressed_h3s_hydride())
        form, stats = scf_relaxation_form(model, graph)
        direction = torch.randn_like(graph.pos)
        direction /= direction.norm()
        curvature = form(direction)
        assert curvature > 0 and stats["max_adjoint_abs_error"] < 1e-11
        x0 = model.forward_graph(graph, compute_forces=False)["delta_coeff_scf"]
        step = 1e-4
        delta = 0.
        for sign in (-1, 1):
            moved = replace(graph, pos=graph.pos + sign * step * direction)
            out = model.forward_graph(moved, compute_forces=False, return_functional=True)
            f = out["scf_functional"]
            delta += float(f.energy(x0) - f.energy(out["delta_coeff_scf"]))
        assert delta / step**2 == pytest.approx(curvature, rel=2e-5)
    finally:
        torch.set_num_threads(previous)


def test_softening_correlation_uses_degenerate_means_and_omits_split_cutoffs():
    freq = np.array([[0, 0, 0, 10, 10.00001, 15, 16, 16, 16],
                     [1, 2, 4, 4, 5, 6, 7, 8, 9]])
    ratio = np.array([[np.nan] * 3 + [1, 3, 3, 4, 5, 6],
                      [0, 0, 0, 0, 1, 2, 4, 7, 9]])
    coupling = ratio * 2
    coupling[0, [3, 4]] = [7, 1]
    result = softening_correlation(freq, ratio, coupling)
    json.dumps(result, allow_nan=False)
    assert result["gamma"]["n_multiplets"] == 3
    assert result["optical"]["n_multiplets"] == 8
    assert result["gamma"]["pearson"] == pytest.approx(1.)
    assert result["optical"]["spearman"] == pytest.approx(1.)
    assert result["excluded"] == [dict(iq=1, ranks_1based=[3, 4], reason="crosses rank cutoff")]
    zero = softening_correlation(freq, ratio, np.zeros_like(freq))
    assert zero["gamma"]["pearson"] is None and zero["optical"]["spearman"] is None
