"""Analytic s and p projectors, without redistribution of PAW data."""
from types import SimpleNamespace

from ase import Atoms
import numpy as np
import pytest

from pxd_epc.realspace_projectors import _channels, _harmonics, projectors


def _dataset():
    grid = np.arange(100, dtype=float)
    lines = ["PAW_PBE H", "VRHFIN =H: s1", "100.0 T"]
    for ell, tables in [(0, [2 + grid**2]), (1, [grid, grid**3])]:
        lines.extend(["Non local Part", f"{ell} {len(tables)} 1"])
        for tab in tables:
            lines.extend(["Reciprocal Space Part", " ".join(map(str, tab)), "Real Space Part"])
    return lines + ["augmentation charges (non sperical)", "1 2 3 2 4 5 3 5 6",
                    "uccopancies in atom", "End of Dataset"]


def test_angular_projection_and_channel_parity(tmp_path):
    path = tmp_path / "POTCAR"
    path.write_text("\n".join(_dataset()))
    atoms = Atoms("H", cell=np.eye(3) * (2 * np.pi), pbc=True)
    wave = SimpleNamespace(cell=atoms.cell.array, kpoints=np.array([[0.25, 0., 0.]]),
                           gvectors=[np.array([[0, 0, 0], [-2, 0, 0]])])
    [(p, q)] = projectors(wave, 0, atoms, path)
    assert np.allclose(q[1:, 1:], np.kron([[4, 5], [5, 6]], np.eye(3)))
    assert np.array_equal(q[0], [1, 0, 0, 0, 0, 0, 0])
    x = np.array([0.25, -1.75])
    f = np.sqrt(1 / (4 * np.pi * atoms.get_volume()))
    assert np.allclose(p[:, 0], f * (2 + x**2))
    assert np.allclose(p[:, 3], -1j * np.sqrt(3) * f * x)
    assert np.allclose(p[:, 6], -1j * np.sqrt(3) * f * x**3)
    atoms.positions[0, 0] = 0.4
    [(shifted, _)] = projectors(wave, 0, atoms, path)
    assert np.allclose(shifted, p * np.exp(-0.4j * x)[:, None])


def test_addition_theorem_and_reject_bad_overlap():
    directions = np.random.default_rng(13).standard_normal((40, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    for ell, y in enumerate(_harmonics(directions)):
        assert np.allclose(np.sum(y**2, axis=1), (2 * ell + 1) / (4 * np.pi))
    lines = _dataset()
    lines[-3] = "1 2 3 0 4 5 3 5 6"
    with pytest.raises(ValueError, match="symmetric"):
        _channels(lines)
