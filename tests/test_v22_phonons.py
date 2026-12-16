"""Validate the archived v2.2 phonon arms and QE reference without GPU or QE."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.constants import Boltzmann, electron_volt, hbar, atomic_mass

DATA = Path(__file__).resolve().parents[1] / "benchmarks/pxd_world_v22_supercond/phonons"


def _dynamical(mode):
    w = mode["energies_meV"]
    u = mode["eigenvectors"].reshape(*w.shape, w.shape[1])
    np.testing.assert_allclose(u @ u.conj().transpose(0, 2, 1),
                               np.broadcast_to(np.eye(w.shape[1]), u.shape), atol=2e-12)
    return u.transpose(0, 2, 1) @ ((w * abs(w))[:, :, None] * u.conj())


@pytest.mark.parametrize("tag,mesh", [("mgb2", (6, 6, 4)), ("h3s", (6, 6, 6))])
def test_phonon_mesh_phase_and_reference(tag, mesh):
    iq = np.array(list(np.ndindex(*mesh)))
    opposite = np.ravel_multi_index((-iq % mesh).T, mesh)
    q = iq / mesh
    with np.load(DATA / f"{tag}_ml.npz") as ml, np.load(DATA / f"{tag}_dfpt.npz") as dfpt:
        for key in ("cell", "positions", "masses"):
            np.testing.assert_allclose(ml[key], dfpt[key])
        for mode in (ml, dfpt):
            np.testing.assert_allclose(mode["qpoints"], q)
            assert np.min(mode["energies_meV"].ravel()[3:]) > 0
            dyn = _dynamical(mode)
            np.testing.assert_allclose(dyn[opposite], dyn.conj(), atol=1e-6)
            # In a basis with e^(iq.tau) stripped from u, inversion swaps the
            # B sites, and fixes each H and S. Conjugating the wrong Bloch
            # gauge breaks this test even if q/-q reciprocity still holds.
            tau = mode["positions"] @ np.linalg.inv(mode["cell"])
            z = np.exp(2j * np.pi * q @ tau.T).repeat(3, axis=1)
            atomic = z[:, :, None].conj() * dyn * z[:, None, :]
            p = [0, 2, 1] if tag == "mgb2" else [0, 1, 2, 3]
            ind = np.arange(3 * len(p)).reshape(-1, 3)[p].ravel()
            np.testing.assert_allclose(atomic[:, ind][:, :, ind], atomic.conj(),
                                       atol=np.max(abs(dyn)) * 1e-5)
        with np.load(DATA / f"{tag}_reference.npz") as reference:
            np.testing.assert_allclose(reference["qpoints"], q)
            j = np.flatnonzero(reference["sigma_Ry"] == 0.02).item()
            weights = reference["lambda_qnu"][j].ravel()[3:] / len(q)
            kelvin = dfpt["energies_meV"].ravel()[3:] * electron_volt / (1000 * Boltzmann)
            audit = json.loads((DATA / f"{tag}.json").read_text())["reference"]
            assert weights.sum() == pytest.approx(audit["lambda"], abs=1e-10)
            assert np.exp(np.average(np.log(kelvin), weights=weights)) == pytest.approx(
                audit["omega_log_K"], abs=1e-6)


@pytest.mark.parametrize("tag", ["mgb2", "h3s"])
def test_ml_supercell_ifc_reconstructs_every_q(tag):
    with np.load(DATA / f"{tag}_ml.npz") as ml:
        mass = ml["masses"]
        q = ml["qpoints"]
        d = len(mass) * 3
        phi = ml["phi_origins"]
        phase = np.exp(2j * np.pi * q @ ml["images"].T)
        mapping = np.eye(len(mass))[ml["site"]]
        force = np.einsum("qr,rb,airj->qaibj", phase, mapping, phi, optimize=True)
        weights = np.sqrt(mass.repeat(3))
        dyn = force.reshape(len(q), d, d) / np.outer(weights, weights)
        dyn = (dyn + dyn.conj().transpose(0, 2, 1)) / 2
        rigid = np.kron(np.sqrt(mass[:, None] / mass.sum()), np.eye(3))
        project = np.eye(d) - rigid @ rigid.T
        dyn[0] = project @ dyn[0] @ project
        conversion_squared = 1e20 * 1e6  # (eV / Å² / amu) to squared meV after hbar factors
        conversion_squared *= hbar**2 / (atomic_mass * electron_volt)
        np.testing.assert_allclose(dyn * conversion_squared, _dynamical(ml), atol=1e-4)


@pytest.mark.parametrize("tag", ["mgb2", "h3s"])
def test_cartesian_projection_matches_direct_transition_sum(tag, monkeypatch):
    """Check complex conjugation and units without feeding QE λ into the vertex."""
    monkeypatch.syspath_prepend(str(DATA.parents[2] / "scripts"))
    monkeypatch.syspath_prepend(str(DATA.parents[2] / "src"))
    from v22_dense import project

    rng = np.random.default_rng(2026)
    for arm in ("ml", "dfpt"):
        with np.load(DATA / f"{tag}_{arm}.npz") as modes:
            w = modes["energies_meV"]
            nq, nm = w.shape
            shape = (nq, 2, nm)
            transitions = rng.normal(size=shape) + 1j * rng.normal(size=shape)
            weights = rng.uniform(size=(nq, 2))
            gram = transitions.conj().transpose(0, 2, 1) @ (weights[:, :, None] * transitions)
            result = project(gram[None], weights.sum(axis=1)[None], modes,
                             dos=[1.3], widths=[0.2])["results"][0]
            direct = np.einsum("qmai,qtai,a->qmt", modes["eigenvectors"],
                               transitions.reshape(nq, 2, -1, 3), 1 / np.sqrt(modes["masses"]))
            expected = np.einsum("qmt,qt->qm", abs(direct)**2, weights, order="C")
            expected *= hbar**2 * 1e26 / (atomic_mass * electron_volt * 1.3)
            expected.ravel()[:3] = 0
            expected.ravel()[3:] /= w.ravel()[3:]**2
            np.testing.assert_allclose(result["lambda_qnu"], expected, atol=1e-12)
