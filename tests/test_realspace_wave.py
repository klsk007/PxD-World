"""Small directly written VASP records exercise k wrapping, G order and EPC units."""

import numpy as np
import pytest
from scipy.constants import atomic_mass, electron_volt, hbar

from pxd_epc.realspace_wave import (
    THZ_MEV,
    Wavecar,
    allen_dynes,
    fold_supercell,
    integrate_epc,
)


def _wavecar(root, tag=45200):
    # Cubic cell with reciprocal vectors 1 Å^-1, ENCUT just above a single
    # reciprocal step. At k=0: 0, +x, -x, +y, -y, +z, -z. At ±1/3: 0, ∓x.
    records = np.zeros((11, 32), "<f8")
    records[0, :3] = [256, 1, tag]
    records[1, :3] = [3, 2, 4]
    records[1, 3:12] = (2 * np.pi * np.eye(3)).ravel()
    lines = ["header"] * 5 + ["2 3 2"]
    for ik, k in enumerate([0, 1 / 3, -1 / 3]):
        start = 2 + 3 * ik
        records[start, :10] = [7 if ik == 0 else 2, k, 0, 0, 1., 0., 1., 5., 0., 0.]
        dtype = "<c8" if tag == 45200 else "<c16"
        records[start + 1].view(dtype)[0] = 0.5 if ik == 0 else 1.
        records[start + 2].view(dtype)[4 if ik == 0 else 1] = 1j
        lines.extend(["", f" {k:.10f} 0 0 0.333333333", "1  1.0000  1", "2  5.0000  0"])
    records.tofile(root / "WAVECAR")
    (root / "EIGENVAL").write_text("\n".join(lines))
    (root / "OUTCAR").write_text("E-fermi : 0.9900\n E-fermi : 1.0000 XC(G=0):  1.00")
    return Wavecar(root)


@pytest.mark.parametrize("tag", [45200, 45210])
def test_wavecar_g_order_phase_and_pseudo_norm(tmp_path, tag):
    wave = _wavecar(tmp_path, tag)
    assert wave.fermi == 1.
    assert np.array_equal(wave.gvectors[1], [[0, 0, 0], [-1, 0, 0]])
    shape = (9, 8, 7)
    y = np.arange(shape[1])[None, :, None] / shape[1]
    phi = np.exp(2j * np.pi * y) * np.ones(shape)
    u = wave.bloch(0, [0, 1], shape)
    assert np.allclose(u[1], 1j * phi.conj() / np.sqrt(np.prod(shape)))
    assert np.allclose(wave.matrix(0, 0, [0, 1], [0, 1], np.ones(shape)), np.diag([0.25, 1]))
    assert np.allclose(wave.matrix(0, 0, [1], [0], phi), [[0.5j]])
    with pytest.raises(ValueError, match="Grid too small"):
        wave.bloch(0, [0], (2, 2, 2))
    with pytest.raises(ValueError, match="differs"):
        wave.matrix(1, 2, [0], [0], phi)


def test_k_wrap_nonreal_q_and_hermiticity(tmp_path):
    wave = _wavecar(tmp_path)
    repeats = (3, 1, 1)
    q = np.array([1/3, 0, 0])
    # k+q wraps by +Gx. The Fourier component q-Gx scatters G=0 to G'=0.
    shape = (27, 8, 7)
    x = np.arange(shape[0])[:, None, None] / 9.
    d = np.cos(2 * np.pi * (2 / 3) * x + 0.2) * np.ones(shape)
    v = fold_supercell(d, repeats, q)
    reverse = fold_supercell(d, repeats, -q)
    m = wave.matrix(1, 2, [0, 1], [0, 1], v, q)
    m_rev = wave.matrix(2, 1, [0, 1], [0, 1], reverse, -q)
    assert np.allclose(m, m_rev.conj().T, atol=1e-13, rtol=0)
    assert abs(m[0, 0] - 1.5 * np.exp(-0.2j)) < 1e-13
    assert np.max(abs(m[1:])) < 1e-13
    with pytest.raises(ValueError, match="incommensurate"):
        fold_supercell(d, repeats, 0.5*q)


@pytest.mark.parametrize("device", [None, "cpu"])
def test_integrated_sticks_and_raw_g(tmp_path, device):
    wave = _wavecar(tmp_path)
    d = np.zeros((3, 27, 8, 7))
    d[0] = np.cos(2 * np.pi * 2 * np.arange(27)[:, None, None] / 27)
    energies = np.array([[0, -2, 0.01], [50, 70, 80], [50, 70, 80]])
    data = integrate_epc(
        wave, d, (3, 1, 1), wave.kpoints, energies / THZ_MEV, np.tile(np.eye(3), (3, 1, 1)),
        [12.], sigmas=[0.1, 0.2], save_g=tmp_path / "g.npz", device=device,
    )
    g = 1.5 * hbar * 1e10 / np.sqrt(2 * 12 * atomic_mass * 0.05 * electron_volt)
    assert data["n_imaginary_below_cutoff"] == 1
    for result in data["results"]:
        dos = 1 / (result["sigma_eV"] * np.sqrt(np.pi))
        lam_q = 2 * dos * g**2 / (3 * 0.05)
        assert result["dos_per_spin_eV"] == pytest.approx(dos)
        assert result["lambda_epc"] == pytest.approx(2 * lam_q / 3)
        assert np.allclose(np.array(result["lambda_qnu"])[:, 0], [0., lam_q, lam_q])
        assert result["omega_log_meV"] == pytest.approx(50.)
        assert result["omega_2_meV"] == pytest.approx(50.)
        sticks = np.array(result["alpha2F_weights_meV_qnu"])
        assert np.sum(sticks) == pytest.approx(50 * lam_q / 3)
        assert result["g_rms_meV_qnu"][1][0] == pytest.approx(g * 1000 / np.sqrt(3))
    with np.load(tmp_path / "g.npz") as saved:
        assert saved["delta_delta_eV_minus2"].shape == (9, 2)
        assert np.allclose(saved["g_eV"][:, 0].reshape(3, 3), np.diag([0, g, g]))


def test_invalid_spectra_and_wavecar_mismatch(tmp_path):
    with pytest.raises(ValueError, match="RMS"):
        allen_dynes(2., 80., 50.)
    _wavecar(tmp_path)
    path = tmp_path / "EIGENVAL"
    path.write_text(path.read_text().replace("1.0000", "1.0100"))
    with pytest.raises(ValueError, match="Mismatched"):
        Wavecar(tmp_path)


def test_correction_interference_and_accurate_fermi(tmp_path):
    _wavecar(tmp_path)
    with (tmp_path / "OUTCAR").open("a") as out:
        out.write("\n Fermi energy:   1.0000034187\n")
    wave = Wavecar(tmp_path)
    assert wave.fermi == 1.0000034187
    fields = np.ones((3, 9, 8, 7))

    def correction(iq, labels):
        ik, jk, n, m = labels
        assert iq == 0 and np.array_equal(ik, jk) and np.all(n == m)
        # All local diagonal elements are unity except at k=0, where ψ=0.5.
        diagonal = np.where(ik == 0, 0.25, 1.0)
        return (-0.5 + 0.25j) * diagonal[:, None] * np.ones((1, 3))

    data = integrate_epc(
        wave, fields, (1, 1, 1), [[0., 0., 0.]], [[1., 2., 3.]], np.eye(3)[None],
        [1.], correction=correction, save_g=tmp_path / "total.npz",
    )
    for item, smooth in zip(data["results"], data["local"]["results"]):
        lam = smooth["lambda_epc"]
        assert item["lambda_epc_nonlocal"] == pytest.approx(0.3125 * lam)
        assert item["lambda_epc_cross"] == pytest.approx(-lam)
        assert item["lambda_epc"] == pytest.approx(0.3125 * lam)
    with np.load(tmp_path / "total.npz") as saved:
        assert np.allclose(saved["g_eV"], (0.5 + 0.25j) * saved["local_g_eV"])
