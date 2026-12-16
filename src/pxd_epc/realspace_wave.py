"""Commensurate-mesh EPC from pseudo states and optional PAW corrections.

Atomic derivatives refer to displacements in one home cell of a diagonal
supercell. All wavefunctions are primitive-cell VASP pseudo states. Their
plane-wave norms are preserved. A PAW correction must include both nonlocal
matrix elements and the derivative of the overlap operator.
"""

from __future__ import annotations

import math
from pathlib import Path
import re

import numpy as np
from scipy.constants import atomic_mass, electron_volt, h, hbar, k as boltzmann
from scipy.fft import ifftn
from scipy.spatial import cKDTree

THZ_MEV = 1e15 * h / electron_volt
MEV_K = 1e-3 * electron_volt / boltzmann
# Use VASP's historical constants for the plane-wave cutoff. Reconstructed
# counts must agree with the count stored for every k in the file.
_HSQDTM = 13.605826 * 0.529177249**2


def read_eigenval(path):
    """Return fractional k, weights, energies (eV) for a scalar EIGENVAL."""
    with Path(path).open() as stream:
        for _ in range(5):
            next(stream)
        _, nk, nb = map(int, next(stream).split())
        rows = (line.split() for line in stream if line.strip())
        kw = np.empty((nk, 4))
        energies = np.empty((nk, nb))
        for ik in range(nk):
            kw[ik] = next(rows)
            for ib in range(nb):
                row = next(rows)
                if len(row) != 3 or int(row[0]) != ib + 1:
                    raise ValueError("Expected ISPIN=1 EIGENVAL in band order")
                energies[ik, ib] = float(row[1])
    return kw[:, :3], kw[:, 3], energies


def _phase(shape, vector):
    """exp(+2πi vector·r) on the primitive grid, with r fractional."""
    a, b, c = [np.exp(2j * np.pi * x * np.arange(n) / n) for x, n in zip(vector, shape)]
    return a[:, None, None] * b[None, :, None] * c[None, None, :]


class Wavecar:
    """Read one equilibrium VASP directory. All indices are zero based.

    Supports the little-endian standard complex WAVECAR (RTAG 45200 or
    45210), ISPIN=1, no SOC, static lattice. EIGENVAL and OUTCAR must come
    from the same job. File layout follows the WaveTrans description:
    https://www.andrew.cmu.edu/user/feenstra/wavetrans/
    """

    def __init__(self, directory):
        root = Path(directory)
        self._raw = np.memmap(root / "WAVECAR", mode="r", dtype="u1")
        recl, spin, tag = map(int, self._raw[:24].view("<f8"))
        if spin != 1 or tag not in (45200, 45210) or recl < 96:
            raise ValueError(f"Unsupported WAVECAR: ISPIN={spin}, RTAG={tag}, RECL={recl}")
        self._dtype = np.dtype("<c8" if tag == 45200 else "<c16")
        self._recl = recl
        info = self._raw[recl : recl + 96].view("<f8")
        self.nk, self.nb = map(int, info[:2])
        self.encut = float(info[2])
        self.cell = info[3:12].reshape(3, 3).copy()
        nrecords = 2 + (self.nb + 1) * self.nk
        if recl < (4 + 3 * self.nb) * 8 or self._raw.size < nrecords * recl:
            raise ValueError("Truncated WAVECAR or invalid record length")
        headers = np.ndarray(
            (self.nk, 4 + 3 * self.nb), dtype="<f8", buffer=self._raw,
            offset=2 * recl, strides=((self.nb + 1) * recl, 8),
        )
        self.kpoints = headers[:, 1:4].copy()
        k, self.weights, self.energies = read_eigenval(root / "EIGENVAL")
        if (self.energies.shape != (self.nk, self.nb)
                or not np.allclose(k, self.kpoints, rtol=0, atol=2e-7)
                or not np.allclose(self.energies, headers[:, 4::3], rtol=0, atol=1e-4)):
            raise ValueError("Mismatched WAVECAR and EIGENVAL")
        outcar = (root / "OUTCAR").read_text(errors="replace")
        fermi = re.findall(r"Fermi energy\s*:\s*([-+.\dEe]+)", outcar)
        if not fermi:
            fermi = re.findall(r"E-fermi\s*:\s*([-+.\dEe]+)", outcar)
        if not fermi:
            raise ValueError("Missing E-fermi in OUTCAR")
        self.fermi = float(fermi[-1])

        # |Gi + ki| <= |a_i| sqrt(ENCUT / HSQDTM) / (2π) for skew cells too.
        extent = np.linalg.norm(self.cell, axis=1) * np.sqrt(self.encut / _HSQDTM) / (2 * np.pi)
        bounds = np.ceil(extent + abs(self.kpoints).max(axis=0)).astype(int)
        axes = [np.r_[0 : n + 1, -n : 0] for n in bounds]
        # First reciprocal index changes fastest in the VASP record.
        g = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3, order="F")
        reciprocal = 2 * np.pi * np.linalg.inv(self.cell).T
        self.gvectors = []
        for ik, point in enumerate(self.kpoints):
            kg = (g + point) @ reciprocal
            gv = g[_HSQDTM * np.einsum("ij,ij->i", kg, kg) < self.encut]
            if len(gv) != headers[ik, 0] or len(gv) * self._dtype.itemsize > recl:
                raise ValueError(
                    f"WAVECAR k={ik} expected {len(gv)} plane waves, found {headers[ik, 0]}. "
                    "Check for gamma-only, spinor or variable-cell calculations."
                )
            self.gvectors.append(gv)

    def coefficients(self, ik, bands):
        """Unrenormalized pseudo coefficients, shape (bands, G)."""
        start = 3 + (self.nb + 1) * ik
        block = np.ndarray(
            (self.nb, len(self.gvectors[ik])), dtype=self._dtype, buffer=self._raw,
            offset=start * self._recl, strides=(self._recl, self._dtype.itemsize),
        )
        return block[np.atleast_1d(bands)].astype(complex)

    def bloch(self, ik, bands, shape):
        """Full Bloch functions, normalized for a discrete sum over the grid."""
        g = self.gvectors[ik]
        if np.any(np.ptp(g, axis=0) >= shape):
            raise ValueError("Grid too small to represent WAVECAR plane waves")
        coeffs = self.coefficients(ik, bands)
        grid = np.zeros((len(coeffs), *shape), complex)
        grid[:, g[:, 0], g[:, 1], g[:, 2]] = coeffs
        psi = ifftn(grid, axes=(-3, -2, -1), norm="ortho", overwrite_x=True)
        psi *= _phase(shape, self.kpoints[ik])
        return psi

    def matrix(self, ik, jk, bands_i, bands_j, potential, q=(0, 0, 0)):
        """<m,jk|Vq|n,ik> for Vq on one primitive cell, including Bloch phase.

        Input shape (..., nx, ny, nz), output shape (..., len(j), len(i)).
        Vq(r+T) = exp(+2πi q·T) Vq(r). Actual k vectors in the Bloch phases
        automatically account for reciprocal-lattice wraps at k+q.
        """
        offset = self.kpoints[ik] + q - self.kpoints[jk]
        if not np.allclose(offset, np.rint(offset), atol=2e-7, rtol=0):
            raise ValueError("k+q differs from k' modulo a reciprocal lattice vector")
        v = np.asarray(potential)
        shape = v.shape[-3:]
        initial = self.bloch(ik, bands_i, shape)
        final = self.bloch(jk, bands_j, shape)
        pairs = final.conj()[:, None] * initial[None, :]
        return np.tensordot(v, pairs, axes=((-3, -2, -1), (-3, -2, -1)))


def fold_supercell(derivatives, repeats, q):
    """Sum the home-atom perturbation on translated grid blocks with exp(-iq·T).

    For a cell displacement exp(+iq·R), the potential is the sum over R of
    exp(+iq·R) dV_0(r-R). Setting T=-R gives the negative phase used here.
    There is no division by the number of supercell images.
    """
    v = np.asarray(derivatives)
    repeats = np.asarray(repeats)
    q = np.asarray(q, float)
    if (repeats.shape != (3,) or repeats.dtype.kind not in "iu" or (repeats < 1).any()
            or np.any(v.shape[-3:] % repeats)):
        raise ValueError("Grid is incommensurate with supercell")
    if q.shape != (3,) or not np.allclose(q * repeats, np.rint(q * repeats), rtol=0, atol=1e-7):
        raise ValueError("q is incommensurate with supercell")
    shape = v.shape[-3:] // repeats
    out = np.zeros((*v.shape[:-3], *shape), complex)
    for shift in np.ndindex(*repeats):
        block = tuple(slice(x * n, (x + 1) * n) for x, n in zip(shift, shape))
        out += np.exp(-2j * np.pi * (q @ shift)) * v[(..., *block)]
    return out


def allen_dynes(lam, omega_log_meV, omega_2_meV, mu_star=0.10):
    """Allen–Dynes from EPC moments, including f1 and f2, with ω2 the RMS energy."""
    if min(lam, omega_log_meV, omega_2_meV, mu_star) < 0 or not np.isfinite(
        [lam, omega_log_meV, omega_2_meV, mu_star]
    ).all():
        raise ValueError("Expected finite nonnegative EPC moments and mu_star")
    if lam > 0 and (omega_log_meV == 0 or omega_2_meV < omega_log_meV * (1 - 1e-12)):
        raise ValueError("Expected RMS energy >= log average > 0")
    ratio = omega_2_meV / omega_log_meV if omega_log_meV else 1.0
    f1 = (1 + (lam / (2.46 * (1 + 3.8 * mu_star))) ** 1.5) ** (1 / 3)
    f2 = 1 + (ratio - 1) * lam**2 / (lam**2 + (1.82 * (1 + 6.3 * mu_star) * ratio)**2)
    denominator = lam - mu_star * (1 + 0.62 * lam)
    tc = 0.
    if denominator > 0:
        tc = omega_log_meV * MEV_K / 1.2 * math.exp(-1.04 * (1 + lam) / denominator)
    return dict(
        lambda_epc=lam, omega_log_meV=omega_log_meV, omega_log_K=omega_log_meV * MEV_K,
        omega_2_meV=omega_2_meV, f1=f1, f2=f2, tc_mcmillan_K=tc, tc_allen_dynes_K=f1 * f2 * tc,
    )


def _kmap(points, q):
    wrapped = points % 1
    tree = cKDTree(np.where(wrapped >= 1, 0, wrapped), boxsize=1.)
    distances, indices = tree.query(points + q)
    if distances.max() > 2e-7 or len(set(indices)) != len(points):
        raise ValueError("Need complete commensurate k mesh closed under k+q")
    return indices


def _transitions(wave, bands, partners, folded):
    """Contract all modes against batches of transition densities."""
    shape = folded.shape[-3:]
    ng = math.prod(shape)
    nmode = len(folded)
    buffer = np.empty((max(1, 2**21 // ng), ng), complex)
    fields = folded.reshape(nmode, ng).T
    labels, blocks = [], []
    num = 0
    for ik, jk in enumerate(partners):
        i, j = bands[ik], bands[jk]
        if not len(i) or not len(j):
            continue
        ket = wave.bloch(ik, i, shape).reshape(len(i), ng)
        bra = (ket if ik == jk else wave.bloch(jk, j, shape).reshape(len(j), ng)).conj()
        for m, left in zip(j, bra):
            for n, right in zip(i, ket):
                labels.append((ik, jk, n, m))
                np.multiply(left, right, out=buffer[num])
                num += 1
                if num == len(buffer):
                    blocks.append(buffer @ fields)
                    num = 0
    if num or not blocks:
        blocks.append(buffer[:num] @ fields)
    return np.asarray(labels, dtype=int).reshape(-1, 4).T, np.concatenate(blocks, axis=0)


def _device_transitions(wave, bands, partners, folded, device, batch=48):
    """Stream full-grid double-precision Bloch products through torch FFTs."""
    import torch

    shape = folded.shape[-3:]
    ng = math.prod(shape)
    labels = np.asarray([(i, j, n, m) for i, j in enumerate(partners)
                         for m in bands[j] for n in bands[i]], dtype=int).reshape(-1, 4)
    fields = torch.as_tensor(folded.reshape(len(folded), ng), device=device)
    parts = []
    # A fresh list per q bounds storage as k meshes grow.
    index = [np.ravel_multi_index(g.T, shape, mode="wrap") for g in wave.gvectors]
    if any(np.any(np.ptp(g, axis=0) >= shape) for g in wave.gvectors):
        raise ValueError("Insufficient wavefunction grid")
    axes = [torch.arange(n, device=device, dtype=torch.float64)/n for n in shape]
    for start in range(0, len(labels), batch):
        i, j, n, m = labels[start:start+batch].T
        ids, ib = np.r_[i, j], np.r_[n, m]
        idx = np.concatenate([index[k]+a*ng for a, k in enumerate(ids)])
        coef = np.concatenate([wave.coefficients(k, [b])[0] for k, b in zip(ids, ib)])
        grid = torch.zeros((len(ids), *shape), dtype=torch.complex128, device=device)
        grid.view(-1)[torch.as_tensor(idx, device=device)] = torch.as_tensor(coef, device=device)
        psi = torch.fft.ifftn(grid, dim=(1, 2, 3), norm="ortho")
        pairs = psi[len(i):].conj() * psi[:len(i)]
        diff = torch.as_tensor(wave.kpoints[i]-wave.kpoints[j], device=device)
        for d, x in enumerate(axes):
            phase = torch.exp((2j*np.pi)*diff[:, d, None]*x)
            view = [len(i), 1, 1, 1]
            view[d+1] = shape[d]
            pairs *= phase.reshape(view)
        parts.append(pairs.flatten(1) @ fields.T)
    matrix = torch.cat(parts).cpu().numpy() if parts else np.empty((0, len(folded)), complex)
    return labels.T, matrix


def integrate_epc(
    wave, derivatives, repeats, qpoints, frequencies_thz, eigenvectors, masses,
    sigmas=(0.05, 0.10, 0.20), mu_star=0.10, *, save_g=None, min_energy_meV=0.1,
    correction=None, device=None, interpolation=None,
):
    """Evaluate the double-delta sum on a uniform k and q grid.

    derivatives[3*a+axis,x,y,z] in eV/Å on the supercell. Eigenvectors are
    orthonormal columns [q,3*a+axis,nu] in cell-phase convention exp(+iq·R),
    masses in amu. Frequencies in THz are signed, with negative for imaginary.
    σ is the electronic Gaussian width in eV (standard deviation σ/√2).
    EF stays fixed at the OUTCAR value. The per-spin DOS and k sums use the
    same sampling and smearing. Exact discrete Eliashberg weights are in meV,
    include the q weights, and require no broadened phonon spectrum.

    Optional correction(iq, labels) returns an additive matrix in eV/Å with
    shape (transitions, 3*natoms). labels contains four rows ik, jk, n, m
    with the initial state (ik,n) and final state (jk,m), all zero based.
    Corrections are summed coherently. A second spectrum in 'local' omits
    them, and the total also reports the correction square and cross term.
    Optional interpolation.fold(deriv, q) returns the primitive-grid local
    vertex, e.g. a WignerSeitz map for an incommensurate phonon wavevector.
    """
    qpoints = np.asarray(qpoints, float)
    omega = np.asarray(frequencies_thz, float) * THZ_MEV
    eig = np.asarray(eigenvectors)
    masses = np.asarray(masses, float)
    widths = np.asarray(sigmas, float)
    deriv = np.asarray(derivatives)
    nq, nm = len(qpoints), 3 * len(masses)
    if (qpoints.shape != (nq, 3) or nq == 0 or omega.shape != (nq, nm)
            or eig.shape != (nq, nm, nm) or masses.shape != (nm // 3,)
            or (masses <= 0).any() or deriv.ndim != 4 or deriv.shape[0] != nm
            or widths.ndim != 1 or not len(widths) or (widths <= 0).any()
            or min_energy_meV < 0):
        raise ValueError("Invalid EPC grid, modes, masses or smearing")
    if not all(np.isfinite(x).all() for x in (qpoints, omega, eig, masses, deriv, widths)):
        raise ValueError("Non-finite EPC inputs")
    if not np.allclose(eig.conj().transpose(0, 2, 1) @ eig, np.eye(nm), atol=1e-6):
        raise ValueError("Use orthonormal mass-weighted eigenvectors")
    if not np.allclose(wave.weights, wave.weights.mean(), atol=1e-10):
        raise ValueError("Uniform k-point weights required")
    valid = omega > min_energy_meV
    # ħ/sqrt(2 M * phonon_energy) in Å, with M supplied in amu.
    amplitude = np.zeros_like(omega)
    amplitude[valid] = 1e10 * hbar / np.sqrt(2 * atomic_mass * omega[valid] * 1e-3 * electron_volt)
    delta_e = wave.energies - wave.fermi
    cutoff = 5 * widths.max()
    bands = [np.flatnonzero(np.abs(row) <= cutoff) for row in delta_e]
    if not any(map(len, bands)):
        raise ValueError("No wavefunctions in the Fermi window")
    delta = np.exp(-(delta_e[..., None] / widths)**2) / (np.sqrt(np.pi) * widths)
    dos = delta.sum(axis=(0, 1)) / wave.nk
    if (dos <= 0).any() or not np.isfinite(dos).all():
        raise ValueError("Vanishing or invalid DOS at EF")

    weighted = np.zeros((len(widths), nq, nm))
    local = np.zeros_like(weighted)
    nonlocal_only = np.zeros_like(weighted)
    joint = np.zeros((len(widths), nq))
    archive = []
    for iq, q in enumerate(qpoints):
        partners = _kmap(wave.kpoints, q)
        field = (fold_supercell(deriv, repeats, q) if interpolation is None
                 else interpolation.fold(deriv, q))
        if device is None:
            labels, matrix = _transitions(wave, bands, partners, field)
        else:
            labels, matrix = _device_transitions(wave, bands, partners, field, device)
        ik, jk, n, m = labels
        dd = delta[ik, n] * delta[jk, m]
        transform = eig[iq] * amplitude[iq] / np.sqrt(masses.repeat(3))[:, None]
        g_local = matrix @ transform
        g = g_local
        if correction is not None:
            extra = np.asarray(correction(iq, labels))
            if extra.shape != matrix.shape or not np.isfinite(extra).all():
                raise ValueError("Invalid matrix element correction")
            g_nonlocal = extra @ transform
            g = g_local + g_nonlocal
            local[:, iq] = dd.T @ (np.abs(g_local)**2) / wave.nk
            nonlocal_only[:, iq] = dd.T @ (np.abs(g_nonlocal)**2) / wave.nk
        weighted[:, iq] = dd.T @ (np.abs(g)**2) / wave.nk
        joint[:, iq] = dd.sum(axis=0) / wave.nk
        if save_g is not None:
            entry = (np.full(len(ik), iq), ik, jk, n, m, g, dd)
            archive.append(entry if correction is None else (*entry, g_local))

    if save_g is not None:
        keys = ("iq", "ik", "jk", "n", "m", "g_eV", "delta_delta_eV_minus2")
        if correction is not None:
            keys += ("local_g_eV",)
        arrays = {key: np.concatenate(parts) for key, parts in zip(keys, zip(*archive))}
        np.savez_compressed(
            save_g, **arrays, kpoints=wave.kpoints, qpoints=qpoints, frequencies_meV=omega,
            energies_eV=wave.energies, fermi_eV=wave.fermi, sigma_eV=widths, included_qnu=valid,
        )

    common = dict(
        fermi_eV=wave.fermi, nk=wave.nk, nb=wave.nb, qpoints=qpoints.tolist(),
        frequencies_meV=omega.tolist(), included_qnu=valid.tolist(), min_energy_meV=min_energy_meV,
        n_imaginary_below_cutoff=int(np.sum(omega < -min_energy_meV)), mu_star=mu_star,
        sigma_definition="exp(-(E/sigma)^2)/(sqrt(pi)*sigma)", fermi_window_eV=float(cutoff),
    )
    result = dict(common, results=_spectra(weighted, joint, omega, valid, widths, dos, mu_star))
    if correction is not None:
        smooth = _spectra(local, joint, omega, valid, widths, dos, mu_star)
        result["local"] = dict(common, results=smooth)
        for s, total in enumerate(result["results"]):
            nl = float(2e3 * np.sum(nonlocal_only[s][valid] / omega[valid]) / (dos[s] * nq))
            total.update(lambda_epc_nonlocal=nl,
                         lambda_epc_cross=total["lambda_epc"] - smooth[s]["lambda_epc"] - nl)
    return result


def _spectra(weighted, joint, omega, valid, widths, dos, mu_star):
    nq = len(omega)
    results = []
    for s, width in enumerate(widths):
        # A_qν = sum_kmn |g|² δδ / (N_k N_q DOS), λ_qν = 2 N_q A_qν / ω_qν.
        sticks = 1e3 * weighted[s] / (dos[s] * nq)
        coupling = np.zeros_like(omega)
        coupling[valid] = 2 * nq * sticks[valid] / omega[valid]
        rms = np.divide(weighted[s], joint[s, :, None], where=joint[s, :, None] > 0,
                        out=np.zeros_like(coupling))
        lam = float(coupling.sum() / nq)
        wlog = w2 = 0.
        if lam > 0:
            weights = coupling[valid] / (lam * nq)
            wlog = math.exp(weights @ np.log(omega[valid]))
            w2 = math.sqrt(weights @ omega[valid]**2)
        results.append(dict(
            sigma_eV=float(width), dos_per_spin_eV=float(dos[s]),
            joint_dos_eV_minus2_q=joint[s].tolist(), lambda_qnu=coupling.tolist(),
            g_rms_meV_qnu=(1e3 * np.sqrt(rms)).tolist(), alpha2F_weights_meV_qnu=sticks.tolist(),
            **allen_dynes(lam, wlog, w2, mu_star),
        ))
    return results
