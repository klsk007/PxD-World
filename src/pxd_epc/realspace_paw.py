"""Recover nonlocal PAW strengths from auxiliary scalar VASP eigenpairs.

Write H=T+V+P D P†, S=I+P Q P†. For each orbital column c, with energy e,
P†c is known, as is y=(e-T-V)c. First solve P x=y, then solve the small
atom-local systems D(P†c)=x+e Q(P†c). No fitting to band splittings or EPC
data is involved. The equations are overdetermined. Residuals, conditioning
and consistency against OUTCAR must be checked before using their solutions.
"""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
from ase.io import read
from scipy.fft import fftn, ifftn
from scipy.linalg import solve_sylvester

from .realspace_projectors import projectors
from .realspace_potential import read_grid
from .realspace_wave import Wavecar, _HSQDTM


def local_action(potential, g, coeffs, coarse):
    """Apply V to plane-wave columns, using VASP's coarse wavefunction grid."""
    shape = np.asarray(potential.shape)
    if coarse is not None:
        axes = [np.rint(np.fft.fftfreq(n)*n).astype(int) for n in coarse]
        vk = fftn(potential, norm="forward")[np.ix_(*axes)]
        for i, n in enumerate(coarse):
            if n % 2 == 0:
                vk.swapaxes(0, i)[n//2] = 0
        potential = ifftn(vk, norm="forward").real
        shape = coarse
    action = np.empty_like(coeffs)
    for start in range(0, coeffs.shape[1], 8):
        sl = slice(start, start+8)
        c = np.zeros((*shape, coeffs[:, sl].shape[1]), complex)
        c[tuple(g.T)] = coeffs[:, sl]
        psi = ifftn(c, axes=(0, 1, 2), overwrite_x=True)
        psi *= potential[..., None]
        action[:, sl] = fftn(psi, axes=(0, 1, 2), overwrite_x=True)[tuple(g.T)]
    return action


def recover(directory, *, coarse=True, nk=12, show=False):
    path = Path(directory)
    wave = Wavecar(path)
    out = (path / "OUTCAR").read_text()
    atoms = read(path / "POSCAR", format="vasp")
    _, v = read_grid(path / "LOCPOT", density=False)
    dims = re.search(r"NGX\s*=\s*(\d+)\s+NGY\s*=\s*(\d+)\s+NGZ\s*=\s*(\d+)", out)
    grid = tuple(map(int, dims.groups())) if coarse else None
    parts = []
    for ik in np.linspace(0, wave.nk-1, min(wave.nk, nk), dtype=int):
        pairs = projectors(wave, ik, atoms, path / "POTCAR")
        p = np.hstack([a for a, _ in pairs])
        c = wave.coefficients(ik, np.arange(wave.nb)).T
        g = wave.gvectors[ik]
        kg = (g + wave.kpoints[ik]) @ (2*np.pi*np.linalg.inv(wave.cell).T)
        kinetic = _HSQDTM * np.sum(kg**2, axis=1)
        e = wave.energies[ik]
        y = (e[None] - kinetic[:, None]) * c - local_action(v, g, c, grid)
        b = p.conj().T @ c
        x = np.linalg.lstsq(p, y, rcond=None)[0]
        # VASP's total-energy convergence does not imply convergence of
        # high empty bands. Screen on their D-independent residual.
        perp = np.linalg.norm(y - p @ x, axis=0)
        keep = perp < 1.e-4
        if not keep.any():
            raise ValueError(f"No accurate orbitals at k={ik}: {perp.min()}")
        parts.append((p, b[:, keep], x[:, keep], y[:, keep], e[keep]))
    matrices, conditions = [], []
    start = 0
    for _, q in pairs:
        sl = slice(start, start+len(q))
        start += len(q)
        lhs = np.hstack([b[sl] for p, b, x, y, e in parts])
        rhs = np.hstack([x[sl] + (q @ b[sl])*e for p, b, x, y, e in parts])
        a, t = (np.hstack((z.real, z.imag)) for z in (lhs, rhs))
        singular = np.linalg.svd(a, compute_uv=False)
        if len(singular) < len(q) or singular[-1] < singular[0]*1e-10:
            raise ValueError("Insufficient orbital probes for PAW strength")
        conditions.append(singular[0] / singular[-1])
        # Least squares under the real symmetric constraint D=D.T.
        gram, cross = a @ a.T, t @ a.T
        d = solve_sylvester(gram, gram, cross + cross.T)
        matrices.append((d + d.T) / 2)
    errors = []
    for p, b, x, y, e in parts:
        start = 0
        approx = np.empty_like(b)
        for d, (_, q) in zip(matrices, pairs):
            sl = slice(start, start+len(q))
            start += len(q)
            approx[sl] = d @ b[sl] - (q @ b[sl])*e
        errors.extend(np.linalg.norm(y - p @ approx, axis=0))
    rows = out.rsplit("pseudopotential strength for first ion", 1)[-1].splitlines()
    ref = np.array([list(map(float, row.split())) for row in rows[1:len(matrices[0])+1]])
    diff = matrices[0][:, :ref.shape[1]] - ref
    if show:
        print(path, grid, v.mean(), np.round(matrices[0][:5, :5], 5), ref[:5, :5])
    return matrices, dict(nstates=len(errors), max_residual_eV=float(max(errors)), rms_residual_eV=float(np.mean(np.square(errors))**.5),
                          max_condition=float(max(conditions)), outcar_max_eV=float(np.max(np.abs(diff))),
                          potential_mean_eV=float(v.mean()))


class PAWCorrection:
    """Add d(PDP†) − (ε_m+ε_n)/2 d(PQP†) to a local vertex.

    The symmetric energy convention guarantees reciprocity and reduces to
    the PAW generalized-eigenvalue derivative on shell. This is the pseudo
    Hamiltonian vertex, not the off-shell all-electron transformation.
    """
    def __init__(self, wave, atoms, potcar, qpoints, repeats, equilibrium, derivatives):
        self.wave = wave
        self.n = len(atoms)
        self.qpoints = np.asarray(qpoints)
        self.shifts = np.asarray(list(np.ndindex(*repeats)))
        self.d = equilibrium
        self.dd = derivatives
        self.b = []
        self.db = []
        for ik in range(wave.nk):
            pq = projectors(wave, ik, atoms, potcar)
            if not self.b:
                self.q = [q for _, q in pq]
                for _, q in pq:
                    self.b.append(np.empty((wave.nk, wave.nb, len(q)), complex))
                    self.db.append(np.empty((wave.nk, wave.nb, 3, len(q)), complex))
            kg = (wave.gvectors[ik]+wave.kpoints[ik]) @ (2*np.pi*np.linalg.inv(wave.cell).T)
            coeffs = wave.coefficients(ik, np.arange(wave.nb))
            for a, (p, _) in enumerate(pq):
                self.b[a][ik] = coeffs @ p.conj()
                for j in range(3):
                    self.db[a][ik, :, j] = (coeffs * (1j*kg[:, j])) @ p.conj()

    def __call__(self, iq, labels):
        ik, jk, n, m = labels
        energy = .5*(self.wave.energies[ik, n] + self.wave.energies[jk, m])
        phase = np.exp(-2j*np.pi * (self.shifts @ self.qpoints[iq]))
        values = np.zeros((len(ik), 3*self.n), complex)
        for a, (d, q) in enumerate(zip(self.d, self.q)):
            b, c = self.b[a][jk, m].conj(), self.b[a][ik, n]
            db, dc = self.db[a][jk, m].conj(), self.db[a][ik, n]
            e = energy[:, None]
            left = b @ d - e * (b @ q)
            right = c @ d.T - e * (c @ q.T)
            values[:, 3*a:3*a+3] += (np.einsum("bij,bj->bi", db, right)
                                      + np.einsum("bj,bij->bi", left, dc))
            # dD for all atoms in all images, for a displacement at the origin.
            ddq = np.einsum("r,irxy->ixy", phase, self.dd[a])
            values += np.einsum("bx,ixy,by->bi", b, ddq, c, optimize=True)
        return values
