"""Real-space electron-phonon coupling without Wannier interpolation.

Input conventions
-----------------
All lattice vectors are rows in Å. A positive rho counts electrons per Å³.
One signed displacement pair per home-cell Cartesian component produces
dV[3*a+j,x,y,z] in eV/Å on a diagonal supercell. Use the same image and atom
order in phonons, grid generation and projection. For a frozen potential
functional, omit 'correction' to obtain the multiplicative contribution.
The PAW option additionally needs finite differences of the one-center
strengths, for example from scripts/supercond_paw.py. No DFPT data are
arguments to this calculation. For scalar NC UPFs use KBCorrection instead.
WignerSeitz interpolates the screened local response only. Evaluate the
nonlocal term directly at the initial and final plane-wave momenta.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from scipy.special import spherical_jn, erf

try:
    from scipy.special import sph_harm_y
except ImportError:  # SciPy < 1.15
    from scipy.special import sph_harm

    def sph_harm_y(degree, m, theta, phi):
        return sph_harm(m, degree, phi, theta)

from .realspace_paw import PAWCorrection
from .realspace_phonons import (
    finite_displacement_phonons, frozen_backbone_forces, mode_softening,
    softening_correlation,
)
from .realspace_potential import (
    BOHR_A, HARTREE_EV, effective_potential, hartree_potential, pbe_potential, read_locpot,
)
from .realspace_wave import (
    THZ_MEV, Wavecar, allen_dynes, fold_supercell, integrate_epc, read_eigenval,
)
from .realspace_qe import QEWave

__all__ = [
    "PAWCorrection", "Wavecar", "allen_dynes", "deformation", "effective_potential",
    "finite_displacement_phonons", "fold_supercell", "frozen_backbone_forces",
    "hartree_potential", "integrate_epc", "mode_softening", "pbe_potential",
    "read_eigenval", "read_locpot", "spectrum", "transition_derivatives",
    "NCUPF", "KBCorrection", "WignerSeitz", "nc_local_derivatives", "QEWave",
]


def deformation(plus, minus, step_A, volume_A3):
    """Central derivative in the mean-zero gauge and the pre-projection integral.

    Both density and local-potential differences use this operation. The
    unprojected integral has units e/Å for density. The correction is only
    the constant Fourier coefficient, accumulated in extended precision
    where available. Inputs are not modified.
    """
    p, m = np.asarray(plus, float), np.asarray(minus, float)
    if p.shape != m.shape or p.ndim != 3 or step_A <= 0 or volume_A3 <= 0:
        raise ValueError("Inconsistent displacement pair or units")
    d = (p - m) / (2*step_A)
    if not np.isfinite(d).all():
        raise ValueError("Nonfinite derivative")
    mean = d.mean(dtype=np.longdouble)
    return d - float(mean), float(mean * volume_A3)


def transition_derivatives(wave, derivatives, repeats, qpoints, iq, ik, jk,
                           bands_i, bands_j, correction=None, *, interpolation=None):
    """Return local and full Cartesian derivatives [3N, final, initial]."""
    q = qpoints[iq]
    v = (fold_supercell(derivatives, repeats, q) if interpolation is None
         else interpolation.fold(derivatives, q))
    local = wave.matrix(ik, jk, bands_i, bands_j, v, q)
    if correction is None:
        return local, local
    rows = np.array([(ik, jk, i, j) for j in bands_j for i in bands_i], dtype=int)
    extra = correction(iq, rows.T).T.reshape(local.shape)
    return local, local + extra


def spectrum(wave, derivatives, repeats, modes, sigmas, mu_star=.10, *,
             correction=None, save_g=None, device=None, interpolation=None):
    """Compute all Fermi-surface sums and optical diagnostic correlations.

    'modes' is the output of finite_displacement_phonons with optional
    'softening'. Eigenvector rows carry the cell phase, with no site phase.
    Supply a WignerSeitz map for q off the commensurate supercell mesh.
    """
    energy = modes["energies_meV"]
    nq, nm = energy.shape
    columns = modes["eigenvectors"].reshape(nq, nm, nm).transpose(0, 2, 1)
    result = integrate_epc(
        wave, derivatives, repeats, modes["qpoints"], energy / THZ_MEV,
        columns, modes["masses"], sigmas, mu_star, correction=correction, save_g=save_g, device=device,
        interpolation=interpolation,
    )
    if "softening" in modes:
        for branch in (result, result.get("local", {})):
            for row in branch.get("results", []):
                row["softening"] = softening_correlation(
                    energy, modes["softening"], np.asarray(row["lambda_qnu"])
                )
    return result

@dataclass
class NCUPF:
    """Scalar norm-conserving UPF 2 data in Ry and bohr.

    PP_BETA stores rβ, PP_RHOATOM stores 4πr²ρ and PP_NLCC stores ρ_core.
    D acts on radial projectors and is the identity in magnetic indices.
    See https://pseudopotentials.quantum-espresso.org/home/unified-pseudopotential-format
    """

    element: str
    zval: float
    r: np.ndarray
    rab: np.ndarray
    local: np.ndarray
    rhoatom: np.ndarray
    core: np.ndarray
    ell: np.ndarray
    beta: np.ndarray
    dij: np.ndarray

    @classmethod
    def read(cls, path):
        # PP_INFO is an arbitrary human-readable preamble, sometimes not XML.
        xml = re.sub(r"<PP_INFO\b[^>]*>.*?</PP_INFO>", "", Path(path).read_text(), flags=re.S)
        root = ET.fromstring(xml)
        header = root.find("PP_HEADER")
        if header is None:
            raise ValueError("Expected an XML UPF 2 header")
        h = header.attrib

        def yes(k):
            return h.get(k, "").strip(" .").lower() in {"t", "true", "1"}

        if (h["pseudo_type"].strip() != "NC" or any(yes(k) for k in
                ("is_ultrasoft", "is_paw", "has_so", "is_coulomb"))
                or h.get("relativistic", "").strip() == "full"
                or root.find("PP_NONLOCAL/PP_AUGMENTATION") is not None):
            raise ValueError("Only scalar NC UPFs without augmentation are supported")

        def data(name, size):
            node = root.find(name)
            if node is None:
                raise ValueError(f"Missing {name}")
            s = (node.text or "").replace("D", "E").replace("d", "e")
            a = np.asarray(s.split(), float)
            if len(a) != size or not np.isfinite(a).all():
                raise ValueError(f"Invalid {name}")
            return a

        n, p = int(h["mesh_size"]), int(h["number_of_proj"])
        r, rab = (data("PP_MESH/PP_" + key, n) for key in ("R", "RAB"))
        if n < 3 or r[0] < 0 or min(np.diff(r)) <= 0 or min(rab) < 0:
            raise ValueError("Invalid UPF radial mesh")
        beta = np.zeros((p, n))
        ell = np.zeros(p, int)
        for i in range(p):
            name = f"PP_NONLOCAL/PP_BETA.{i+1}"
            node = root.find(name)
            if node is None:
                raise ValueError(f"Missing {name}")
            ell[i] = int(node.attrib["angular_momentum"])
            size = int(node.get("size", n))
            beta[i, :size] = data(name, size)
            cut = int(node.get("cutoff_radius_index", size))
            if cut > 0:
                beta[i, cut:] = 0
        d = data("PP_NONLOCAL/PP_DIJ", p*p).reshape(p, p) if p else np.empty((0, 0))
        if (not np.allclose(d, d.T, rtol=0, atol=1e-10) or np.any(ell < 0)
                or np.any(abs(d[ell[:, None] != ell]) > 1e-10)):
            raise ValueError("Invalid scalar PP_DIJ")
        core = data("PP_NLCC", n) if yes("core_correction") else np.zeros(n)
        return cls(h["element"].strip(), float(h["z_valence"]), r, rab, data("PP_LOCAL", n),
                   data("PP_RHOATOM", n), core, ell, beta, d)

    def _transform(self, values, degree, gmax):
        """Tabulate ∫ j_l(gr) f(r) dr using Simpson weights on the UPF index mesh."""
        # Match QE's odd-point quadrature. The Coulomb tail has already
        # been subtracted analytically, so an omitted outer point is harmless.
        n = len(self.r) - (len(self.r) + 1) % 2
        w = np.ones(n)
        w[1:-1:2], w[2:-1:2] = 4, 2
        f = values[..., :n] * (self.rab[:n] * w / 3)
        x = .005 * np.arange(int(gmax / .005) + 5)
        out = np.empty((*values.shape[:-1], len(x)))
        for start in range(0, len(x), 256):
            sl = slice(start, start+256)
            out[..., sl] = f @ spherical_jn(degree, self.r[:n, None] * x[sl])
        return CubicSpline(x, out, axis=-1, extrapolate=False)

    def projector_table(self, gmax_A):
        """Radial Fourier-Bessel tables up to a specified |k+G| in Å⁻¹."""
        return {degree: self._transform(self.beta[self.ell == degree]*self.r, degree, gmax_A*BOHR_A)
                for degree in np.unique(self.ell)}

    def projectors(self, kg, position, volume, table=None):
        """Return <k+G|β> [G,μ] and expanded D [μ,ν] in eV.

        kg is Cartesian in Å⁻¹, position in Å, volume in Å³. A complex
        spherical-harmonic basis is equivalent to QE's real basis since
        every angular channel includes all m with identical D.
        """
        kg = np.asarray(kg, float)
        norm = np.linalg.norm(kg, axis=1)
        if table is None:
            table = self.projector_table(norm.max())
        theta = np.arccos(np.divide(kg[:, 2], norm, out=np.zeros_like(norm), where=norm > 0))
        phi = np.arctan2(kg[:, 1], kg[:, 0])
        phase = 4*np.pi*np.exp(-1j*(kg @ position)) / np.sqrt(volume / BOHR_A**3)
        ncol = (2*self.ell+1).sum()
        b = np.empty((len(kg), ncol), complex)
        d = np.zeros((ncol, ncol))
        start = 0
        for degree in np.unique(self.ell):
            m = np.arange(-degree, degree+1)
            ids = np.flatnonzero(self.ell == degree)
            y = sph_harm_y(degree, m[:, None], theta, phi)
            radial = table[degree](norm*BOHR_A)
            sl = slice(start, start+len(m)*len(ids))
            b[:, sl] = (radial[:, None, :] * y * ((-1j)**degree * phase)).reshape(-1, len(kg)).T
            d[sl, sl] = np.kron(self.dij[np.ix_(ids, ids)], np.eye(len(m))) * (.5*HARTREE_EV)
            start = sl.stop
        return b, d

    def form_factors(self, g_A):
        """Local potential (eV Å³), atomic valence and NLCC core (electrons).

        At G=0 only the short-range local term is returned. This constant
        cancels in every displacement derivative.
        """
        r, z = self.r, self.zval
        g = np.asarray(g_A)*BOHR_A
        # Split off -2Z erf(r)/r including its Fourier transform, in Ry.
        short = 4*np.pi*r*(r*self.local + 2*z*erf(r))
        table = self._transform(np.stack([short, self.rhoatom, 4*np.pi*r*r*self.core]), 0, g.max())
        local, valence, core = table(g)
        pole = 8*np.pi*z*np.exp(-g*g/4) / np.where(g > 0, g*g, np.inf)
        return (local-pole)*(.5*HARTREE_EV*BOHR_A**3), valence, core


class KBCorrection:
    """Analytic two-sided NC derivative with no fitted or displaced DFT input.

    Precontract the projectors for each equilibrium k on first use.
    The phase uses the actual k+G on each side, including reciprocal wraps.
    """

    displaced_dft_probes = 0

    def __init__(self, wave, positions, upfs):
        self.wave = wave
        self.positions = np.asarray(positions, float)
        self.upfs = list(upfs)
        if self.positions.shape != (len(self.upfs), 3):
            raise ValueError("Expected one Cartesian position per NC UPF")
        self.reciprocal = 2*np.pi*np.linalg.inv(wave.cell).T
        self.volume = abs(np.linalg.det(wave.cell))
        self.cache = {}
        self.tables = {}

    def _project(self, k):
        if k in self.cache:
            return self.cache[k]
        kg = (self.wave.gvectors[k] + self.wave.kpoints[k]) @ self.reciprocal
        gmax = np.linalg.norm(kg, axis=1).max()
        coeff = self.wave.coefficients(k, np.arange(self.wave.nb))
        values = []
        for pos, pp in zip(self.positions, self.upfs):
            key = id(pp)
            if key not in self.tables or self.tables[key][0] < gmax:
                self.tables[key] = (gmax+.5, pp.projector_table(gmax+.5))
            b, d = pp.projectors(kg, pos, self.volume, self.tables[key][1])
            # p[n,μ] = <βμ|ψn>, dp[n,j,μ] = <∂jβμ|ψn>.
            p = coeff @ b.conj()
            dp = np.stack([(coeff * (1j*x)) @ b.conj() for x in kg.T], axis=1)
            values.append((p, dp, p @ d.T, dp @ d.T))
        self.cache[k] = values
        return values

    def __call__(self, iq, labels):
        """Same [ik,jk,n,m] index convention as integrate_epc. No q lookup needed."""
        ik, jk, n, m = np.asarray(labels)
        result = np.empty((len(ik), len(self.upfs), 3), complex)
        for t, (i, j, a, b) in enumerate(zip(ik, jk, n, m)):
            for site, (left, right) in enumerate(zip(self._project(j), self._project(i))):
                p, dp, _, _ = left
                _, _, d_p, d_dp = right
                result[t, site] = dp[b].conj() @ d_p[a] + d_dp[a] @ p[b].conj()
        return result.reshape(len(ik), 3*len(self.upfs))


class WignerSeitz:
    """Localize each dV on the supercell Wigner-Seitz cell of its displaced atom.

    For every primitive grid point r and block T choose the shortest
    r+T+L-τ_a over superlattice translations L, splitting ties equally.
    Sites are unwrapped Cartesian positions in the *same image* used for
    the perturbation. Using just the block origin breaks this construction
    for off-origin atoms, especially in nonorthogonal cells.
    """

    def __init__(self, cell, positions, repeats, shape, *, atol=1e-9):
        cell = np.asarray(cell, float)
        positions = np.asarray(positions, float)
        repeats, shape = np.asarray(repeats), np.asarray(shape)
        if (cell.shape != (3, 3) or positions.ndim != 2 or positions.shape[1] != 3
                or not len(positions) or atol < 0 or any(a.shape != (3,)
                or a.dtype.kind not in "iu" or min(a) <= 0 for a in (repeats, shape))
                or np.any(shape % repeats)):
            raise ValueError("Invalid supercell, positions or grid")
        self.shape = tuple(shape)
        self.primitive = tuple(shape // repeats)
        self.repeats = tuple(repeats)
        self.natom = len(positions)
        lattice = repeats[:, None] * cell
        inv = np.linalg.inv(lattice)
        # Bound the closest image distance by rounding fractional coordinates.
        # Cauchy-Schwarz with the dual vectors then bounds *every* tied index.
        corners = np.array(list(product([-.5, .5], repeat=3)))
        radius = np.linalg.norm(corners @ lattice, axis=1).max() + atol
        bound = np.floor(.5 + radius*np.linalg.norm(inv, axis=0)).astype(int)
        images = np.array(list(product(*(range(-i, i+1) for i in bound))))
        tree = cKDTree(images @ lattice)
        xyz = np.indices(self.primitive).reshape(3, -1).T / np.array(self.primitive)
        self.maps = []
        for pos in positions:
            blocks = []
            for shift in np.ndindex(*repeats):
                diff = (xyz+shift) @ cell - pos
                base = np.rint(diff @ inv).astype(int)
                remainder = diff - base @ lattice
                dist, idx = tree.query(remainder, k=2)
                tied = np.flatnonzero(dist[:, 1] <= dist[:, 0]+atol)
                translations = shift - (base + images[idx[:, 0]]) * repeats
                # Cache phase indices, not a dense matrix of all grid images.
                code = np.ravel_multi_index((images[idx[:, 0]] + bound).T, 2*bound+1)
                base_code = np.ravel_multi_index((base-base.min(axis=0)).T, np.ptp(base, axis=0)+1)
                _, first, ids = np.unique(code + len(images)*base_code, return_index=True,
                                          return_inverse=True)
                ties = []
                if len(tied):
                    neighbours = tree.query_ball_point(remainder[tied], dist[tied, 0]+atol)
                    counts = np.array([len(row) for row in neighbours])
                    trans = shift - (base[np.repeat(tied, counts)] +
                                     images[np.concatenate(neighbours).astype(int)]) * repeats
                    ties = (tied, counts, trans)
                blocks.append((translations[first], ids.astype(np.int32), ties))
            self.maps.append(blocks)

    def fold(self, derivatives, q):
        """Bloch sum with −2πiq·(T+L), all grid blocks counted exactly once."""
        v = np.asarray(derivatives)
        q = np.asarray(q, float)
        if v.shape != (3*self.natom, *self.shape) or q.shape != (3,) or not np.isfinite(q).all():
            raise ValueError("Inconsistent Cartesian derivatives or q")
        out = np.zeros((self.natom, 3, np.prod(self.primitive)), complex)
        for a, blocks in enumerate(self.maps):
            for shift, (translations, ids, ties) in zip(np.ndindex(*self.repeats), blocks):
                phase = np.exp(-2j*np.pi*(translations @ q))[ids]
                if ties:
                    tied, counts, trans = ties
                    values = np.exp(-2j*np.pi*(trans @ q))
                    phase[tied] = np.add.reduceat(values, counts.cumsum()-counts) / counts
                sl = tuple(slice(t*n, (t+1)*n) for t, n in zip(shift, self.primitive))
                out[a] += v[(slice(3*a, 3*a+3), *sl)].reshape(3, -1) * phase
        return out.reshape(3*self.natom, *self.primitive)


def nc_local_derivatives(cell, positions, upfs, repeats, equilibrium_rho, deformation_drho,
                         *, ecutrho_Ry, device="cpu", xc_step_A=1e-4):
    """Screened NC local vertex on the supercell in eV/Å.

    equilibrium_rho is the one QE equilibrium valence density (primitive,
    e/Å³). deformation_drho is the neutral model deformation response *after
    subtracting the original atomic superposition*, [3N,nx,ny,nz] in e/Å⁴.
    Reinsert the NC atomic response using PP_RHOATOM. This transfer of the
    bonding response between pseudizations is an approximation. The ionic,
    atomic and NLCC derivatives themselves are analytic in Fourier space.
    The PBE directional difference uses two evaluations of a functional at
    the same equilibrium state, with no additional electronic calculation.
    """
    from scipy.fft import fftn, ifftn
    from .realspace_potential import _reciprocal, FOUR_PI_E2

    drho = np.asarray(deformation_drho, float)
    shape = drho.shape[1:]
    reps = np.asarray(repeats)
    if (drho.ndim != 4 or drho.shape[0] != 3*len(upfs) or reps.shape != (3,)
            or reps.dtype.kind not in "iu" or np.any(reps < 1)
            or np.ndim(equilibrium_rho) != 3 or np.any(np.shape(equilibrium_rho)*reps != shape)
            or np.shape(positions) != (len(upfs), 3) or xc_step_A <= 0
            or ecutrho_Ry <= 0 or not np.isfinite(drho).all()):
        raise ValueError("Invalid NC response grid or units")
    sc = reps[:, None]*np.asarray(cell)
    scale = np.prod(shape)/abs(np.linalg.det(sc))
    axes, b, g2 = _reciprocal(shape, sc)
    xyz = np.meshgrid(*axes, indexing="ij", sparse=True)
    g = [sum(x*w for x, w in zip(xyz, v)) for v in b.T]
    mask = g2*BOHR_A**2 <= ecutrho_Ry
    for j, n in enumerate(shape):
        if n % 2 == 0:
            mask.swapaxes(j, 0)[n//2] = False
    select = tuple(slice(None, None, int(s)) for s in reps)
    kernel = FOUR_PI_E2 / np.where(g2 > 0, g2, np.inf)
    reference = np.asarray(equilibrium_rho, float).copy()
    factors, phases = {}, []
    for pos, pp in zip(positions, upfs):
        if id(pp) not in factors:
            radial = pp.form_factors(np.sqrt(g2[mask]))
            factors[id(pp)] = radial
        phase = scale*np.exp(-1j*sum(x[mask]*p for x, p in zip(g, pos)))
        phases.append(phase)
        ck = np.zeros(shape, complex)
        ck[mask] = phase*factors[id(pp)][2]
        reference += ifftn(ck[select]).real
    reference = np.tile(reference, reps)
    result = np.empty_like(drho)
    for i, response in enumerate(drho):
        site, axis = divmod(i, 3)
        ion, valence, core = factors[id(upfs[site])]
        dphase = -1j*g[axis][mask]*phases[site]
        response_g = fftn(response)[mask] + dphase*valence
        response_g[0] = 0
        total = np.zeros(shape, complex)
        total[mask] = response_g + dphase*core
        increment = xc_step_A*ifftn(total).real
        xc = (pbe_potential(reference+increment, sc, device=device)
              - pbe_potential(reference-increment, sc, device=device)) / (2*xc_step_A)
        total[mask] = ion*dphase + kernel[mask]*response_g + fftn(xc)[mask]
        total[0, 0, 0] = 0
        result[i] = ifftn(total).real
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite screened response")
    return result

