"""Spin-unpolarized PBE local KS potential on a periodic VASP fine grid.

Inputs are positive electron number densities in e/Å³ (CHGCAR convention),
row lattice vectors in Å and arrays indexed [x, y, z]. The POTCAR path stays
on the licensed machine. On-site PAW matrix elements and overlap operators
are separate from this multiplicative potential.

For a displacement coordinate u, form [V(+δ)-V(-δ)]/(2δ) after evaluating
each field at its displaced ionic positions. Only the Hartree operator is
linear in the valence density. Evaluate PBE on the combined valence and
partial core density at each endpoint, including the core displacement.
All fields use a separate mean-zero gauge so a rigid potential shift drops
out. Use the unshifted LOCPOT values from read_grid for a KS residual that
also uses the absolute VASP eigenvalue gauge.

The implementation targets scalar PAW_PBE datasets with 1000 reciprocal
samples per local table and one dataset per element, and the default
GGA_COMPAT=.TRUE. grid. This is an independent FFT discretization of PBE.
Interpolation, high-G truncation, constants and SCF/grid output precision
can leave small residuals against VASP. Validate each setup using
scripts/check_realspace_potential.py and LVTOT=.TRUE., LVHAR=.FALSE.
See https://vasp.at/wiki/LVTOT and https://vasp.at/wiki/GGA_COMPAT.
"""
from functools import lru_cache
import gzip
import math
from pathlib import Path

import numpy as np
from scipy.fft import fftfreq, fftn, ifftn
from scipy.interpolate import CubicSpline
import torch

from .screening import HARTREE_COULOMB_EV_A
from .vasp_io import (
    _potcar_block_z_and_zval, _read_chgcar_grid_floats, _read_vasp_header_from_stream,
    _split_potcar_blocks,
)

BOHR_A = 0.529177210903
HARTREE_EV = HARTREE_COULOMB_EV_A / BOHR_A
FOUR_PI_E2 = 4 * np.pi * HARTREE_COULOMB_EV_A


def _reciprocal(shape, cell):
    if len(shape) != 3:
        raise ValueError("Expected one three-dimensional density")
    axes = [np.rint(fftfreq(n) * n) for n in shape]
    b = 2 * np.pi * np.linalg.inv(cell).T
    xyz = np.meshgrid(*axes, indexing="ij", sparse=True)
    g2 = sum(sum(x * w for x, w in zip(xyz, v))**2 for v in b.T)
    return axes, b, g2


def hartree_potential(rho, cell):
    """Return V_H in eV. The periodic Poisson gauge removes G=0.

    Taking the real part symmetrizes the inverse Laplacian at aliased
    Nyquist vectors of skew cells.
    """
    rho = np.asarray(rho, dtype=np.float64)
    _, _, g2 = _reciprocal(rho.shape, cell)
    g2[0, 0, 0] = np.inf
    return ifftn(fftn(rho) * (FOUR_PI_E2 / g2)).real


def _pbe_energy_density(n, grad2):
    """Unpolarized PBE in Hartree/bohr³, with PW92 uniform correlation.

    Perdew, Burke & Ernzerhof, Phys. Rev. Lett. 77, 3865 (1996), Eqs.
    7, 8 and 14. Use squared gradients to keep dE/dn regular at |∇n|=0.
    """
    pi = math.pi
    gamma = (1.0 - math.log(2.0)) / pi**2
    beta = 0.06672455060314922
    kappa, mu = 0.804, beta * pi**2 / 3
    kf = (3 * pi**2 * n)**(1/3)
    s2 = grad2 / (2 * n * kf)**2
    ex = -3 * kf / (4 * pi) * (1 + kappa - kappa / (1 + (mu / kappa) * s2))
    rs = (3 / (4 * pi * n))**(1/3)
    r = rs.sqrt()
    a = 0.0310907
    q = 2 * a * r * (7.5957 + r * (3.5876 + r * (1.6382 + r * 0.49294)))
    ec = -2 * a * (1 + 0.21370 * rs) * torch.log1p(1 / q)
    t2 = grad2 * pi / (16 * kf * n**2)
    at2 = (beta / gamma) * t2 / torch.expm1(-ec / gamma)
    h = gamma * torch.log1p((beta / gamma) * t2 * (1 + at2) / (1 + at2 + at2**2))
    return n * (ex + ec + h)


def _pbe_grid(n, cell):
    axes, b, _ = _reciprocal(n.shape, cell)
    xyz = np.meshgrid(*axes, indexing="ij", sparse=True)
    nk = torch.fft.fftn(n)
    grad2 = 0.
    for v in b.T:
        g = sum(x * w for x, w in zip(xyz, v)) * BOHR_A
        # Drop the full unpaired Nyquist planes in both gradient and
        # divergence, preserving a skew-adjoint operator on skew cells.
        for i, size in enumerate(n.shape):
            if size % 2 == 0:
                g.swapaxes(0, i)[size // 2] = 0
        grad = torch.fft.ifftn(nk * (1j * torch.as_tensor(g, device=n.device))).real
        grad2 = grad2 + grad**2
    return _pbe_energy_density(n, grad2)


@torch.inference_mode(False)
@torch.enable_grad()
def pbe_potential(rho_total, cell, *, device="cpu"):
    """Discrete variational derivative of PBE, in eV, including ∇· terms.

    rho_total must include the POTCAR partial core. A numerical floor of
    1e-14 electrons/bohr³ is used before evaluating the energy and gradient.
    The cell-volume weight in E_xc cancels in its functional derivative.
    """
    n = torch.as_tensor(np.asarray(rho_total), dtype=torch.float64, device=device)
    n = (n * BOHR_A**3).clamp_min(1e-14).requires_grad_()
    v, = torch.autograd.grad(_pbe_grid(n, cell).sum(), n)
    return v.cpu().numpy() * HARTREE_EV


@lru_cache(maxsize=16)
def _potcar_tables(path, mtime_ns):
    """Short-range ionic term (eV Å³) and NLCC core (e) vs |G| (Å⁻¹)."""
    tables = {}
    for block in _split_potcar_blocks(path):
        z, zval = _potcar_block_z_and_zval(block)
        if z in tables:
            raise ValueError(f"Multiple datasets for Z={z} are ambiguous")
        lines = [s.strip() for s in block]
        local = lines.index("local part")
        gmax = float(lines[local + 1].replace("D", "E"))
        x = np.arange(1000) * (gmax / 1000.)

        def table(start):
            y = np.array(" ".join(lines[start:start+200]).replace("D", "E").split(), float)
            if len(y) != len(x):
                raise ValueError(f"Unsupported POTCAR table for Z={z}")
            return CubicSpline(x, y, bc_type=((1, 0.), "not-a-knot"), extrapolate=False)

        core_key = "core charge-density (partial)"
        core = table(lines.index(core_key) + 1) if core_key in lines else None
        tables[z] = (zval, table(local + 2), core)
    return tables


def ionic_and_core(atoms, shape, potcar):
    """Return periodic local ionic potential in eV and partial core in e/Å³."""
    path = Path(potcar).resolve()
    tables = _potcar_tables(path, path.stat().st_mtime_ns)
    axes, _, g2 = _reciprocal(shape, atoms.cell.array)
    g = np.sqrt(g2)
    g2[0, 0, 0] = np.inf
    vk, ck = (np.zeros(shape, complex) for _ in range(2))
    frac = atoms.get_scaled_positions()
    for z in np.unique(atoms.numbers):
        zval, short_range, core = tables[z]
        positions = frac[atoms.numbers == z]
        phase = np.einsum(
            "ix,iy,iz->xyz",
            *(np.exp(-2j * np.pi * x[:, None] * q) for x, q in zip(positions.T, axes)),
            optimize=False,
        )
        # POTCAR's regular local table approaches +4π e² Zval / G²
        # at large G. Restore the attractive Coulomb pole exactly once.
        vk += phase * np.nan_to_num(short_range(g) - FOUR_PI_E2 * zval / g2)
        if core is not None:
            ck += phase * np.nan_to_num(core(g))
    vk[0, 0, 0] = 0
    for i, size in enumerate(shape):
        if size % 2 == 0:
            for arr in (vk, ck):
                arr.swapaxes(0, i)[size // 2] = 0
    scale = np.prod(shape) / atoms.get_volume()
    return ifftn(vk).real * scale, ifftn(ck).real * scale


def potential_components(rho, atoms, potcar, *, device="cpu"):
    """Return smooth local terms in eV (each zero mean), and total XC input."""
    rho = np.asarray(rho, dtype=np.float64)
    ionic, core = ionic_and_core(atoms, rho.shape, potcar)
    hartree = hartree_potential(rho, atoms.cell.array)
    xc = pbe_potential(rho + core, atoms.cell.array, device=device)
    return {"ionic": ionic, "hartree": hartree, "xc": xc - xc.mean()}, rho + core


def effective_potential(rho, atoms, potcar, *, device="cpu"):
    """Mean-zero V_ion + V_H[rho] + V_PBE[rho + rho_core] in eV."""
    terms, _ = potential_components(rho, atoms, potcar, device=device)
    return sum(terms.values())


def read_grid(path, *, density):
    """Read the first VASP5 scalar grid in float64. LOCPOT has no volume scale."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="latin1") as f:
        atoms, _ = _read_vasp_header_from_stream(f, path)
        line = next(line for line in f if line.strip())
        shape = tuple(map(int, line.split()[:3]))
        raw = _read_chgcar_grid_floats(f, math.prod(shape), path)
    if density:
        raw /= atoms.get_volume()
    return atoms, raw.reshape(shape, order="F")


def read_locpot(path):
    """Read LVTOT LOCPOT in eV, removing only its arbitrary constant shift."""
    _, field = read_grid(path, density=False)
    return field - field.mean()
