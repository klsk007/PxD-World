"""Reciprocal-space PAW projectors for scalar standard VASP, LREAL=.FALSE.

The angular factors are orthonormal real harmonics, ordered as in PROCAR.
Only the s/p/d channels needed here are implemented. Radial projectors use
the default four-point polynomial interpolation (NLSPLINE=.FALSE.).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .vasp_io import _potcar_block_z_and_zval, _split_potcar_blocks


@dataclass(frozen=True)
class PAWChannels:
    angular: np.ndarray
    spacing: float
    radial: np.ndarray
    overlap: np.ndarray


def _channels(block):
    lines = [line.strip() for line in block]
    start = lines.index("Non local Part")
    spacing = float(lines[start - 1].split()[0]) / 100
    angular, radial = [], []
    for i, line in enumerate(lines):
        if line == "Non local Part":
            ell, count = map(int, lines[i + 1].split()[:2])
            angular.extend([ell] * count)
        elif line == "Reciprocal Space Part":
            end = lines.index("Real Space Part", i + 1)
            radial.append(_numbers(lines[i + 1:end]))
    ell = np.asarray(angular)
    tab = np.asarray(radial)
    if tab.shape != (len(ell), 100) or not np.isin(ell, [0, 1, 2]).all():
        raise ValueError("Expected 100 reciprocal samples for each s, p or d channel")
    start = next(i for i, line in enumerate(lines) if line.startswith("augmentation charges"))
    stop = next(i for i in range(start + 1, len(lines)) if "in atom" in lines[i])
    q = _numbers(lines[start + 1:stop]).reshape(len(ell), len(ell))
    if not np.allclose(q, q.T):
        raise ValueError("PAW overlap integrals are not symmetric")
    slots = [(i, degree, m) for i, degree in enumerate(ell) for m in range(-degree, degree + 1)]
    ids, ls, ms = np.array(slots).T
    keep = (ls[:, None] == ls) & (ms[:, None] == ms)
    overlap = q[np.ix_(ids, ids)] * keep
    return PAWChannels(ell, spacing, tab, overlap)


def _numbers(lines):
    return np.asarray(" ".join(lines).upper().replace("D", "E").split(), float)


@lru_cache(maxsize=8)
def _read(path, size, mtime_ns):
    channels = {}
    for block in _split_potcar_blocks(path):
        z, _ = _potcar_block_z_and_zval(block)
        if z in channels:
            raise ValueError("Expected one PAW block per element")
        channels[z] = _channels(block)
    return channels


def _harmonics(unit):
    x, y, z = unit.T
    s = np.ones((len(x), 1)) / np.sqrt(4 * np.pi)
    p = np.column_stack([y, z, x]) * np.sqrt(3 / (4 * np.pi))
    d = np.column_stack([x * y, y * z, (2*z*z - x*x - y*y) / np.sqrt(12),
                         x * z, (x*x - y*y) / 2]) * np.sqrt(15 / (4 * np.pi))
    return s, p, d


def _interpolate(channels, norm):
    u = norm / channels.spacing
    j = np.floor(u).astype(int)
    if np.any(j > 97):
        raise ValueError("Plane-wave cutoff exceeds the PAW projector interpolation range")
    x = u - j
    weights = np.array([
        -x * (x - 1) * (x - 2) / 6, (x + 1) * (x - 1) * (x - 2) / 2,
        -(x + 1) * x * (x - 2) / 2, (x + 1) * x * (x - 1) / 6,
    ])
    # Reflect the first sample about q=0 according to angular parity.
    table = np.column_stack([(-1)**channels.angular * channels.radial[:, 1], channels.radial])
    return sum(weights[i] * table[:, j + i] for i in range(4))


def projectors(wave, ik, atoms, potcar):
    """Return (P_Gi, Q_ij) per atom, so S=I+sum_a P_a Q_a P_a†.

    P_Gi=<k+G|p_i> contains (-i)^l exp(-i(k+G)·R_a)/sqrt(volume).
    Use unwrapped Cartesian positions in Å for R_a. POTCAR radial channels
    are outermost, followed by m from -l to +l for each channel.
    """
    path = Path(potcar).resolve()
    stat = path.stat()
    channels = _read(path, stat.st_size, stat.st_mtime_ns)
    if not np.allclose(wave.cell, atoms.cell.array, atol=1e-7, rtol=0):
        raise ValueError("Mismatched WAVECAR and projector cells")
    kg = (wave.kpoints[ik] + wave.gvectors[ik]) @ (2 * np.pi * np.linalg.inv(wave.cell).T)
    norm = np.linalg.norm(kg, axis=1)
    unit = kg / np.where(norm > 0, norm, 1.)[:, None]
    angular = _harmonics(unit)
    bare = {}
    for z, ch in channels.items():
        radial = _interpolate(ch, norm)
        bare[z] = np.concatenate([
            (-1j)**int(ell) * angular[ell] * row[:, None]
            for ell, row in zip(ch.angular, radial)
        ], axis=1) / np.sqrt(atoms.get_volume())
    return [(bare[z] * np.exp(-1j * (kg @ r))[:, None], channels[z].overlap)
            for z, r in zip(atoms.numbers, atoms.positions)]
