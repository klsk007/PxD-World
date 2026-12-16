"""Reconstruct (H_KS - epsilon) psi using only equilibrium QE save files.

No gauge shift is fitted. Compare the residual before and after including
the independently assembled Kleinman-Bylander operator in the same PW basis.
"""
import json
from pathlib import Path

import numpy as np
from scipy.fft import fftn, ifftn

from pxd_epc.realspace_epc import NCUPF
from pxd_epc.realspace_qe import QEWave
from pxd_epc.realspace_potential import BOHR_A, HARTREE_EV, hartree_potential, pbe_potential


def local_potential(wave, upfs):
    rho = wave.density()
    reciprocal = 2*np.pi * np.linalg.inv(wave.cell).T
    axes = [np.rint(np.fft.fftfreq(n) * n) for n in wave.shape]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1) @ reciprocal
    gnorm = np.linalg.norm(g, axis=-1)
    mask = (gnorm*BOHR_A)**2 <= wave.ecutrho_Ry
    volume = abs(np.linalg.det(wave.cell))
    v_ion = np.zeros(wave.shape, complex)
    n_core = np.zeros_like(v_ion)
    for sym, pp in upfs.items():
        local, _, core = pp.form_factors(gnorm[mask])
        # At G=0 the finite part of -8πZ exp(-G²/4)/G² in Ry is +2πZ.
        local[gnorm[mask] == 0] += np.pi * pp.zval * BOHR_A**3 * HARTREE_EV
        positions = wave.positions[np.array(wave.symbols) == sym]
        phase = np.exp(-1j * (g[mask] @ positions.T)).sum(axis=1) / volume
        v_ion[mask] += local * phase
        n_core[mask] += core * phase
    n_xc = rho + ifftn(n_core, norm="forward").real
    ionic = ifftn(v_ion, norm="forward").real
    return ionic + hartree_potential(rho, wave.cell) + pbe_potential(n_xc, wave.cell)


def check(folder):
    wave = QEWave(folder)
    upfs = {s: NCUPF.read(folder / f"{s}.upf") for s in sorted(set(wave.symbols))}
    vloc = local_potential(wave, upfs)
    reciprocal = 2*np.pi * np.linalg.inv(wave.cell).T
    volume = abs(np.linalg.det(wave.cell))
    tables = {s: pp.projector_table(np.sqrt(wave.ecutrho_Ry)/2/BOHR_A) for s, pp in upfs.items()}
    records = []
    # Include Gamma, both folded-control k points and a generic k.
    for k in ([0, 0, 0], [.25, 0, 0], [-.25, 0, 0], [1/6, -1/4, 1/3]):
        dist = np.max(np.abs((wave.kpoints - k + .5) % 1 - .5), axis=1)
        ik, = np.flatnonzero(dist < 1e-8)
        gv = wave.gvectors[ik]
        kg = (gv + wave.kpoints[ik]) @ reciprocal
        kinetic = .5 * HARTREE_EV * np.sum((kg*BOHR_A)**2, axis=1)
        c = wave.coefficients(ik, np.arange(wave.nb))
        index = (slice(None), *gv.T)
        grid = np.zeros((wave.nb, *wave.shape), complex)
        grid[index] = c
        axes = (1, 2, 3)
        vpsi = fftn(vloc * ifftn(grid, axes=axes), axes=axes)[index]
        local_residual = (kinetic - wave.energies[ik, :, None]) * c + vpsi
        residual = local_residual.copy()
        for s, position in zip(wave.symbols, wave.positions):
            b, d = upfs[s].projectors(kg, position, volume, tables[s])
            residual += ((c @ b.conj()) @ d.T) @ b.T
        norms = np.linalg.norm(residual, axis=1)
        records.append(dict(k=k, index_zero_based=int(ik), full_residual_eV=norms.tolist(),
                            no_kb_residual_eV=np.linalg.norm(local_residual, axis=1).tolist(),
                            energy_error_eV=np.sum(residual*c.conj(), axis=1).real.tolist()))
    def rms(key):
        return float(np.sqrt(np.mean(np.square([r[key] for r in records]))))
    return dict(nk=wave.nk, nbnd=wave.nb, orthogonality_max_abs=wave.norm_error,
                full_rms_eV=rms("full_residual_eV"), no_kb_rms_eV=rms("no_kb_residual_eV"),
                eigenvalue_rms_eV=rms("energy_error_eV"), samples=records)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    data = {}
    for name in ["mgb2", "h3s"]:
        data[name] = check(root / name / "eq" / "out" / f"{name}.save")
        print(name, {key: v for key, v in data[name].items() if key != "samples"}, flush=True)
    (root / "hamiltonian.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
