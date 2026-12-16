"""Diagonalize the fixed, reconstructed NC Hamiltonian at irreducible 24³ k.

Only equilibrium files are read. There is no charge update. The 12³ states
initialize a block Davidson iteration and independently test its eigenvalues
at coincident k points. The two crystals have inversion about the origin,
so H(k) can be represented by a real symmetric matrix in the PW basis.
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.fft import rfftn, irfftn
from scipy.linalg import block_diag, eigh
import spglib

from check_hamiltonian import BOHR_A, HARTREE_EV, QEWave, NCUPF, local_potential

ROOT = Path(__file__).resolve().parent
MESH = (24, 24, 24)
TOL_EV = 1.e-3
CTX = None


def setup(case):
    folder = ROOT / case / "eq" / "out" / f"{case}.save"
    wave = QEWave(folder)
    pp = {s: NCUPF.read(folder / f"{s}.upf") for s in sorted(set(wave.symbols))}
    raw = local_potential(wave, pp)
    inv = np.roll(raw[::-1, ::-1, ::-1], (1, 1, 1), axis=(0, 1, 2))
    vloc = ((raw + inv)*.5)[:, :, :raw.shape[2]//2+1].copy()
    frac = wave.positions @ np.linalg.inv(wave.cell)
    types = np.unique(wave.symbols, return_inverse=True)[1]+1
    for x, z in zip(frac, types):
        if np.min(np.max(abs((frac[types == z] + x + .5) % 1 - .5), axis=1)) > 1.e-8:
            raise ValueError("An inversion partner is missing")
    mapping, grid = spglib.get_ir_reciprocal_mesh(
        MESH, (wave.cell, frac, types), is_shift=[0, 0, 0], symprec=1.e-6)
    cutoff = wave.ecutrho_Ry/4
    kgmax = np.sqrt(cutoff)/BOHR_A
    tables = {s: p.projector_table(kgmax) for s, p in pp.items()}
    radius = np.ceil(kgmax*np.linalg.norm(wave.cell, axis=1)/(2*np.pi)+.5).astype(int)
    g = np.indices(2*radius+1).reshape(3, -1).T - radius
    lookup = {tuple(key): i for i, key in enumerate(np.rint(wave.kpoints*12).astype(int) % 12)}
    return SimpleNamespace(wave=wave, pp=pp, tables=tables, grid=grid, mapping=mapping,
                           lookup=lookup, g=g, kgmax=kgmax, vloc=vloc,
                           inversion_error=float(abs(raw-inv).max()),
                           reciprocal=2*np.pi*np.linalg.inv(wave.cell).T)


def orthonormalize(x, against=None):
    if against is not None:
        for _ in range(2):
            x = x - (x @ against.T) @ against
    norm, v = eigh(x @ x.T, check_finite=False)
    keep = norm > max(norm[-1]*1.e-11, 1.e-24)
    return (v[:, keep].T @ x)/np.sqrt(norm[keep])[:, None]


def solve(idx):
    ctx = CTX
    wave = ctx.wave
    k = ctx.grid[idx]/MESH
    kg = (ctx.g+k) @ ctx.reciprocal
    keep = np.sum(kg*kg, axis=1) <= ctx.kgmax**2
    kg = kg[keep]
    g = ctx.g[keep]
    kinetic = .5*HARTREE_EV*BOHR_A**2*np.sum(kg*kg, axis=1)
    volume = abs(np.linalg.det(wave.cell))
    blocks = [ctx.pp[s].projectors(kg, r, volume, ctx.tables[s])
              for s, r in zip(wave.symbols, wave.positions)]
    b = np.hstack([block[0] for block in blocks])
    d = block_diag(*(block[1] for block in blocks))
    beta = np.ascontiguousarray(np.hstack([b.real, b.imag]))
    db = block_diag(d, d) @ beta.T
    grid_index = (slice(None), *g.T)
    axes = (1, 2, 3)

    def apply(c):
        grid = np.zeros((len(c), *wave.shape))
        grid[grid_index] = c
        psi = rfftn(grid, axes=axes, overwrite_x=True)
        psi *= ctx.vloc
        vpsi = irfftn(psi, s=wave.shape, axes=axes, overwrite_x=True)
        return c*kinetic + (c @ beta) @ db + vpsi[grid_index]

    # Include independent low-momentum directions so a crossing with an
    # empty state cannot be hidden by the warm start from the coarse mesh.
    coarse = ctx.lookup[tuple(np.rint(k*12).astype(int) % 12)]
    wrap = np.rint(wave.kpoints[coarse] - k).astype(int)
    nb = wave.nb
    prev = np.zeros((nb, *wave.shape), complex)
    prev[(slice(None), *(wave.gvectors[coarse]+wrap).T)] = wave.coefficients(coarse, np.arange(nb))
    seed = prev[grid_index]
    planes = np.zeros((nb+6, len(g)))
    planes[np.arange(len(planes)), np.argsort(kinetic)[:len(planes)]] = 1.
    rng = np.random.default_rng(idx)
    extra_seed = rng.standard_normal((5, len(g))) / (1.+kinetic/20.)**2
    initial = [planes, extra_seed]
    if not ctx.cold:
        initial.extend((seed.real, seed.imag))
    x = orthonormalize(np.vstack(initial))
    hx = apply(x)
    for step in range(1, 101):
        ev, coeff = eigh(hx @ x.T, check_finite=False)
        size = nb+5
        ev = ev[:size]
        vec, hvec = coeff[:, :size].T @ x, coeff[:, :size].T @ hx
        res = hvec-ev[:, None]*vec
        norms = np.linalg.norm(res, axis=1)
        if norms[:nb+1].max() < TOL_EV:
            return int(idx), ev[:nb], float(norms[:nb].max()), step
        if len(x) > 5*nb:
            x, hx = vec, hvec
        active = norms > TOL_EV/3
        z = (kinetic - ev[active, None])/(HARTREE_EV*.5)
        correction = res[active]/(1.+z+np.sqrt(1.+(z-1.)**2))
        extra = orthonormalize(correction, x)
        if not len(extra):
            break
        x = np.vstack([x, extra])
        hx = np.vstack([hx, apply(extra)])
    raise RuntimeError(f"{k}: residuals {norms}")


def run(case, workers, cold):
    global CTX
    CTX = setup(case)
    CTX.cold = cold
    ids = np.unique(CTX.mapping)
    print(case, len(ids), "irreducible points", "inversion error", CTX.inversion_error, flush=True)
    records = {}
    with mp.get_context("fork").Pool(workers) as pool:
        for idx, energies, residual, steps in pool.imap_unordered(solve, ids):
            records[idx] = (energies, residual, steps)
            if len(records) % 50 == 0:
                print(case, len(records), "done", "last steps", steps, flush=True)
    wave = CTX.wave
    energies = np.empty((*MESH, wave.nb))
    energies[tuple(CTX.grid.T)] = np.array([records[i][0] for i in CTX.mapping])
    rows = np.rint(wave.kpoints*24).astype(int)
    difference = energies[tuple(rows.T)] - wave.energies
    active = np.abs(wave.energies-wave.fermi) < 3.
    outside = abs(difference) > .005
    reverse = [CTX.lookup[tuple(-row % 12)] for row in np.rint(wave.kpoints*12).astype(int)]
    pw_reversal = np.abs(wave.energies - wave.energies[reverse])
    all_res = np.array([records[i][1] for i in ids])
    steps = np.array([records[i][2] for i in ids])
    audit = dict(method="Block Davidson, fixed equilibrium NC Hamiltonian",
                 mesh=list(MESH), n_irreducible=len(ids), overlap_count=len(rows),
                 tolerance_eV=TOL_EV, max_residual_eV=float(all_res.max()),
                 max_steps=int(steps.max()), mean_steps=float(steps.mean()),
                 inversion_max_difference_eV=CTX.inversion_error,
                 pw_rms_eV=float(np.sqrt(np.mean(difference**2))),
                 pw_max_abs_eV=float(abs(difference).max()),
                 pw_time_reversal_max_abs_eV=float(pw_reversal.max()),
                 pw_errors_over_5meV=int(outside.sum()),
                 min_energy_above_Fermi_outliers_eV=(
                     float((wave.energies-wave.fermi)[outside].min()) if outside.any() else None),
                 active_window_eV=3., n_active=int(active.sum()),
                 active_max_abs_eV=float(abs(difference[active]).max()),
                 active_rms_eV=float(np.sqrt(np.mean(difference[active]**2))),
                 active_pw_time_reversal_max_eV=float(pw_reversal[active].max()),
                 pw_mean_error_eV=float(difference.mean()),
                 pw_max_abs_per_band_eV=abs(difference).max(axis=0).tolist())
    print(audit, flush=True)
    if not np.isfinite(energies).all() or abs(difference[active]).max() > .005:
        raise ValueError("Active coarse-grid eigenvalues disagree with pw.x")
    if cold:
        np.save(ROOT / f"{case}_cold.npy", energies)
        return
    cold_file = ROOT / f"{case}_cold.npy"
    if cold_file.exists():
        dev = np.abs(np.load(cold_file)-energies)
        audit["cold_start_max_eV"] = float(dev.max())
        audit["cold_start_near_fermi_max_eV"] = float(dev[abs(energies-wave.fermi)<3.].max())
        if audit["cold_start_near_fermi_max_eV"] > 1.e-4:
            raise ValueError("Initialization-dependent eigenvalues")
    np.savez_compressed(ROOT / f"{case}_bands24.npz", energies_eV=energies,
                        ir_indices=CTX.grid[ids], multiplicity=np.unique(CTX.mapping, return_counts=True)[1],
                        max_residual_eV=all_res, steps=steps, mesh=MESH, nelec=wave.nelec)
    (ROOT / f"{case}_bands24.json").write_text(json.dumps(audit, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["mgb2", "h3s"])
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--cold", action="store_true")
    args = parser.parse_args()
    run(args.case, args.workers, args.cold)
