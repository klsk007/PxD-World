"""Offline 6³/12³ stability check with fixed force constants.

Run from any directory with Python, NumPy and SciPy. Optionally specify
individual formulas on the command line. This samples the *same* force
constants more finely, so it cannot test convergence in supercell size.
"""
import argparse
import hashlib
from itertools import product
import json
import os
from pathlib import Path
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.constants import atomic_mass, electron_volt, hbar

ROOT = Path(__file__).resolve().parent
FACTOR = hbar * 1e3 / electron_volt * np.sqrt(electron_volt / atomic_mass / 1e-20)
LIMIT = -.5


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fourier_table(modes):
    """Average over origins first, then enumerate each shortest image directly."""
    rep, site, images = (modes[k] for k in ("mesh", "site", "images"))
    mass, pos, cell = (modes[k] for k in ("masses", "positions", "cell"))
    phi = modes["phi"]
    n, nc = len(mass), int(rep.prod())
    if (len(site) != n*nc or len(np.unique(np.c_[site, images % rep], axis=0)) != n*nc
            or phi.shape != (3*n*nc, 3*n*nc) or min(mass) <= 0):
        raise ValueError("Inconsistent supercell mapping or force constants")
    # Orthogonally project translations out of the mass-weighted Hessian.
    # Apply the low-rank projector separately on the left and right.
    scale = np.sqrt(mass[site].repeat(3))
    h = .5 * (phi + phi.T) / scale[:, None] / scale[None, :]
    rigid = np.kron(np.sqrt(mass[site, None] / (mass.sum()*nc)), np.eye(3))
    h -= rigid @ (rigid.T @ h)
    h -= (h @ rigid) @ rigid.T
    blocks = h.reshape(n*nc, 3, n*nc, 3).transpose(0, 2, 1, 3)
    # H_ab(R) averages all origin choices for each relative shift mod rep.
    offsets = (images[None] - images[:, None]) % rep
    index = np.ravel_multi_index(offsets.transpose(2, 0, 1), rep)
    avg = np.zeros((nc, n, n, 3, 3))
    np.add.at(avg, (index, site[:, None], site[None]), blocks / nc)
    r, i, j = np.indices((nc, n, n)).reshape(3, -1)
    shifts = np.array(list(np.ndindex(*rep)))[r]
    sc = rep[:, None] * cell
    inv = np.linalg.inv(sc)
    distances = pos[j] - pos[i] + shifts @ cell
    nearest = np.rint(distances @ inv).astype(int)
    residual = distances - nearest @ sc
    # A candidate distance bounded by |residual| + tol implies these
    # coordinate bounds in the reciprocal basis, including all tied images.
    tol = 1e-6
    radius = np.linalg.norm(residual, axis=1).max() + tol
    bounds = np.floor(.5 + radius*np.linalg.norm(inv, axis=0)).astype(int)
    offsets = np.array(list(product(*(range(-b, b+1) for b in bounds))))
    candidates = offsets @ sc
    vectors, rows, weights = [], [], []
    for start in range(0, len(i), 256):
        sub = residual[start:start+256]
        dist = np.linalg.norm(sub[:, None] - candidates, axis=2)
        tied = dist <= dist.min(axis=1, keepdims=True) + tol
        ids, off = np.nonzero(tied)
        weights.append(1. / tied.sum(axis=1)[ids])
        ids += start
        rows.append(ids)
        vectors.append(shifts[ids] - (nearest[ids] + offsets[off])*rep)
    ids = np.concatenate(rows)
    translations, inverse = np.unique(np.vstack(vectors), axis=0, return_inverse=True)
    table = np.zeros((len(translations), n, 3, n, 3))
    np.add.at(table, (inverse.ravel(), i[ids], slice(None), j[ids]),
              avg[r[ids], i[ids], j[ids]] * np.concatenate(weights)[:, None, None])
    return translations, table.reshape(len(translations), -1)


def interpolate(modes, size=12):
    mass = modes["masses"]
    nm = 3*len(mass)
    vectors, table = fourier_table(modes)
    q = np.array(list(np.ndindex(size, size, size))) / size
    w2 = np.empty((len(q), nm))
    for start in range(0, len(q), 64):
        sl = slice(start, start+64)
        phase = np.exp(2j*np.pi * (q[sl] @ vectors.T))
        dyn = (phase @ table).reshape(-1, nm, nm)
        np.testing.assert_allclose(dyn, dyn.conj().transpose(0, 2, 1), atol=1e-9, rtol=0)
        dyn = .5*(dyn + dyn.conj().transpose(0, 2, 1))
        w2[sl] = np.linalg.eigvalsh(dyn)
        if start == 0:
            # Exclude exactly the rigid subspace at Gamma. Soft optical
            # modes remain even when their frequencies are negative or zero.
            rigid = np.kron(np.sqrt(mass[:, None] / mass.sum()), np.eye(3))
            np.testing.assert_allclose(dyn[0] @ rigid, 0., atol=1e-9)
            orth = np.linalg.qr(rigid, mode="complete")[0][:, 3:]
            w2[0, :3] = 0.
            w2[0, 3:] = np.linalg.eigvalsh(orth.T @ dyn[0] @ orth)
    w2[np.abs(w2) < 1e-12] = 0.
    energies = np.sign(w2)*np.sqrt(np.abs(w2))*FACTOR
    if not np.isfinite(energies).all():
        raise ValueError("Nonfinite energies")
    reverse = np.ravel_multi_index(np.rint(-q*size).astype(int).T, (size,)*3, mode="wrap")
    np.testing.assert_allclose(energies[reverse], energies, atol=1e-5, rtol=0)
    return q, energies


def subset(q, energies):
    iq, band = np.unravel_index(3 + np.argmin(energies.ravel()[3:]), energies.shape)
    value = float(energies[iq, band])
    return dict(min_nontranslation_meV=value, min_q=q[iq].tolist(), min_branch_1based=int(band)+1,
                count_negative=int((energies < 0).sum()), count_below_limit=int((energies < LIMIT).sum()),
                dynamically_stable=value >= LIMIT)


def check(folder):
    start = perf_counter()
    record = json.loads((folder/"result.json").read_text(encoding="utf8"))
    hashes = {key: digest(folder/key) for key in ("modes.npz", "stability.npz", "result.json")}
    for key in ("modes.npz", "stability.npz"):
        if hashes[key] != record["files_sha256"][key]:
            raise ValueError(f"Checksum mismatch for {folder/key}")
    with np.load(folder/"modes.npz") as inp:
        modes = {k: inp[k] for k in ("masses", "positions", "cell", "phi", "mesh", "site",
                                     "images", "energies_meV", "qpoints")}
    q, energies = interpolate(modes)

    def compare(points, reference, sort=False):
        idx = np.ravel_multi_index(np.rint(points*12).astype(int).T, (12,)*3)
        np.testing.assert_allclose(q[idx], points, atol=1e-12, rtol=0)
        values = energies[idx]
        if sort:
            values = np.sort(values, axis=1)
        np.testing.assert_allclose(values, reference, atol=1e-5, rtol=0)
        np.testing.assert_array_equal(np.sign(values), np.sign(reference))
        np.testing.assert_array_equal(values < LIMIT, reference < LIMIT)
        return float(np.max(np.abs(values-reference)))

    coarse = compare(modes["qpoints"], modes["energies_meV"], sort=True)
    with np.load(folder/"stability.npz") as saved:
        np.testing.assert_allclose(saved["qpoints"], np.array(list(np.ndindex(6, 6, 6)))/6,
                                   atol=1e-12, rtol=0)
        screen = compare(saved["qpoints"], saved["energies_meV"])
    mask = np.all(np.abs(q*6 - np.rint(q*6)) < 1e-10, axis=1)
    small, fine = subset(q[mask], energies[mask]), subset(q, energies)
    np.testing.assert_allclose(small["min_nontranslation_meV"], record["min_nontranslation_meV"],
                               atol=1e-5, rtol=0)
    if (small["dynamically_stable"] != record["dynamically_stable"]
            or small["count_below_limit"] != record["count_below_limit"]):
        raise ValueError(f"Inconsistent GPU screen for {folder.name}")
    return dict(id=folder.name, files_sha256=hashes, commensurate_max_error_meV=coarse,
                stability_max_error_meV=screen, signs_verified=True,
                meshes={"6x6x6": small, "12x12x12": fine},
                classification_changed=small["dynamically_stable"] != fine["dynamically_stable"],
                elapsed_s=perf_counter()-start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="*")
    parser.add_argument("--output", type=Path, default=ROOT/"q_check.json")
    parser.add_argument("--longer", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((ROOT/"manifest.json").read_text(encoding="utf8"))
    source = ROOT/("ifc_222" if args.longer else "gpu")
    tags = args.tags or [k for k,v in manifest.items() if not args.longer or v["formula_units"]==2]
    if args.longer and args.output == ROOT/"q_check.json":
        args.output = ROOT/"q_check_222.json"
    if not set(tags) <= manifest.keys():
        parser.error("Unknown tag")
    report = dict(script_sha256=digest(Path(__file__)), threshold_meV=LIMIT,
                  method="Same IFC, origin-averaged shortest images, translations excluded at Gamma",
                  candidates={})
    for tag in tags:
        row = check(source/tag)
        report["candidates"][tag] = row
        print(tag, row["meshes"], flush=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, allow_nan=False, indent=2)+"\n", encoding="utf8")
    tmp.replace(args.output)
