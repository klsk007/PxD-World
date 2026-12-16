"""Read full QE dynamical matrices and verify the Route A direct sums.

The printed frequencies belong to a star, while the eigenvectors differ
at each member of the star. Diagonalize every complex block separately.
The mode phase is exp(2 pi i q.R), with no phase from the basis position.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from ase.io import read
import numpy as np

from compare_realspace_phonons import RY, direct_sums, read_direct


def star_matrices(filename, crystal, mesh):
    """Yield q and raw mass-weighted D(q) in Ry² from a QE *.dynN file."""
    matrix, printed = filename.read_text().split("Diagonalizing the dynamical matrix")
    header, *blocks = matrix.split("Dynamical  Matrix in cartesian axes")
    lines = header.splitlines()
    ntype, nat = map(int, lines[2].split()[:2])
    axes = np.array([row.split() for row in lines[4:7]], float)
    species = lines[7:7 + ntype]
    mass = np.array([float(s.split()[-1]) for s in species])
    sites = np.array([s.split() for s in lines[7 + ntype:7 + ntype + nat]], float)
    types = sites[:, 1].astype(int) - 1
    if [species[t].split("'")[1].strip() for t in types] != crystal.get_chemical_symbols():
        raise ValueError(f"Species mismatch in {filename}")
    if not np.allclose(sites[:, 2:] @ np.linalg.inv(axes), crystal.get_scaled_positions(wrap=False)):
        raise ValueError(f"Different basis representatives in {filename}")
    root = np.sqrt(mass[types]).repeat(3)
    for index, block in enumerate(blocks):
        coord, data = block.split(")", 1)
        scaled = mesh * (axes @ np.fromstring(coord.split("(")[1], sep=" "))
        if not np.allclose(scaled, scaled.round(), atol=1e-6):
            raise ValueError(f"Invalid q point in {filename}")
        key = tuple(scaled.round().astype(int) % mesh)
        lines = iter(data.strip().splitlines())
        dyn = np.empty((nat, 3, nat, 3), complex)
        for a, b in np.ndindex(nat, nat):
            if [int(i) for i in next(lines).split()] != [a + 1, b + 1]:
                raise ValueError(f"Unexpected block in {filename}")
            x = np.array([next(lines).split() for _ in range(3)], float)
            dyn[a, :, b, :] = x[:, ::2] + 1j * x[:, 1::2]
        if not np.allclose(dyn, dyn.conj().transpose(2, 3, 0, 1), atol=2e-8):
            raise ValueError(f"Non-Hermitian matrix in {filename}")
        dyn = dyn.reshape(nat * 3, nat * 3) / np.outer(root, root)
        if index == 0:
            # QE prints physical displacements for this member only.
            # Check the eigen-equation, immune to rotation of degeneracies.
            rows = re.findall(r"^\s*\(\s*([-\d. ]+)\)\s*$", printed, re.MULTILINE)
            vals = np.array([s.split() for s in rows], float)
            v = (vals[:, ::2] + 1j * vals[:, 1::2]).reshape(nat * 3, nat * 3) * root
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            acted = v @ dyn.T
            residual = acted - v * (v.conj() * acted).sum(1, keepdims=True)
            if np.linalg.norm(residual) / np.linalg.norm(dyn) > 1e-5:
                raise ValueError(f"QE printed-mode residual failed in {filename}")
        yield key, (dyn + dyn.conj().T) / 2


def phase_audit(dyn, q, mesh, crystal):
    """Both primitive cells are centrosymmetric. Check the Bloch gauge."""
    tau = crystal.get_scaled_positions(wrap=False)
    # q -> -q is complex conjugation in the lattice gauge.
    minus = np.ravel_multi_index((-np.rint(q * mesh).astype(int) % mesh).T, mesh)
    reciprocity = np.max(abs(dyn[minus] - dyn.conj())) / np.max(abs(dyn))
    # Inversion maps sites onto themselves or interchanges the two B sites.
    # Stripping e^(iq.tau) makes the inversion operation a permutation.
    phase = np.exp(2j * np.pi * q @ tau.T).repeat(3, axis=1)
    atomic = phase[:, :, None].conj() * dyn * phase[:, None, :]
    offsets = tau[:, None, :] + tau[None, :, :]
    inv = np.linalg.norm(offsets - np.round(offsets), axis=2).argmin(1)
    ind = (3 * inv[:, None] + np.arange(3)).ravel()
    inversion = np.max(abs(atomic.conj() - atomic[:, ind][:, :, ind])) / np.max(abs(dyn))
    if max(reciprocity, inversion) > 1e-5:
        raise ValueError(f"Phase mismatch {reciprocity=} {inversion=}")
    return dict(reciprocity_relative=reciprocity, inversion_relative=inversion)


def export(path, tag, out):
    input_path = path / "scf_dense.in"
    crystal = read(input_path, format="espresso-in")
    cards = input_path.read_text().split("ATOMIC_SPECIES")[1].split("CELL_PARAMETERS")[0]
    # ASE may substitute isotope-averaged masses while reading QE input.
    weights = {s: float(m) for s, m, _ in (row.split() for row in cards.strip().splitlines())}
    crystal.set_masses([weights[s] for s in crystal.get_chemical_symbols()])
    widths = [float(line.split()[1]) for line in (path / "lambda").read_text().splitlines()
              if "Broadening" in line]
    shape, energies, couplings, stars, _ = read_direct(
        path, tag, np.zeros((1, 3)), crystal.cell.array, widths
    )
    mesh = np.array(shape)
    dyn = {}
    hashes = {}
    for ir in np.unique(stars):
        filename = path / f"{tag}.dyn{ir}"
        ep = path / "elph_dir" / f"elph.inp_lambda.{ir}"
        for f in filename, ep:
            hashes[f.name] = sha256(f.read_bytes()).hexdigest()
        for key, matrix in star_matrices(filename, crystal, mesh):
            if key in dyn or stars[np.ravel_multi_index(key, mesh)] != ir:
                raise ValueError(f"Star coverage mismatch for {key} in {filename}")
            dyn[key] = matrix
    q = np.array(list(np.ndindex(*mesh))) / mesh
    d = np.stack([dyn[key] for key in np.ndindex(*mesh)])
    eig, u = np.linalg.eigh(d)
    computed = np.sqrt(abs(eig)) * np.sign(eig) * RY * 1000
    # Ignore the three Γ translations in energies and coupling sums.
    # Near zero, precision of the printed force constant is limiting.
    err = np.max(np.abs(energies - computed).ravel()[3:])
    if err > 0.002:
        raise ValueError(f"Frequencies disagree by {err} meV")
    modes = u.swapaxes(1, 2).reshape(len(q), len(crystal) * 3, len(crystal), 3)
    masses = crystal.get_masses()
    np.savez_compressed(out / f"{tag}_dfpt.npz", qpoints=q, energies_meV=energies,
                        eigenvectors=modes, masses=masses, cell=crystal.cell.array,
                        positions=crystal.positions, mesh=mesh)
    # Keep historical reference couplings wholly separate from both prediction arms.
    np.savez_compressed(out / f"{tag}_reference.npz", qpoints=q, sigma_Ry=widths,
                        stars=stars, lambda_qnu=couplings)
    pressure = re.findall(r"total\s+stress.+P=\s*([-\d.]+)", (path / "scf_dense.out").read_text())
    interp = np.loadtxt(path / f"{tag}.freq.gp")[:, 1:]
    qdense = [int(v) for v in re.findall(r"nk\d\s*=\s*(\d+)", (path / "matdyn.in").read_text())]
    refs = [dict(sigma_Ry=w, **direct_sums(energies, lam)) for w, lam in zip(widths, couplings)]
    primary = couplings[widths.index(0.02)]
    iq, im = np.unravel_index(np.argmax(primary.ravel()[3:]) + 3, primary.shape)
    mult = int((stars == stars[iq]).sum())
    report = dict(
        source=path.name, pressure_GPa=float(pressure[-1]) / 10, qe_direct_mesh=shape,
        mu_star=0.1, direct_full=refs, broadening_Ry=0.02,
        reference=refs[widths.index(0.02)], star_checksums=hashes,
        largest_direct_mode=dict(star=int(stars[iq]), multiplicity=mult, rank=int(im + 1),
                                 meV=energies[iq, im], lambda_qnu=primary[iq, im],
                                 contribution=primary[iq, im] * mult / len(q)),
        direct_min_excluding_translations_meV=energies.ravel()[3:].min(),
        raw_gamma_meV=energies[0].tolist(), qe_matdyn_mesh=qdense,
        matdyn_nq_irreducible=len(interp), matdyn_min_cm1=interp.min(),
        matdyn_imaginary_modes=int((interp < -0.001).sum()),
        matdyn_imaginary_qpoints=int((interp < -0.001).any(1).sum()),
        reconstructed_max_energy_error_meV=err, **phase_audit(d, q, mesh, crystal),
    )
    with np.load(out / f"{tag}_ml.npz") as ml:
        for key, a in dict(qpoints=q, cell=crystal.cell.array, positions=crystal.positions,
                           masses=masses, mesh=mesh).items():
            if not np.allclose(ml[key], a, atol=1e-8):
                raise ValueError(f"ML and QE {key} differ: {ml[key]} vs {a}")
        w = ml["energies_meV"]
        v = ml["eigenvectors"].reshape(*w.shape, -1)
        if not np.allclose(v @ v.conj().transpose(0, 2, 1), np.eye(v.shape[-1]), atol=1e-8):
            raise ValueError("Non-orthonormal ML eigenvectors")
        d_ml = v.transpose(0, 2, 1) @ ((w * abs(w))[:, :, None] * v.conj())
        report["ml"] = dict(
            gamma_meV=w[0].tolist(), min_excluding_translations_meV=w.ravel()[3:].min(),
            sorted_mae_excl_translations_meV=abs(w - energies).ravel()[3:].mean(),
            max_force_drift_eV_A=ml["max_force_drift"].item(),
            backbone_sha256=ml["backbone_sha256"].item(),
            **phase_audit(d_ml, q, mesh, crystal),
        )
        if "batch_error_eV_A" in ml:
            report["ml"]["batch_error_eV_A"] = ml["batch_error_eV_A"].item()
    (out / f"{tag}.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(tag, report["reference"], report["ml"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--qe", type=Path, default=Path("../../bench_routeA"))
    ap.add_argument("--out", type=Path, default=Path("."))
    args = ap.parse_args()
    for tag, folder in [("mgb2", "MgB2_dfpt"), ("h3s", "H3S_175GPa_dfpt")]:
        export(args.qe / folder, tag, args.out)
