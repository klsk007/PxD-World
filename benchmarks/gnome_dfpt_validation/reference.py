"""Extract the published 6³ PxD predictions and resample OMat24 IFCs on 12³.

Run python -B reference.py from the validation directory. Only reference.json
is written. Preserve the archived geometry, band and stick precision.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

from ase.io import read
import numpy as np
from scipy.constants import electron_volt, k as boltzmann
from scipy.special import erfc
import spglib


HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "gnome_supercond_screen"
DOPED = HERE.parent / "gnome_vhs_doping"
CASES = {"LiZrH6Ru": "0f97a7734c", "NaZrH6Ru": "1681f14701", "MgZrH6Ru": "MgZrH6Ru"}
K_PER_MEV = electron_volt / (1000 * boltzmann)
BANDS = [0, 30, 100, np.inf]


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def checked_paths(root, names):
    manifest = root / "SHA256SUMS"
    entries = [line.split(maxsplit=1) for line in manifest.read_text("utf-8").splitlines() if line.strip()]
    known = {name: value for value, name in entries}
    hashes = {name: digest(root / name) for name in names}
    for name, value in hashes.items():
        if value != known[name]:
            raise ValueError(f"Archive hash mismatch for {root/name}")
    return {f"{root.name}/{k}": v for k, v in dict(hashes, SHA256SUMS=digest(manifest)).items()}


def load(file):
    return json.loads(file.read_text(encoding="utf-8"))


def geometry(cif, modes, relax):
    atoms = read(cif)
    symbols = atoms.get_chemical_symbols()
    if symbols != modes["symbols"].tolist() or len(symbols) != 9:
        raise ValueError("Primitive site mismatch")
    np.testing.assert_allclose(atoms.get_volume(), relax["volume_A3"], atol=1e-9, rtol=0)
    np.testing.assert_allclose(atoms.cell @ atoms.cell.T, modes["cell"] @ modes["cell"].T, atol=1e-9, rtol=0)
    delta = atoms.get_scaled_positions() - modes["positions"] @ np.linalg.inv(modes["cell"])
    np.testing.assert_allclose(delta - np.rint(delta), 0, atol=1e-9)
    ru_h = atoms.get_distances(symbols.index("Ru"), np.flatnonzero(atoms.numbers == 1), mic=True)
    group = {}
    for tol in (0.01, 0.001, 0.00001):
        data = spglib.get_symmetry_dataset((atoms.cell, atoms.get_scaled_positions(), atoms.numbers),
                                           symprec=tol)
        group[str(tol)] = {"number": int(data.number), "symbol": data.international}
    volume = atoms.get_volume()
    return dict(a_A=(4 * volume)**(1 / 3), volume_A3=volume, ru_h_A=ru_h.mean(),
                ru_h_all_A=ru_h.tolist(), cell_parameters_A_deg=atoms.cell.cellpar().tolist(),
                symmetry_by_tolerance_A=group, omat_pressure_GPa=relax["pressure_GPa"],
                omat_fmax_eV_A=relax["fmax_eV_A"])


def stability(check, modes, sticks):
    # The original parent study stopped at 6³. Apply the archived doped-study
    # interpolation routine uniformly to the three original 2³ Hessians.
    q, energies = check["interpolate"](modes, size=12)
    errors = {}
    for tag, points, reference in (
        ("commensurate", modes["qpoints"], modes["energies_meV"]),
        ("dense", sticks["qpoints"], sticks["frequencies_meV"]),
    ):
        indices = np.ravel_multi_index(np.rint(np.array(points).T * 12).astype(int), (12,) * 3)
        np.testing.assert_allclose(q[indices], points, atol=1e-11, rtol=0)
        errors[tag] = float(np.max(np.abs(energies[indices] - reference)))
        np.testing.assert_allclose(energies[indices], reference, rtol=0, atol=1e-6)
    fine = check["subset"](q, energies)
    small = check["subset"](np.asarray(sticks["qpoints"]), np.asarray(sticks["frequencies_meV"]))
    edges = np.arange(-1, 2501) / 10 + 0.05
    count, _ = np.histogram(energies, bins=edges)
    if count.sum() != energies.size:
        raise ValueError("Increase phonon histogram range")
    dos = dict(energy_meV=(np.arange(len(count)) / 10).tolist(),
               states_per_meV=(10 * count / len(q)).tolist())
    return dict(min_12_meV=fine["min_nontranslation_meV"], min_6_meV=small["min_nontranslation_meV"],
                stability_12=fine, stability_6=small, max_replay_errors_meV=errors, dos_12=dos)


def replay(row, sticks, frequencies, bands, nelec):
    """Check the neutral Gaussian DOS and full Allen–Dynes moments independently."""
    sigma = row["sigma_eV"]
    delta = (bands - row["gaussian_fermi_eV"]) / sigma
    np.testing.assert_allclose(erfc(delta).sum() / len(bands), nelec, rtol=0, atol=1e-8)
    dos = 2 * np.exp(-delta**2).sum() / (len(bands) * sigma * np.sqrt(np.pi))
    np.testing.assert_allclose(dos, 2 * row["dos_per_spin_eV"], atol=1e-8, rtol=0)
    areas = np.asarray(sticks["alpha2F_weights_meV_qnu"])
    if row["sigma_mRy"] != sticks["sigma_mRy"] or np.any(areas < 0) or np.any(areas[frequencies <= 0.1]):
        raise ValueError("Unexpected spectrum or translation weight")
    keep = frequencies > 0.1
    w = frequencies[keep]
    contrib = 2 * areas[keep] / w
    lam = np.sum(contrib)
    wlog = np.exp(np.sum(contrib * np.log(w)) / lam)
    rms = np.sqrt(np.sum(contrib * w**2) / lam)
    mu = 0.10
    ratio = rms / wlog
    f1 = (1 + (lam / (2.46 * (1 + 3.8 * mu)))**1.5)**(1 / 3)
    f2 = 1 + (ratio - 1) * lam**2 / (lam**2 + (1.82 * (1 + 6.3 * mu) * ratio)**2)
    tc = f1 * f2 * wlog * K_PER_MEV / 1.2 * np.exp(-1.04 * (1 + lam) / (lam - mu * (1 + 0.62 * lam)))
    for key, value in dict(lambda_epc=lam, omega_log_K=wlog * K_PER_MEV, omega_2_meV=rms,
                           f1=f1, f2=f2, tc_allen_dynes_K=tc).items():
        np.testing.assert_allclose(value, row[key], rtol=1e-8, atol=0)
    partial = np.histogram(w, BANDS, weights=contrib)[0]
    np.testing.assert_allclose(partial.sum(), lam, rtol=1e-12)
    return dict(row, N_EF_both_eV=2 * row["dos_per_spin_eV"], omega_2_K=row["omega_2_meV"] * K_PER_MEV,
                lambda_by_band=partial.tolist(), lambda_fraction_by_band=(partial / lam).tolist(),
                alpha2F_weights_meV=areas.tolist())


def extract(formula, key, check):
    root = DOPED if key == formula else PARENT
    cif = f"doped_cifs/{formula}.cif" if root == DOPED else f"top_cifs/{formula}_{key}.cif"
    dense, gpu, qe = (root / part / key for part in ("dense", "gpu", "qe"))
    hashes = checked_paths(root, [cif, f"gpu/{key}/modes.npz", f"gpu/{key}/result.json",
                                  f"dense/{key}/result.json", f"dense/{key}/spectra.json",
                                  f"qe/{key}/result.json", f"qe/{key}/bands.npz"])
    result, relax, electronic = (load(path / "result.json") for path in (dense, gpu, qe))
    upfs = result["upf_sha256"]
    for symbol, expected in upfs.items():
        file = f"pseudo/{symbol}.upf"
        for folder in {root, PARENT}:
            hashes.update(checked_paths(folder, [file]))
            if hashes[f"{folder.name}/{file}"] != expected or electronic["input"]["pseudo"][symbol]["sha256"] != expected:
                raise ValueError(f"UPF mismatch for {formula}, {symbol}")
    if (result["spectra_sha256"] != digest(dense / "spectra.json") or
            relax["files_sha256"]["relaxed.cif"] != digest(root / cif) or
            relax["files_sha256"]["modes.npz"] != digest(gpu / "modes.npz") or
            result["checkpoint_sha256"] != relax["checkpoint_sha256"]):
        raise ValueError(f"Provenance mismatch for {formula}")
    if not (result["mu_star"] == 0.10 and result["kmesh"] == result["qmesh"] == [6]*3 and
            result["supercell"] == [2]*3 and result["sigma_mRy"] == [15, 20, 25] and
            result["omitted_nontranslations"] == 0 and electronic["converged"] and relax["converged"]):
        raise ValueError("Unexpected PxD protocol")
    sticks = load(dense / "spectra.json")
    with np.load(gpu / "modes.npz") as modes:
        geom = geometry(root / cif, modes, relax)
        phonons = stability(check, modes, sticks)
    np.testing.assert_allclose(phonons["min_6_meV"], result["min_nontranslational_meV"], atol=1e-8)
    frequencies = np.asarray(sticks["frequencies_meV"])
    with np.load(qe / "bands.npz") as scf:
        bands = scf["energies_eV"]
    rows = {str(row["sigma_mRy"]): replay(row, s, frequencies, bands, electronic["input"]["nelec"])
            for row, s in zip(result["results"], sticks["results"], strict=True)}
    return dict(source_id=key, source_files_sha256=hashes, upf_sha256=upfs,
                checkpoint_sha256=result["checkpoint_sha256"], omat_backbone_sha256=relax["backbone_sha256"],
                old_qe_pressure_GPa=electronic["pressure_GPa"], old_qe_fmax_eV_A=electronic["fmax_eV_A"],
                qpoints=sticks["qpoints"], frequencies_meV=sticks["frequencies_meV"], results=rows,
                **geom, **phonons)


def main():
    script = "check_q.py"
    checked = checked_paths(DOPED, [script])
    check = runpy.run_path(str(DOPED / script))
    summary = dict(
        source="PxD-World v2.2 at OMat24-relaxed geometry, one formula unit per primitive cell",
        mu_star=0.1, kmesh=[6]*3, qmesh_epc=[6]*3, supercell=[2]*3,
        stability="12³ unshifted q mesh, shortest-image interpolation of original IFCs. "
                  "Mass-weighted translation projection, excluding only the three Gamma translations. "
                  "Rechecked against 2³ and 6³ frequencies. Reciprocal coordinates refer to each original primitive basis.",
        stability_code_sha256=checked, dos_12="0.1 meV bins including translations, integrated weight 27",
        geometry="a_A = (4 V_primitive)^(1/3). ru_h_A averages the six minimum-image distances in the raw CIF.",
        N_EF_both_eV="States/eV/f.u., both spins. Neutral Gaussian EF at each width from archived QE SCF bands.",
        sigma_definition="exp(-(E/sigma)^2)/(sqrt(pi)*sigma), sigma in mRy for results keys",
        alpha2F_weights_meV="Stick areas in meV, including 1/216. Axes [q][mode] match frequencies_meV. "
                             "Lambda sums twice the area divided by energy above 0.1 meV, without plot broadening.",
        omega_2_K="Root mean square frequency in kelvin using partial lambda weights",
        lambda_by_band="Unbroadened partial lambda in [0,30), [30,100), [100,infinity) meV",
        materials={formula: extract(formula, key, check) for formula, key in CASES.items()})
    (HERE / "reference.json").write_text(json.dumps(summary, allow_nan=False, separators=(",", ":")) + "\n",
                                         encoding="utf-8", newline="\n")
    for formula, record in summary["materials"].items():
        print(formula, record["a_A"], record["ru_h_A"], record["min_12_meV"],
              record["results"]["20"]["lambda_by_band"])


if __name__ == "__main__":
    main()
