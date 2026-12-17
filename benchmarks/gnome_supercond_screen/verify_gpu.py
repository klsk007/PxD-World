"""Check the Stage 2 records against the input manifest, saved IFCs and mode ratios.

Run locally with python verify_gpu.py. No model evaluation or DFT is performed.
"""
from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "src"))
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from ase.io import read
from gpu_screen import digest, ws_modes, V22, OMAT_SHA256
from pxd_epc.realspace_phonons import commensurate_modes


def close(actual, expected, atol=1e-9):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=1e-11, equal_nan=False)


def verify(folder, metadata):
    cid = metadata["id"]
    row = json.loads((folder / "result.json").read_text())
    assert row["id"] == cid
    assert row["input_sha256"] == metadata["cif_sha256"] == digest(ROOT / "cifs" / (cid+".cif"))
    assert row["checkpoint_sha256"] == V22 and row["backbone_sha256"] == OMAT_SHA256
    assert row["script_sha256"] == digest(ROOT / "gpu_screen.py")
    assert row["decoder_parameters"] == row["dft_calls"] == 0
    assert row["elapsed_s"] >= sum(row["timings_s"].values()) > 0.
    assert row["status"] in ("stable", "unstable", "unconverged"), row.get("error")
    stable = row["status"] == "stable"
    files = {"relax.log"}
    if row["converged"]:
        files.update(("relaxed.traj", "relaxed.cif", "relaxed.extxyz", "modes.npz"))
    if stable:
        files.add("dense_modes.npz")
    assert files == set(row["files_sha256"])
    for name in files:
        assert digest(folder / name) == row["files_sha256"][name], name
    assert row["target_pressure_GPa"] == 0.
    if row["status"] == "unconverged":
        assert not row["converged"]
        return row
    assert row["converged"] and max(row["fmax_eV_A"], row["filter_fmax_eV_A"]) < .01
    atoms = read(folder / "relaxed.traj")
    assert row["nsites"] == metadata["nsites"] == len(atoms)
    assert Counter(atoms.get_chemical_symbols()) == metadata["composition"]
    close(atoms.get_volume(), row["volume_A3"])
    close(-np.trace(row["stress_GPa"])/3, row["pressure_GPa"])
    cif = read(folder / "relaxed.cif")
    assert cif.get_chemical_symbols() == atoms.get_chemical_symbols()
    close(cif.cell.cellpar(), atoms.cell.cellpar(), 1e-6)
    delta = cif.get_scaled_positions() - atoms.get_scaled_positions()
    close(delta, np.rint(delta), 1e-6)
    with np.load(folder / "modes.npz") as loaded:
        ph = dict(loaded)
    assert row["repeats"] == ph["mesh"].tolist() == [2]*3
    assert row["dense_q_mesh"] == [6]*3 and row["threshold_meV"] == -.5
    close(ph["cell"], atoms.cell.array)
    close(ph["positions"], atoms.positions)
    close(ph["masses"], atoms.get_masses())
    assert ph["forces"].shape == (row["n_displacements"], 8*len(atoms), 3)
    assert np.isfinite(ph["forces"]).all()
    assert row["displacement_A"] == .01
    close(np.linalg.norm(ph["displacements"][:, 1:], axis=1), .01)
    direct = commensurate_modes(ph["phi"], ph["masses"], ph["site"], ph["images"], [2]*3)
    for key in ("qpoints", "energies_meV"):
        close(direct[key], ph[key], 1e-5)
        close(ph[key], row[key])
    energies = ph["energies_meV"]
    assert np.count_nonzero(energies[0] == 0) >= 3
    # Remove exactly three projected translation zeros, retaining every imaginary branch.
    nontrans = np.delete(energies.flatten(), np.flatnonzero(energies[0] == 0)[:3])
    close(nontrans.min(), row["commensurate_min_meV"])
    assert row["commensurate_stable"] == (nontrans.min() >= -.5)
    rebuilt = ws_modes(atoms, ph)
    band = rebuilt["energies_meV"]
    close(band.ravel()[3:].min(), row["min_nontranslation_meV"], 1e-5)
    assert int((band < -.5).sum()) == row["count_below_limit"]
    assert stable == row["dynamically_stable"] == (min(nontrans.min(), band.ravel()[3:].min()) >= -.5)
    if not stable:
        assert "score" not in row
        return row
    with np.load(folder / "dense_modes.npz") as dense:
        for key in ("qpoints", "masses", "cell", "positions", "energies_meV"):
            close(dense[key], rebuilt[key], 1e-5)
        assert list(dense["symbols"]) == atoms.get_chemical_symbols()
        # Check the dynamical matrix, invariant to mode phases or degenerate rotations.
        def dynamical_matrix(modes):
            ew = modes["energies_meV"]
            v = modes["eigenvectors"].reshape(len(ew), ew.shape[1], -1).transpose(0, 2, 1)
            return (v * (ew*abs(ew))[:, None, :]) @ v.conj().transpose(0, 2, 1)
        close(dynamical_matrix(dense), dynamical_matrix(rebuilt), 1e-6)
    diag = row["softening_diagnostics"]
    assert diag["scf_rms"] <= 1e-11 and diag["max_pcg_relative_residual"] < 1e-8
    ratios = np.asarray(row["gamma_softening"], dtype=float)
    pos = energies[0] > 0
    assert pos.sum() == row["n_positive_optical"] > 0
    assert np.isfinite(ratios[pos]).all() and ratios[pos].min() >= 0
    assert np.isnan(ratios[energies[0] == 0]).all()
    mean = ratios[pos].mean()
    omega = np.exp(np.log(energies[0, pos]).mean())
    close([mean, mean, omega, mean * omega],
          [row[k] for k in ("softening_mean", "softening_optical", "omega_opt_meV", "score")])
    return row


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", type=Path, default=ROOT / "gpu")
    ap.add_argument("--ids", nargs="+")
    args = ap.parse_args()
    meta = json.loads((ROOT / "manifest.json").read_text())["selected"]
    selected = {entry["id"]:entry for entry in meta}
    if not args.ids:
        assert {p.parent.name for p in args.gpu.glob("*/result.json")} == set(selected)
    report = Counter()
    for cid in args.ids or sorted(selected):
        try:
            row = verify(args.gpu / cid, selected[cid])
            report[row["status"]] += 1
        except Exception:
            print("Verification failed", cid, flush=True)
            raise
    print(json.dumps(dict(verified=sum(report.values()), status=report), sort_keys=True))


if __name__ == "__main__":
    main()
