"""Combine one equilibrium electronic run with the real-space operators."""
from pathlib import Path
import argparse
import json
import socket

import numpy as np
from scipy.constants import physical_constants

from pxd_epc.realspace_epc import PAWCorrection, Wavecar, spectrum, transition_derivatives
from supercond_vasp import PAWS, primitive, optical, STEP

REPEATS = (2, 2, 2)
RY = physical_constants["Rydberg constant times hc in eV"][0]
SIGMAS = RY * np.array([.005, .010, .015, .020, .025])


def load(case, mode, basis):
    atoms = primitive(case)
    phonons = np.load(f"phonons/{case}.npz")
    np.testing.assert_allclose(atoms.cell, phonons["cell"], atol=1e-7)
    np.testing.assert_allclose(atoms.positions, phonons["positions"], atol=1e-7)
    path = Path(case, "operators", mode)
    folder = Path(case, basis, "eq")
    wave = Wavecar(folder)
    dv = np.load(path / "dv.npy", mmap_mode="r")
    nat = len(atoms)
    with np.load(path / "strength.npz") as data:
        d = [data[f"{mode}_{a}"] for a in range(nat)]
        dd = [np.stack([data[f"d{i}_{a}"] for i in range(nat*3)]) for a in range(nat)]
    # Gauge: the local grid removed the derivative of the scalar potential
    # mean. Subtract its PAW counterpart d(mean V) Q from each dD as well.
    checks = json.loads((path / "checks.json").read_text())["operators"]
    correction = PAWCorrection(wave, atoms, folder / "POTCAR", phonons["qpoints"], REPEATS, d, dd)
    for i in range(3*nat):
        delta = (checks[f"d{i:02}_plus"]["potential_mean_eV"]
                 - checks[f"d{i:02}_minus"]["potential_mean_eV"]) / (2 * STEP)
        for block, q in zip(dd, correction.q):
            block[i] -= delta * q
    return phonons, wave, dv, correction


def audits(case, phonons, wave, dv, correction):
    direction = (optical(case, "plus").positions - primitive(case).positions).ravel() / STEP
    result = {}
    bands = [5, 6] if case == "mgb2" else [1, 2, 3, 4, 5]
    local, full = transition_derivatives(wave, dv, REPEATS, phonons["qpoints"], 0, 0, 0,
                                         bands, bands, correction)
    for label, values in [("local", local), ("paw", full)]:
        matrix = np.einsum("d,dij->ij", direction, values)
        np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-9)
        # Degenerate perturbation theory. H3S triplet and doublet separately.
        blocks = [matrix] if case == "mgb2" else [matrix[:3, :3], matrix[3:, 3:]]
        result[label] = dict(slopes_eV_A=[np.linalg.eigvalsh(x).tolist() for x in blocks],
                             linear_gaps_meV=[float(1e3*STEP*np.ptp(np.linalg.eigvalsh(x))) for x in blocks],
                             matrix_abs_eV_A=np.abs(matrix).tolist())
    if case == "h3s":
        iq, band, nu = 4, 4, 11
        ik, jk = wave.nk // 4, 3 * wave.nk // 4
        np.testing.assert_allclose(wave.kpoints[[ik, jk]], [[.25, 0, 0], [.75, 0, 0]])
        u = phonons["eigenvectors"][iq, nu] / np.sqrt(phonons["masses"][:, None])
        u = np.real_if_close(u / np.linalg.norm(u))
        pair = transition_derivatives(wave, dv, REPEATS, phonons["qpoints"], iq,
                                      ik, jk, [band], [band], correction)
        result["folded"] = dict(iq=iq, ik=ik, jk=jk, band=band, mode=nu,
                                displacement=u.tolist(),
                                **{label: float(abs(u.ravel() @ x[:, 0, 0]))
                                   for label, x in zip(("local_eV_A", "paw_eV_A"), pair)})
    return result


def run(case, mode, basis):
    phonons, wave, dv, correction = load(case, mode, basis)
    prefix = Path(case, f"{mode}_{basis}")
    check = audits(case, phonons, wave, dv, correction)
    print("Controls", check)
    result = spectrum(wave, dv, REPEATS, phonons, SIGMAS, correction=correction,
                      device="cuda" if wave.nk > 4096 else None,
                      save_g=prefix.with_suffix(".npz"))
    result.update(density=mode, wavefunctions=basis, optical=check)
    for row in result["results"]:
        print(row["sigma_eV"], row["lambda_epc"], row["omega_log_K"], row["tc_allen_dynes_K"])
    prefix.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=PAWS)
    parser.add_argument("mode", choices=["converged", "frozen_trial"])
    parser.add_argument("basis", nargs="*")
    args = parser.parse_args()
    if socket.gethostname().startswith("login"):
        raise SystemExit("Use jsub")
    for basis in args.basis or (args.mode, "scf"):
        run(args.case, args.mode, basis)
