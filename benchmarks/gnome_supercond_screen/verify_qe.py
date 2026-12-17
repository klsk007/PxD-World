"""Recheck the SCF log and DOS from downloaded band tables, entirely offline."""
import argparse
import json
from pathlib import Path
import re

from ase.io import read
import numpy as np
from scipy.constants import physical_constants
from scipy.special import erfc

from qe_scf import digest

RY = physical_constants["Rydberg constant times hc in eV"][0]


def verify(root, tag):
    case = root / "qe" / tag
    out = json.loads((case / "result.json").read_text())
    inp = json.loads((case / "input.json").read_text())
    geom = root / "gpu" / tag / "relaxed.traj"
    gpu = json.loads((geom.parent / "result.json").read_text())
    if not (out["id"] == inp["id"] == gpu["id"] == tag
            and inp == out["input"] and gpu["status"] == "stable"
            and inp["structure_sha256"] == gpu["files_sha256"][geom.name] == digest(geom)
            and inp["scf_in_sha256"] == digest(case / "scf.in")
            and out["equilibrium_scf_runs"] == 1 and out["displaced_dft_probes"] == 0
            and out["converged"]):
        raise ValueError(f"SCF provenance failure {tag}")
    for s, info in inp["pseudo"].items():
        if digest(root / "pseudo" / f"{s}.upf") != info["sha256"]:
            raise ValueError(f"UPF mismatch {s}")
    for name, expected in out["sha256"].items():
        path = case / name
        if name in ("data-file-schema.xml", "charge-density.hdf5") and not path.exists():
            path = case / "out" / "eq.save" / name
            if not path.exists():
                continue  # Large QE save retained on the cluster.
        if digest(path) != expected:
            raise ValueError(f"Checksum mismatch {path}")
    relaxed = read(geom)
    fixed = read(case / "scf.in", format="espresso-in")
    np.testing.assert_array_equal(fixed.numbers, relaxed.numbers)
    np.testing.assert_allclose(fixed.cell, relaxed.cell, atol=1e-9, rtol=0)
    np.testing.assert_allclose(fixed.positions, relaxed.positions, atol=1e-9, rtol=0)
    log = (case / "scf.out").read_text(errors="replace")
    if any(log.count(s) != 1 for s in (
            "Program PWSCF", "convergence has been achieved", "JOB DONE.")):
        raise ValueError(f"Expected one successful SCF {tag}")

    def match(pattern, key, atol):
        value = re.findall(pattern, log)[-1]
        np.testing.assert_allclose(float(value), key, atol=atol, rtol=0,
                                   err_msg=f"{tag} log {pattern}")

    match(r"number of k points=\s*(\d+)", np.prod(inp["k_mesh"]), 0)
    match(r"number of electrons\s*=\s*([\d.]+)", inp["nelec"], 0)
    match(r"convergence has been achieved in\s*(\d+)", out["scf_iterations"], 0)
    match(r"kinetic-energy cutoff\s*=\s*([\d.]+)", inp["ecutwfc_Ry"], 0)
    match(r"the Fermi energy is\s*([-\d.]+)", out["qe_fermi_eV"], 1e-4)
    match(r"\bP=\s*([-\d.]+)", out["pressure_GPa"]*10, .01)
    match(r"!\s*total energy\s*=\s*([-\d.]+)", 2*out["energy_Ha"], 1e-6)
    with np.load(case / "bands.npz") as data:
        e = np.sort(data["energies_eV"], axis=1)
        k = data["kpoints"]
        forces = data["forces_eV_A"]
    np.testing.assert_allclose(np.linalg.norm(forces, axis=1).max(), out["fmax_eV_A"])
    np.testing.assert_allclose(out["integrated_electrons"], inp["nelec"], atol=1e-6, rtol=0)
    mesh = np.array(inp["k_mesh"])
    np.testing.assert_allclose(k*mesh, np.rint(k*mesh), atol=1e-7, rtol=0)
    if (len(np.unique(np.rint(k*mesh) % mesh, axis=0)) != len(k)
            or len(k) != np.prod(mesh) or e.shape != (len(k), inp["nbnd"])):
        raise ValueError("Incomplete k mesh")
    n = inp["nelec"] // 2
    gap = 0. if inp["nelec"] % 2 else max(0., e[:, n].min() - e[:, n-1].max())
    np.testing.assert_allclose(gap, out["band_gap_eV"], atol=1e-12)
    counts = (e < out["qe_fermi_eV"]).sum(axis=1)
    # Distinct counts imply a band straddles EF, barring equality at a band extremum.
    cross = bool(np.ptp(counts) and np.any((e.min(axis=0) < out["qe_fermi_eV"])
                                            & (e.max(axis=0) > out["qe_fermi_eV"])))
    if [r["sigma_mRy"] for r in out["dos"]] != [15, 20, 25]:
        raise ValueError("Missing smearing results")
    for row in out["dos"]:
        sigma = row["sigma_mRy"] * RY / 1000
        argument = (e - row["gaussian_fermi_eV"])/sigma
        electrons = np.sum(erfc(argument)) / len(e)
        np.testing.assert_allclose(electrons, inp["nelec"], atol=1e-7, rtol=0)
        per_spin = np.sum(np.exp(-argument**2)) / (len(e) * np.sqrt(np.pi) * sigma)
        np.testing.assert_allclose(per_spin, row["dos_per_spin_eV"], rtol=1e-7)
        np.testing.assert_allclose(2*per_spin, row["dos_both_spins_eV"], rtol=1e-7)
        if row["sigma_mRy"] == 20:
            np.testing.assert_allclose(2*per_spin, out["N_EF_states_eV_cell"], rtol=1e-7)
            if out["metallic"] != bool(cross and gap == 0 and per_spin > 0):
                raise ValueError(f"Metallicity mismatch {tag}")
    print(tag, "verified", out["classification"], out["N_EF_states_eV_cell"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", nargs="*")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    tags = args.ids or sorted(p.parent.name for p in (args.root / "qe").glob("*/scf.in"))
    if not tags:
        parser.error("No SCF inputs found")
    for candidate in tags:
        verify(args.root, candidate)
