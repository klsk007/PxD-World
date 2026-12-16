"""Audit completed NC calculations and extract held-out optical gaps from pw.x."""
from hashlib import sha256
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET

import numpy as np

from fetch_upf import pseudo_metadata


ROOT = Path(__file__).resolve().parent
HARTREE_EV = 27.211386245988
BOHR_A = .529177210903


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def vectors(nodes):
    return np.array([np.fromstring(node.text, sep=" ") for node in nodes])


def read_frame(system, frame):
    folder = ROOT / system / frame
    save = folder / "out" / f"{system}.save"
    log = (folder / "scf.out").read_text()
    job, = [file for file in folder.glob("*.out") if file.stem.isdigit()
            and "Successfully completed." in file.read_text()]
    xml = save / "data-file-schema.xml"
    qe = ET.parse(xml)
    o = qe.find("output")
    convergence = o.find("convergence_info/scf_conv")
    if ("JOB DONE." not in log or convergence.findtext("convergence_achieved") != "true"
            or o.findtext("algorithmic_info/paw") != "false"
            or o.findtext("algorithmic_info/uspp") != "false"):
        raise ValueError(f"Incomplete or non-NC calculation in {folder}")
    bands = o.findall("band_structure/ks_energies")
    reciprocal = vectors(o.find("basis_set/reciprocal_lattice"))
    k = vectors([row.find("k_point") for row in bands]) @ np.linalg.inv(reciprocal)
    energies = vectors([row.find("eigenvalues") for row in bands]) * HARTREE_EV
    structure = o.find("atomic_structure")
    pos = vectors(structure.find("atomic_positions"))*BOHR_A
    cell = vectors(structure.find("cell"))*BOHR_A
    mp = qe.find("input/k_points_IBZ/monkhorst_pack")
    mesh = [int(mp.get(f"nk{i}")) for i in (1, 2, 3)]
    if any(int(mp.get(f"k{i}")) for i in (1, 2, 3)):
        raise ValueError("Expected an unshifted mesh")
    if frame == "eq":
        if (np.prod(mesh) != len(bands) or len(list(save.glob("wfc*.hdf5"))) != len(bands)
                or len(np.unique(np.rint(k*mesh).astype(int) % mesh, axis=0)) != len(bands)):
            raise ValueError("Equilibrium wavefunctions must cover a full mesh")
        np.testing.assert_allclose(k*mesh, np.rint(k*mesh), atol=1e-8)

    def row(target):
        d = np.max(np.abs((k - target + .5) % 1 - .5), axis=1)
        i, = np.flatnonzero(d < 1e-8)
        return int(i), energies[i]

    if system == "h3s" and frame == "eq":
        # Fold at k'=(1/2,0,0) without a second equilibrium DFT run.
        i, a = row([.25, 0, 0])
        j, b = row([-.25, 0, 0])
        indices, pair = [i, j], [a[4], b[4]]
        arr = np.sort(np.r_[a, b])
        np.testing.assert_allclose(np.sort(pair), arr[8:10])
        lo = 8
    else:
        i, arr = row([0, 0, 0] if system == "mgb2" else [.5, 0, 0])
        lo = 6 if system == "mgb2" else 8
        indices, pair = [i], arr[lo:lo+2].tolist()
    sep = min(arr[lo]-arr[lo-1], arr[lo+2]-arr[lo+1])
    if sep < 1.0 or (frame == "eq" and np.ptp(pair) > 1e-5):
        raise ValueError(f"Invalid band assignment in {folder}")
    details = dict(
        job_id=int(job.stem), mesh=mesh, stored_kpoints=len(k), indices_zero_based=indices,
        pair_eV=pair, gap_meV=float(np.ptp(pair)*1e3), nearest_outside_band_eV=float(sep),
        fermi_eV=float(o.findtext("band_structure/fermi_energy"))*HARTREE_EV,
        pressure_GPa=float(re.findall(r"\bP=\s*([-0-9.]+)", log)[-1])/10,
        scf_iterations=int(convergence.findtext("n_scf_steps")),
        scf_error_Ha=float(convergence.findtext("scf_error")),
        sha256={file.name: digest(file) for file in
                [folder / "scf.in", folder / "scf.out", xml, save / "charge-density.hdf5"]})
    return details, pos, cell


def audit(system):
    mg = system == "mgb2"
    eq, pos, cell = read_frame(system, "eq")
    frames = {"eq": eq}
    if not mg:
        pos = np.vstack([pos, pos+cell[0]])
        cell[0] *= 2
    for frame, amp in [("plus", .01), ("minus", -.01)]:
        details, xyz, lattice = read_frame(system, frame)
        np.testing.assert_allclose(cell, lattice, atol=1.e-10)
        direction = (xyz - pos) / amp
        if frame == "plus":
            pattern = direction
        else:
            np.testing.assert_allclose(direction, pattern, atol=1.e-9)
        frames[frame] = details
    if mg:
        np.testing.assert_allclose(pattern, [[0, 0, 0], [0, 1, 0], [0, -1, 0]], atol=1e-8)
    else:
        np.testing.assert_allclose(pattern[:4], -pattern[4:], atol=1e-9)
        pattern = pattern[:4]
        np.testing.assert_allclose(np.linalg.norm(pattern), 1., atol=1e-8)
    mean_gap = .5*(frames["plus"]["gap_meV"] + frames["minus"]["gap_meV"])
    return dict(
        equilibrium_scf_runs=1, displaced_prediction_probes=0, validation_only_scf_runs=2,
        q=[0, 0, 0] if mg else [.5, 0, 0], k=[0, 0, 0] if mg else [.25, 0, 0],
        bands_zero_based=[6, 7] if mg else [4], folded_bands_zero_based=None if mg else [8, 9],
        u_per_A=pattern.tolist(), step_A=.01, mean_gap_meV=mean_gap,
        abs_matrix_element_eV_A=mean_gap/20.,
        definition="Half of mean +/- gap divided by step. "
                   + ("Gamma pair half-splitting." if mg else "Alternating sign along a1."),
        frames=frames)


if __name__ == "__main__":
    binary = Path.home() / "apps/qe-env/bin/pw.x"
    results = dict(pw_x=str(binary), pw_x_sha256=digest(binary), qe_version="7.6",
                   pseudo=pseudo_metadata(ROOT))
    for name in ["mgb2", "h3s"]:
        results[name] = audit(name)
        print(name, results[name]["mean_gap_meV"], "meV")
    (ROOT / "validation.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
