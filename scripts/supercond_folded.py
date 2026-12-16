"""Finite-q H3S optical splitting from doubled-cell VASP calculations.

Use the isolated fifth primitive band at k=(1/4,0,0) and its time reverse.
They fold to a degenerate pair at the boundary of the doubled cell. An
alternating distortion couples the two states with no first-order diagonal
shift. The gap is 2|M| times the Cartesian displacement, to leading order.

On the cluster submit via bash scripts/supercond.sh submit <job> supercond_folded.py
with arguments 'density', 'vasp scf', 'vasp converged frozen_trial' (after
density), and 'summary' (after both VASP jobs).
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import socket
import subprocess
import sys

from ase.io import write
import numpy as np

from supercond_vasp import charge_block, potential_data, primitive
from world_v2_bands import MARKER, atomic_tail, check_vasp

ROOT = Path("h3s/folded")
PHONONS = Path("phonons/h3s.npz")
FRAMES = dict(eq=0., plus=.01, minus=-.01, plus_half=.005, minus_half=-.005)
IQ, MODE, BAND = 4, 11, 4
GRID = (96, 48, 48)
ORDER = [0, 4, 1, 2, 3, 5, 6, 7]


def pattern():
    with np.load(PHONONS) as modes:
        np.testing.assert_allclose(modes["qpoints"][IQ], [0.5, 0., 0.])
        u = modes["eigenvectors"][IQ, MODE] / np.sqrt(modes["masses"][:, None])
        u = np.real_if_close(u)
        if np.iscomplexobj(u):
            raise ValueError("Expected a real boundary mode")
        u[np.abs(u) < 1e-12] = 0
        return u / np.linalg.norm(u), float(modes["energies_meV"][IQ, MODE])


def distorted(frame):
    u, _ = pattern()
    atoms = primitive("h3s").repeat((2, 1, 1))
    atoms.positions += FRAMES[frame] * np.vstack([u, -u])
    return atoms[ORDER]


def density():
    from supercond_density import CHECKPOINT, HASH, evaluate, load_eval
    if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() != HASH:
        raise ValueError("Wrong checkpoint")
    model = load_eval(CHECKPOINT, "cuda")
    potcar = ROOT / "POTCAR"
    potcar.write_bytes(potential_data("h3s"))
    info = dict(checkpoint_sha256=HASH)
    for frame in FRAMES:
        rho, stats = evaluate(model, distorted(frame), GRID, potcar)
        for method, values in rho.items():
            np.save(ROOT / f"{method}_{frame}.npy", values)
        info[frame] = stats
        print(frame, stats, flush=True)
    (ROOT / "densities.json").write_text(json.dumps(info, indent=2, allow_nan=False))


def augmentation():
    """Repeat the same ICHARG=12 atomic occupancies used by the primitive probes."""
    blocks = atomic_tail(Path("h3s/atomic/eq"), 4).split(MARKER)[1:]
    data = bytearray()
    for j, original in enumerate(ORDER):
        line, values = blocks[original % 4].split(b"\n", 1)
        count = int(line.split()[1])
        data.extend(MARKER + f"{j+1:4d}{count:4d}\n".encode() + values)
    return data


def run(method, frame):
    atoms = distorted(frame)
    folder = ROOT / method / frame
    folder.mkdir(exist_ok=True, parents=True)
    scf = method == "scf"
    icharg = 2 if scf else 11
    header = io.StringIO()
    write(header, atoms, format="vasp", direct=True)
    kpoints = np.array(list(np.ndindex(4, 8, 8))) / [4, 8, 8] if scf else [[.5, 0., 0.]]
    lines = ["Folded H3S", str(len(kpoints)), "Reciprocal"]
    lines.extend(f"{x:.10f} {y:.10f} {z:.10f} 1" for x, y, z in kpoints)
    files = dict(POSCAR=header.getvalue().encode(), POTCAR=potential_data("h3s"),
                 KPOINTS=("\n".join(lines) + "\n").encode())
    if not scf:
        rho = np.load(ROOT / f"{method}_{frame}.npy")
        files["CHGCAR"] = charge_block(atoms, rho) + augmentation()
    files["INCAR"] = f"""SYSTEM = H3S_folded_{method}_{frame}
ENCUT = 520
PREC = Accurate
ISPIN = 1
ISYM = -1
ISMEAR = 0
SIGMA = 0.15
EDIFF = 1E-9
ALGO = Normal
NELM = 120
NSW = 0
IBRION = -1
LASPH = .TRUE.
LREAL = .FALSE.
LMAXMIX = 6
ISTART = 0
ICHARG = {icharg}
LWAVE = .FALSE.
LCHARG = .FALSE.
LVTOT = .TRUE.
LVHAR = .FALSE.
NGXF = {GRID[0]}
NGYF = {GRID[1]}
NGZF = {GRID[2]}
NBANDS = 32
KPAR = {8 if scf else 1}
NCORE = {2 if scf else 4}
""".encode()
    hashes = {key: hashlib.sha256(value).hexdigest() for key, value in files.items()}
    marker = folder / "complete.json"
    if marker.exists():
        if json.loads(marker.read_text())["input"] != hashes:
            raise ValueError("Changed folded inputs")
        check_vasp(folder, icharg)
        return
    for key, value in files.items():
        (folder / key).write_bytes(value)
    print("Folded VASP", folder, flush=True)
    with (folder / "vasp.stdout").open("wb") as log:
        subprocess.run(["mpirun", "-np", "16", "vasp_std"], cwd=folder, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    check_vasp(folder, icharg)
    output = {k: hashlib.sha256((folder / k).read_bytes()).hexdigest()
              for k in ("EIGENVAL", "LOCPOT", "OUTCAR")}
    marker.write_text(json.dumps(dict(input=hashes, output=output), indent=2))


def audit(method):
    from pxd_epc.realspace_potential import read_grid
    from pxd_epc.realspace_wave import Wavecar, read_eigenval

    wave = Wavecar(Path("h3s") / method / "eq")
    np.testing.assert_allclose(wave.kpoints[[128, 384]], [[.25, 0, 0], [.75, 0, 0]])
    geometry, spectra, hashes = {}, {}, {}
    for frame in FRAMES:
        folder = ROOT / method / frame
        check_vasp(folder, 2 if method == "scf" else 11)
        hashes[frame] = json.loads((folder / "complete.json").read_text())
        for key, value in hashes[frame]["output"].items():
            if hashlib.sha256((folder / key).read_bytes()).hexdigest() != value:
                raise ValueError(f"Modified {key} in {folder}")
        k, _, energies = read_eigenval(folder / "EIGENVAL")
        hit, = np.flatnonzero(np.max(abs(k - [.5, 0., 0.]), axis=1) < 1.e-8)
        row = energies[hit]
        lo = BAND * 2
        spectra[frame] = row[lo:lo+2]
        if min(row[lo] - row[lo-1], row[lo+2] - row[lo+1]) < 1.0:
            raise ValueError(f"Pair not isolated in {folder}")
        geometry[frame] = read_grid(folder / "LOCPOT", density=False)[1]

    gaps = {name: float(abs(values[1] - values[0])) for name, values in spectra.items()}
    if gaps["eq"] > 1.e-5:
        raise ValueError(f"Equilibrium splitting resolved in {method}")

    def extract(suffix):
        plus, minus = "plus"+suffix, "minus"+suffix
        step = FRAMES[plus]
        split = (gaps[plus] + gaps[minus]) / 2
        derivative = split / (2 * step)
        # The doubled-cell distortion already contains both displaced
        # images. Average over translations to project out the q=0 remnant.
        field = (geometry[plus] - geometry[minus]) / (2 * step)
        a, b = np.split(field, 2, axis=0)
        element = wave.matrix(128, 384, [BAND], [BAND], (a - b) / 2, q=(.5, 0., 0.))[0, 0]
        smooth = float(abs(element))
        return dict(step_A=step, splitting_eV=split, derivative_eV_A=derivative,
                    smooth_eV_A=smooth, smooth_split_eV=2 * step * smooth,
                    residual_magnitude_lower_bound_eV_A=abs(derivative - smooth),
                    plus_minus_gap_difference_eV=abs(gaps[plus] - gaps[minus]),
                    translation_residual_rms_eV_A=float(np.sqrt(np.mean(((a+b)/2)**2))))

    full, half = extract(""), extract("_half")
    return dict(
        **full, half_step=half,
        derivative_change_eV_A=half["derivative_eV_A"] - full["derivative_eV_A"],
        **{f"{name}_gap_eV": v for name, v in gaps.items()},
        primitive_energy_eV=float(wave.energies[128, BAND]), fermi_eV=wave.fermi,
        primitive_minus_fermi_eV=float(wave.energies[128, BAND] - wave.fermi),
        folded_energies_eV={name: values.tolist() for name, values in spectra.items()},
        hashes=hashes,
    )


def summary():
    u, energy = pattern()
    results = {method: audit(method) for method in ("scf", "converged", "frozen_trial")}
    for method, row in results.items():
        row["split_error_vs_scf_eV"] = row["splitting_eV"] - results["scf"]["splitting_eV"]
        print(method, row["derivative_eV_A"], row["smooth_eV_A"], row["derivative_change_eV_A"])
    output = dict(
        iq=IQ, mode=MODE, ik=128, jk=384, band=BAND, q=[.5, 0, 0],
        k=[.25, 0, 0], kprime=[.75, 0, 0], folded_k=[.5, 0, 0], folded_bands=[8, 9],
        displacement=u.tolist(), energy_meV=energy, step_A=FRAMES["plus"],
        indices="zero-based", scf_mesh=[4, 8, 8], fixed_density_kpoints=[[.5, 0, 0]],
        definition="Alternate sign along a1. Unit Cartesian pattern e/sqrt(M) normalized "
                   "in one primitive cell. Average ± gaps divided by 2*step. Smooth "
                   "matrix element from the odd component of the paired LOCPOTs. "
                   "The reverse-triangle bound concerns the discrepancy of the two "
                   "finite-step estimates and includes their numerical errors.",
        densities=json.loads((ROOT / "densities.json").read_text()), results=results,
    )
    ROOT.with_suffix(".json").write_text(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    if socket.gethostname().startswith("login"):
        raise SystemExit("Run via jsub")
    ROOT.mkdir(exist_ok=True)
    if sys.argv[1] == "density":
        density()
    elif sys.argv[1] == "vasp":
        for mode in sys.argv[2:]:
            for item in FRAMES:
                run(mode, item)
    elif sys.argv[1] == "summary":
        summary()
    else:
        raise SystemExit("Expected density, vasp or summary")
