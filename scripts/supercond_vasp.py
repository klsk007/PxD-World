"""VASP 6.3.2 equilibrium and optical distortion controls. Run via supercond.sh."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import socket
import subprocess

from ase import Atoms
from ase.io import write
import numpy as np

from world_v2_bands import atomic_tail, check_vasp

PAWS = {"mgb2": ["Mg_pv", "B"], "h3s": ["S", "H"]}
GRID = (48, 48, 48)
STEP = 0.01
FRAMES = ("eq", "plus", "minus")


def primitive(case):
    """Use the two Route A input geometries verbatim in the QE atom order."""
    if case == "mgb2":
        return Atoms("MgB2", cell=[[1.53684, -2.661885, 0], [1.53684, 2.661885, 0],
                                  [0, 0, 3.53435]], pbc=True,
                     scaled_positions=[[0, 0, 0], [.3333333333, .6666666667, .5],
                                       [.6666666667, .3333333333, .5]])
    if case != "h3s":
        raise ValueError(case)
    return Atoms("SH3", cell=1.49 * (np.ones((3, 3)) - 2 * np.eye(3)), pbc=True,
                 scaled_positions=[[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])


def optical(case, frame):
    atoms = primitive(case)
    displacement = {"eq": 0, "plus": STEP, "minus": -STEP}[frame]
    # In-plane B stretch (E2g) or transverse H motion (T2u).
    if case == "mgb2":
        atoms.positions[1, 1] += displacement
        atoms.positions[2, 1] -= displacement
    else:
        atoms.positions[2, 0] += displacement
        atoms.positions[3, 0] -= displacement
    return atoms


def potential_data(case):
    return b"".join((Path.home() / "bin/potcar/PBE" / species).read_bytes()
                    for species in PAWS[case])


def charge_block(atoms, rho):
    """VASP 6.3.2 reads five fixed-width E18 fields on each grid line."""
    header = io.StringIO()
    write(header, atoms, format="vasp", direct=True)
    header.write("\n" + " ".join(map(str, rho.shape)) + "\n")
    flat = (rho * atoms.get_volume()).ravel(order="F")
    count = flat.size // 5 * 5
    np.savetxt(header, flat[:count].reshape(-1, 5), fmt="%18.10E", delimiter="")
    if count < flat.size:
        header.write("".join(f"{v:18.10E}" for v in flat[count:]) + "\n")
    return header.getvalue().encode()


def kmesh(size):
    lines = [f"Full {size}^3", str(size**3), "Reciprocal"]
    for ijk in np.ndindex((size,) * 3):
        lines.append(" ".join(f"{i/size:.12f}" for i in ijk) + " 1")
    return ("\n".join(lines) + "\n").encode()


def run(case, method, frame, mesh=8):
    atoms = optical(case, frame)
    directory = Path(case, method if mesh == 8 else f"{method}_k{mesh}", frame)
    atomic = method == "atomic"
    icharg = {"scf": 2, "atomic": 12}.get(method, 11)
    archive = frame == "eq" and not atomic
    header = io.StringIO()
    write(header, atoms, format="vasp", direct=True)
    inputs = {"POSCAR": header.getvalue().encode(), "POTCAR": potential_data(case),
              "KPOINTS": kmesh(1 if atomic else mesh)}
    if icharg == 11:
        inputs["CHGCAR"] = (charge_block(atoms, np.load(Path(case, "density", frame, method + ".npy")))
                            + atomic_tail(Path(case, "atomic", frame), len(atoms)))
    inputs["INCAR"] = f"""SYSTEM = {case}_{method}_{frame}
ENCUT = 520
PREC = Accurate
ISPIN = 1
ISYM = -1
ISMEAR = 0
SIGMA = 0.15
EDIFF = 1E-8
ALGO = Normal
NELM = 120
NSW = 0
IBRION = -1
LASPH = .TRUE.
LREAL = .FALSE.
LMAXMIX = 6
ISTART = 0
ICHARG = {icharg}
LWAVE = {'.TRUE.' if archive else '.FALSE.'}
LCHARG = {'.FALSE.' if icharg == 11 else '.TRUE.'}
LVTOT = .TRUE.
LVHAR = .FALSE.
LORBIT = 11
NGXF = {GRID[0]}
NGYF = {GRID[1]}
NGZF = {GRID[2]}
NBANDS = 16
KPAR = {1 if atomic else 8}
NCORE = 2
""".encode()
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in inputs.items()}
    done = directory / "complete.json"
    if done.exists():
        if json.loads(done.read_text())["inputs"] != hashes:
            raise ValueError(f"Different inputs in {directory}")
        check_vasp(directory, icharg)
        return
    directory.mkdir(parents=True, exist_ok=True)
    for key, data in inputs.items():
        (directory / key).write_bytes(data)
    print("VASP", directory, flush=True)
    with (directory / "vasp.stdout").open("wb") as log:
        subprocess.run(["mpirun", "-np", "16", "vasp_std"], cwd=directory,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    check_vasp(directory, icharg)
    if atomic:
        atomic_tail(directory, len(atoms))
    files = ["EIGENVAL", "OUTCAR", "CHGCAR", "LOCPOT"] + (["WAVECAR"] if archive else [])
    outputs = {}
    for name in files:
        data = (directory / name).read_bytes()
        if not data:
            raise ValueError((name, directory))
        outputs[name] = hashlib.sha256(data).hexdigest()
    done.write_text(json.dumps(dict(host=socket.gethostname(), inputs=hashes, outputs=outputs),
                               indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=PAWS)
    parser.add_argument("method", choices=["scf", "atomic", "converged", "frozen_trial"])
    parser.add_argument("frames", nargs="*")
    parser.add_argument("--mesh", type=int, default=8)
    args = parser.parse_args()
    if socket.gethostname().startswith("login"):
        raise SystemExit("Run on a compute node via jsub")
    for f in args.frames or FRAMES:
        run(args.case, args.method, f, args.mesh)
