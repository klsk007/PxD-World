"""Independent one-k VASP probes of the nonlocal ICHARG=11 operator.

These auxiliary orbitals never enter the Fermi-surface sums. Use a generic
twist so multiple independent projector channels are excited on every atom.
"""
from pathlib import Path
import argparse
import hashlib
import io
import json
import socket
import subprocess

from ase.io import write
import numpy as np

from supercond_vasp import PAWS, STEP, charge_block, primitive, potential_data
from world_v2_bands import atomic_tail, check_vasp, MARKER


def probe(case, mode, index, sign):
    tag = f"d{index:02}_{sign}"
    directory = Path(case, "probes", mode, tag)
    n = len(primitive(case))
    done = directory / "complete.json"
    if done.exists():
        check_vasp(directory, 11)
        return
    atoms = primitive(case).repeat((2, 2, 2))
    atoms.positions[index//3, index%3] += STEP if sign == "plus" else -STEP
    # Group species for VASP, preserving correspondence to each translated cell.
    order = np.argsort(np.arange(n*8) % n, kind="stable")
    atoms = atoms[order]
    blocks = atomic_tail(Path(case, "atomic", "eq"), n).split(MARKER)[1:]
    augmentation = bytearray()
    for j, orig in enumerate(order):
        line, values = blocks[orig % n].split(b"\n", 1)
        count = int(line.split()[1])
        augmentation.extend(MARKER + f"{j+1:4d}{count:4d}\n".encode() + values)
    rho = np.load(Path(case, "density", tag, mode + ".npy"))
    directory.mkdir(exist_ok=True, parents=True)
    header = io.StringIO()
    write(header, atoms, format="vasp", direct=True)
    (directory / "POSCAR").write_text(header.getvalue())
    (directory / "POTCAR").write_bytes(potential_data(case))
    (directory / "CHGCAR").write_bytes(charge_block(atoms, rho) + augmentation)
    (directory / "KPOINTS").write_text("Operator probe\n1\nReciprocal\n0.173 0.237 0.319 1\n")
    (directory / "INCAR").write_text(f"""SYSTEM = {case}_{mode}_{tag}
PREC = Accurate
ENCUT = 520
ISYM = -1
ISMEAR = 0
SIGMA = 0.15
EDIFF = 1E-9
ALGO = Normal
NELM = 120
NSW = 0
LASPH = .TRUE.
LREAL = .FALSE.
LMAXMIX = 6
ISTART = 0
ICHARG = 11
LWAVE = .TRUE.
LCHARG = .FALSE.
LVTOT = .TRUE.
NGXF = 96
NGYF = 96
NGZF = 96
NBANDS = 80
NCORE = 4
""")
    print("VASP PAW probe", directory, flush=True)
    with (directory / "vasp.stdout").open("wb") as log:
        subprocess.run(["mpirun", "-np", "16", "vasp_std"], cwd=directory,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    check_vasp(directory, 11)
    hashes = {f: hashlib.sha256((directory / f).read_bytes()).hexdigest()
              for f in ["INCAR", "KPOINTS", "POSCAR", "POTCAR", "CHGCAR", "EIGENVAL", "WAVECAR", "LOCPOT"]}
    done.write_text(json.dumps(dict(order=order.tolist(), sha256=hashes), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=PAWS)
    parser.add_argument("mode", choices=["converged", "frozen_trial"])
    parser.add_argument("indices", nargs="*", type=int)
    args = parser.parse_args()
    if socket.gethostname().startswith("login"):
        raise SystemExit("Use jsub")
    for i in args.indices or range(len(primitive(args.case))*3):
        for sign in ["plus", "minus"]:
            probe(args.case, args.mode, i, sign)
