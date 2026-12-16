"""Build the NC equilibrium and separate frozen-phonon control inputs."""

from pathlib import Path
import json

import numpy as np


def write_inputs():
    root = Path(__file__).resolve().parent
    control = root.parents[1] / "pxd_world_v21_supercond" / "h3s_folded.json"
    pattern = np.asarray(json.loads(control.read_text())["displacement"])
    np.testing.assert_allclose(np.linalg.norm(pattern), 1.0)
    masses = {"Mg": 24.3050, "B": 10.811, "S": 32.065, "H": 1.00794}
    for system in ["mgb2", "h3s"]:
        mg = system == "mgb2"
        if mg:
            cell = np.array([[1.53684, -2.661885, 0], [1.53684, 2.661885, 0], [0, 0, 3.53435]])
            labels = ["Mg", "B", "B"]
            frac = np.array([[0, 0, 0], [.3333333333, .6666666667, .5], [.6666666667, .3333333333, .5]])
            direction = np.array([[0., 0., 0.], [0., 1., 0.], [0., -1., 0.]])
        else:
            cell = 1.49 * (np.ones((3, 3)) - 2 * np.eye(3))
            labels = ["S", "H", "H", "H"]
            frac = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
            direction = pattern
        for label, amplitude in [("eq", 0.), ("plus", .01), ("minus", -.01)]:
            folded = not mg and label != "eq"
            rep = 2 if folded else 1
            lattice = np.diag([rep, 1, 1]) @ cell
            cartesian = np.vstack([frac @ cell + cell[0]*i + (-1)**i*amplitude*direction
                                   for i in range(rep)])
            sites = cartesian @ np.linalg.inv(lattice)
            ecut = 96 if mg else 84
            text = f"""&CONTROL
 calculation = 'scf'
 prefix = '{system}'
 outdir = './out'
 pseudo_dir = '../../pseudo'
 tstress = .true.
 disk_io = '{"low" if label == "eq" else "nowf"}'
/
&SYSTEM
 ibrav = 0
 nat = {len(sites)}
 ntyp = 2
 nbnd = {(12 if mg else 9) * rep}
 ecutwfc = {ecut}
 ecutrho = {ecut * 4}
 occupations = 'smearing'
 smearing = 'methfessel-paxton'
 degauss = 0.02
 nr1 = {48 * rep}, nr2 = 48, nr3 = 48
"""
            if label == "eq":
                text += " nosym = .true.\n noinv = .true.\n"
            text += """/
&ELECTRONS
 conv_thr = 1.0d-12
 mixing_beta = 0.5
/
ATOMIC_SPECIES
"""
            for sym in dict.fromkeys(labels):
                text += f" {sym} {masses[sym]} {sym}.upf\n"
            text += "CELL_PARAMETERS (angstrom)\n"
            for vec in lattice:
                text += "  " + " ".join(f"{x:.12f}" for x in vec) + "\n"
            text += "ATOMIC_POSITIONS (crystal)\n"
            for sym, vec in zip(labels * rep, sites):
                text += f" {sym} " + " ".join(f"{x:.15f}" for x in vec) + "\n"
            text += f"K_POINTS (automatic)\n {12 // rep} 12 12  0 0 0\n"
            folder = root / system / label
            folder.mkdir(exist_ok=True, parents=True)
            (folder / "scf.in").write_bytes(text.encode())


if __name__ == "__main__":
    write_inputs()
