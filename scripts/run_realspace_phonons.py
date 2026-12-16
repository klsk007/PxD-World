"""Evaluate frozen OMat24 IFCs and analytical v2.1 SCF softening on GPU."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import socket

import numpy as np
import torch
from ase.io import read

from pxd_epc.backbone import OMAT_SHA256
from pxd_epc.realspace_phonons import (
    finite_displacement_phonons, frozen_backbone_forces, mode_softening,
)
from train_pxd_world_v21_dft1616 import NAME, load_eval


def geometry(path):
    atoms = read(path, format="espresso-in")
    masses = {"Mg": 24.3050, "B": 10.8110, "S": 32.0650, "H": 1.00794}
    atoms.set_masses([masses[s] for s in atoms.get_chemical_symbols()])
    return atoms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qe", type=Path, default=Path("../bench_routeA"))
    ap.add_argument("--checkpoint", type=Path, default=Path("../pxd_world_v21_dft1616") / f"{NAME}.pt")
    ap.add_argument("--out", type=Path, default=Path("phonons"))
    args = ap.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    digest = sha256(args.checkpoint.read_bytes()).hexdigest()
    if digest != json.loads(args.checkpoint.with_name("metrics.json").read_text())["checkpoint_sha256"]:
        raise ValueError("Wrong checkpoint")
    model = load_eval(args.checkpoint, "cuda")
    crystals = {tag: geometry(args.qe / folder / "scf_dense.in")
                for tag, folder in [("mgb2", "MgB2_dfpt"), ("h3s", "H3S_175GPa_dfpt")]}
    results = {}
    for tag, atoms in crystals.items():
        print(tag, atoms, flush=True)
        def force(a):
            return frozen_backbone_forces(model, a)
        modes = finite_displacement_phonons(atoms, force)
        check = finite_displacement_phonons(atoms, force, step=0.02)
        modes.update(step_check_meV=check["energies_meV"], step_check_forces=check["forces"],
                     checkpoint_sha256=digest, backbone_sha256=OMAT_SHA256,
                     cell=atoms.cell.array, positions=atoms.positions)
        print("10 mA", modes["energies_meV"], "20 mA", check["energies_meV"], flush=True)
        results[tag] = modes
        np.savez(out / f"{tag}_forces.npz", **modes)
    for tag, atoms in crystals.items():
        torch.manual_seed(42)
        modes = results[tag]
        ratio, stats = mode_softening(model, atoms, modes)
        print(tag, "softening", ratio, stats, flush=True)
        np.savez(out / f"{tag}_modes.npz", **modes, softening=ratio, **stats)


if __name__ == "__main__":
    if socket.gethostname().startswith("login"):
        raise SystemExit("Submit with bash scripts/run_realspace_phonons.sh")
    main()
