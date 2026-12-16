"""Recover PAW strengths, reconstruct smooth derivatives and audit both."""
import argparse
import json
from pathlib import Path
import socket

import numpy as np

from pxd_epc.realspace_paw import recover
from pxd_epc.realspace_potential import read_locpot, effective_potential
from supercond_vasp import PAWS, primitive, STEP


def process(case, mode):
    root = Path(case)
    dest = root / "operators" / mode
    dest.mkdir(parents=True, exist_ok=True)
    atoms = primitive(case)
    n = len(atoms)
    data = {}
    checks = {}
    for branch in (mode, "scf"):
        matrices, checks[branch] = recover(root / branch / "eq")
        for a, d in enumerate(matrices):
            data[f"{branch}_{a}"] = d
    smooth, comparison = [], []
    for i in range(n*3):
        potentials, locpots, densities = [], [], []
        probes = []
        for sign, direction in (("plus", 1), ("minus", -1)):
            label = f"d{i:02}_{sign}"
            folder = root / "probes" / mode / label
            order = np.array(json.loads((folder / "complete.json").read_text())["order"])
            matrices, checks[label] = recover(folder)
            probes.append([matrices[j] for j in order.argsort()])
            sc = atoms.repeat((2, 2, 2))
            sc.positions[i//3, i%3] += direction * STEP
            rho = np.load(root / "density" / label / (mode + ".npy"))
            densities.append(rho)
            potentials.append(effective_potential(rho, sc, folder / "POTCAR", device="cuda"))
            locpots.append(read_locpot(folder / "LOCPOT"))
        for a in range(n):
            data[f"d{i}_{a}"] = np.stack([(p - m) / (2*STEP)
                                         for p, m in zip(probes[0][a::n], probes[1][a::n])])
        dv, ref, drho = [(p-m)/(2*STEP) for p,m in (potentials, locpots, densities)]
        dv -= dv.mean()
        smooth.append(dv)
        before = drho.mean()*sc.get_volume()
        drho -= drho.mean()
        np.save(dest / f"drho_{i}.npy", drho)
        errs = dict(raw_drho_e_per_A=float(before), projected_drho_e_per_A=float(drho.mean()*sc.get_volume()),
                    rel_l2=float(np.linalg.norm(dv-ref)/np.linalg.norm(ref)),
                    rmse_eV_per_A=float(np.mean((dv-ref)**2)**.5),
                    cosine=float(np.vdot(dv, ref)/np.linalg.norm(dv)/np.linalg.norm(ref)))
        comparison.append(errs)
        print(i, errs, checks[label])
    diagnostics = dict(operators=checks, python_vs_icharg11=comparison)
    (dest / "checks.json").write_text(json.dumps(diagnostics, indent=2, allow_nan=False))
    if any(r["max_residual_eV"] > 0.001 or r["outcar_max_eV"] > 0.003 for r in checks.values()):
        raise ValueError("Invalid PAW inversion, see checks.json")
    np.save(dest / "dv.npy", np.asarray(smooth))
    np.savez(dest / "strength.npz", **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=PAWS)
    parser.add_argument("mode", choices=["converged", "frozen_trial"])
    args = parser.parse_args()
    if socket.gethostname().startswith("login"):
        raise SystemExit("Use jsub")
    process(args.case, args.mode)
