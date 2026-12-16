"""Cross-validate smooth optical potential derivatives against VASP 6.3.2.

Run from the benchmark work directory on a compute node after supercond_vasp.
All error statistics use the full 3D grid, with an independent mean potential
removed for each frame. The displacement is per moving atom, in Å.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from ase.io import read

from pxd_epc.realspace_potential import potential_components, read_grid, read_locpot
from supercond_vasp import STEP, GRID, FRAMES, optical


def rms(x):
    return float(np.mean(x**2)**0.5)


def metrics(prediction, reference):
    diff = prediction - reference
    return dict(
        rmse_eV_per_A=rms(diff),
        mae_eV_per_A=float(np.mean(abs(diff))),
        max_abs_eV_per_A=float(np.max(abs(diff))),
        relative_l2=rms(diff)/rms(reference),
        cosine=float(np.mean(prediction * reference)/(rms(prediction)*rms(reference))),
        predicted_rms_eV_per_A=rms(prediction),
        reference_rms_eV_per_A=rms(reference),
    )


def frame_data(case, branch, frame, device):
    path = Path(case, branch, frame)
    manifest = json.loads((path / "complete.json").read_text())
    for filename in ("CHGCAR", "LOCPOT", "POSCAR", "POTCAR", "INCAR"):
        digest = hashlib.sha256((path / filename).read_bytes()).hexdigest()
        for io in ("inputs", "outputs"):
            if filename in manifest[io] and digest != manifest[io][filename]:
                raise ValueError(f"Changed file {path / filename}")
    atoms = read(path / "POSCAR", format="vasp")
    expected = optical(case, frame)
    np.testing.assert_allclose(atoms.positions, expected.positions, atol=1.e-10)
    np.testing.assert_allclose(atoms.cell.array, expected.cell.array, atol=1.e-10)
    _, rho = read_grid(path / "CHGCAR", density=True)
    locpot = read_locpot(path / "LOCPOT")
    if rho.shape != GRID or locpot.shape != GRID:
        raise ValueError(f"Unexpected grid in {path}")
    terms, xc_input = potential_components(rho, atoms, path / "POTCAR", device=device)
    python = sum(terms.values())
    audit = dict(
        rmse_eV=rms(python-locpot), relative_l2=rms(python-locpot)/rms(locpot),
        max_abs_eV=float(np.max(abs(python-locpot))),
        min_xc_density_e_A3=float(xc_input.min()),
        integral_e=float(rho.mean() * atoms.get_volume()),
        sha256_locpot=manifest["outputs"]["LOCPOT"],
        sha256_chgcar=manifest["outputs"]["CHGCAR"],
    )
    return {"python": python, "locpot": locpot, **terms}, audit


def evaluate(case, device):
    output = dict(
        delta_A=STEP, shape=GRID, gauge="independent cell means removed",
        coordinates="per-atom shift along +/-y for B or +/-x for H2,H3",
        branches={},
    )
    indices = np.random.default_rng(1616).choice(int(np.prod(GRID)), 4096, replace=False)
    sample = {"indices": indices}
    for branch in ("scf", "converged", "frozen_trial"):
        fields, audits = {}, {}
        for frame in FRAMES:
            fields[frame], audits[frame] = frame_data(case, branch, frame, device)
        dv = {name: (plus - fields["minus"][name])/(2*STEP)
              for name, plus in fields["plus"].items()}
        if branch == "scf":
            reference = dv["locpot"]
        output["branches"][branch] = dict(
            python_vs_locpot=metrics(dv["python"], dv["locpot"]),
            python_vs_scf=metrics(dv["python"], reference),
            locpot_vs_scf=metrics(dv["locpot"], reference),
            components_rms_eV_per_A={key: rms(dv[key]) for key in ("ionic", "hartree", "xc")},
            field_audit=audits,
        )
        for method in ("python", "locpot"):
            sample[f"{branch}_{method}"] = dv[method].ravel()[indices]
        print(case, branch, output["branches"][branch]["python_vs_scf"], flush=True)
    np.savez_compressed(Path(case, "potential.npz"), **sample)
    Path(case, "potential.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["mgb2", "h3s", "both"], default="both", nargs="?")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    for case in (("mgb2", "h3s") if args.case == "both" else (args.case,)):
        evaluate(case, args.device)
