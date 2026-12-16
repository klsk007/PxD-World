"""Read Γ frozen optical controls and test isolated-state eigenvalue slopes."""
import hashlib
import json
import socket
from pathlib import Path
import re

import numpy as np

from pxd_epc.realspace_epc import Wavecar, read_eigenval, read_locpot, fold_supercell
from supercond_integrate import load, REPEATS
from supercond_vasp import PAWS, FRAMES, optical, primitive, STEP


def controls(case):
    result = {}
    # Explicitly track each degenerate Γ multiplet as a block, using
    # one-based band labels in the JSON. Never differentiate sorted gaps.
    groups = [[5, 6]] if case == "mgb2" else [[1, 2, 3], [4, 5]]
    direction = (optical(case, "plus").positions - primitive(case).positions).ravel()/STEP
    for method in ("scf", "converged", "frozen_trial"):
        root = Path(case, method)
        hashes, e = {}, {}
        for frame in FRAMES:
            folder = root / frame
            hashes[frame] = meta = json.loads((folder / "complete.json").read_text())
            for file, sha in meta["outputs"].items():
                if hashlib.sha256((folder / file).read_bytes()).hexdigest() != sha:
                    raise ValueError((folder, file))
            k, _, e[frame] = read_eigenval(folder / "EIGENVAL")
            if frame == "eq":
                k0 = k
            np.testing.assert_allclose(k, k0)
        np.testing.assert_allclose(k0[0], 0)
        out = (root / "eq" / "OUTCAR").read_text()
        pressure = float(re.findall(r"external pressure\s*=\s*([0-9.+-]+)", out)[-1])/10
        wave = Wavecar(root / "eq")
        dv = (read_locpot(root / "plus/LOCPOT") - read_locpot(root / "minus/LOCPOT")) / (2*STEP)
        blocks = []
        for group in groups:
            ev = {f: e[f][0, group].tolist() for f in FRAMES}
            split = {f: float(np.ptp(x)*1e3) for f, x in ev.items()}
            matrix = wave.matrix(0, 0, group, group, dv)
            gap = float(np.ptp(np.linalg.eigvalsh(matrix)) * STEP * 1e3)
            mean_gap = .5*(split["plus"]+split["minus"])
            blocks.append(dict(bands_1based=[i+1 for i in group], EIGENVAL_eV=ev, gaps_meV=split,
                               smooth_LOCPOT_linear_gap_meV=gap, mean_gap_meV=mean_gap,
                               excess_meV=mean_gap-split["eq"]))
        row = dict(pressure_GPa=pressure, blocks=blocks, hashes=hashes)
        if case == "mgb2":
            # Sample isolated levels across the Fermi surface without
            # restricting the sign or size of their measured slopes.
            values = e["eq"]
            sep = np.diff(values, axis=1)
            mask = ((abs(values-wave.fermi) < 1) & (np.pad(sep, ((0,0),(0,1))) > .5)
                    & (np.pad(sep, ((0,0),(1,0))) > .5))
            labels = np.argwhere(mask)
            ik, n = labels.T
            fd = (e["plus"][ik, n]-e["minus"][ik, n])/(2*STEP)
            fields = [dv]
            if method != "scf":
                _, _, gradients, corr = load(case, method, method)
                fields.append(np.einsum("d,dxyz->xyz", direction, fold_supercell(gradients, REPEATS, [0]*3)))
            slopes = np.array([wave.matrix(i, i, [j], [j], fields)[:, 0, 0].real
                               for i,j in labels])
            scores = dict(k_band_zero_based=labels.tolist(), EIGENVAL_slope_eV_A=fd.tolist(),
                          locpot_slope_eV_A=slopes[:, 0].tolist(), n=len(labels),
                          smooth_mae_eV_A=float(np.abs(slopes[:, 0]-fd).mean()))
            if method != "scf":
                full = slopes[:, 1] + (corr(0, np.stack([ik, ik, n, n])) @ direction).real
                scores.update(paw_slope_eV_A=full.tolist(), paw_mae_eV_A=float(np.abs(full-fd).mean()),
                              paw_max_eV_A=float(np.abs(full-fd).max()))
            row["isolated"] = scores
            print(method, len(ik), scores["smooth_mae_eV_A"], scores.get("paw_mae_eV_A"))
        result[method] = row
    for method, row in result.items():
        for b, ref in zip(row["blocks"], result["scf"]["blocks"]):
            b["signed_error_meV"] = b["mean_gap_meV"] - ref["mean_gap_meV"]
    Path(case, "gamma.json").write_text(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    if socket.gethostname().startswith("login"):
        raise SystemExit("Use jsub")
    for case in PAWS:
        controls(case)
