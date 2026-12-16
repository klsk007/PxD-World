"""Check density neutrality, SCF convergence and primitive-cell charge errors."""
import json
from pathlib import Path
import socket

import numpy as np

from pxd_epc.realspace_epc import deformation
from pxd_epc.realspace_potential import read_grid
from supercond_vasp import FRAMES, PAWS, STEP, primitive


def audit(case):
    root = Path(case, "density")
    frames = json.loads((root / "summary.json").read_text())
    nat = len(primitive(case))
    vol = 8*primitive(case).get_volume()
    if len(frames) != 3 + 6*nat or len(set(d["checkpoint"] for d in frames.values())) != 1:
        raise ValueError("Missing frame or mismatched weights")
    for d in frames.values():
        if not d["converged"]["scf_converged"] or d["frozen_trial"]["scf_iters"] != 0:
            raise ValueError("Failed paired evaluation")
    results = {}
    reference = {f: read_grid(Path(case, "scf", f, "CHGCAR"), density=True)[1] for f in FRAMES}
    for mode in ("converged", "frozen_trial"):
        checks = []
        for i in range(3*nat):
            p, m = [np.load(root / f"d{i:02}_{s}" / f"{mode}.npy") for s in ("plus", "minus")]
            drho, raw = deformation(p, m, STEP, vol)
            residual = float(np.mean(drho, dtype=np.longdouble) * vol)
            # Independent extended-precision check on the same input grids.
            extended = (p.astype(np.longdouble)-m.astype(np.longdouble))/(2*STEP)
            extended -= extended.mean()
            extended_residual = float(extended.mean()*vol)
            if abs(extended_residual) > 1e-15:
                raise ValueError("Extended-precision charge check failed")
            checks.append(dict(cartesian_index=i, raw_e_A=raw, projected_e_A=residual,
                               extended_projected_e_A=extended_residual,
                               max_drho_e_A4=float(np.max(abs(drho)))))
        rho = {f: np.load(root / f / f"{mode}.npy") for f in FRAMES}
        err = {f: float(np.abs(rho[f]-ref).mean()/ref.mean()*100) for f, ref in reference.items()}
        d, ref = ((x["plus"]-x["minus"])/(2*STEP) for x in (rho, reference))
        results[mode] = dict(primitive_density_L1_percent=err,
                             optical_drho_relative_L2=float(np.linalg.norm(d-ref)/np.linalg.norm(ref)),
                             derivative_checks=checks,
                             max_scf_iters=max(f[mode]["scf_iters"] for f in frames.values()),
                             max_analytical_e=max(f[mode]["analytic_abs_charge_e"] for f in frames.values()),
                             max_total_error_e=max(abs(f[mode]["total_error_e"]) for f in frames.values()))
        print(case, mode, err, results[mode]["optical_drho_relative_L2"])
    (root / "audit.json").write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    if socket.gethostname().startswith("login"):
        raise SystemExit("Use jsub")
    for name in PAWS:
        audit(name)
