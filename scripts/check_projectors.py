"""Check <ψ_m|S|ψ_n> against the identity for all bands and all k points."""
import json
from pathlib import Path

import numpy as np
from ase.io import read

from pxd_epc.realspace_projectors import projectors
from pxd_epc.realspace_wave import Wavecar


def audit(path):
    atoms = read(path / "POSCAR")
    wave = Wavecar(path)
    pseudo, paw = [], []
    for ik in range(wave.nk):
        c = wave.coefficients(ik, np.arange(wave.nb)).T
        residual = c.conj().T @ c - np.eye(wave.nb)
        pseudo.append(np.abs(residual))
        for p, q in projectors(wave, ik, atoms, path / "POTCAR"):
            b = p.conj().T @ c
            residual += b.conj().T @ q @ b
        paw.append(np.abs(residual))
    return dict(nk=wave.nk, nb=wave.nb, pseudo_max=float(np.max(pseudo)),
                paw_max=float(np.max(paw)), paw_rms=float(np.sqrt(np.mean(np.square(paw)))))


if __name__ == "__main__":
    results = {}
    for case in ("mgb2", "h3s"):
        for method in ("scf", "converged", "frozen_trial", "converged_k12", "converged_k16", "converged_k24"):
            path = Path(case, method, "eq")
            if method == "scf" or (path / "complete.json").exists():
                results[str(path)] = audit(path)
                print(path, results[str(path)], flush=True)
    Path("projector_audit.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    if any(x["paw_max"] > 1e-4 for x in results.values()):
        raise ValueError("PAW orthogonality test failed")
