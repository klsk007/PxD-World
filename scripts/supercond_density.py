"""Generate v2.1 density pairs for primitive controls and all home-cell derivatives."""
import argparse
import hashlib
import json
from pathlib import Path
import socket

import numpy as np
import torch

from eval_pxd_world_v21_dft1616 import reconstruct_both, MODES
from train_pxd_world_v21_dft1616 import load_eval, predict_coeff
from pxd_epc.vasp_io import compute_sad_from_potcar
from supercond_vasp import GRID, FRAMES, PAWS, STEP, optical, primitive, potential_data

CHECKPOINT = Path("../pxd_world_v21_dft1616/PxD-World-v21-PAWBasis-DFT1616.pt")
HASH = "fdd20fa67183ee2a3ca4049de168ec237d79227e82446ddf680ce3ddbbce7b7a"


def evaluate(model, atoms, shape, potcar):
    # Same seed for both signs and both trial/SCF modes.
    torch.manual_seed(1616)
    result = predict_coeff(model, atoms)
    coeffs = [result[m][0] for m in MODES]
    fields, parity = reconstruct_both(model.decoder, atoms, shape, coeffs)
    sad, ne = compute_sad_from_potcar(atoms, shape, potcar)
    volume = atoms.get_volume()
    sad = sad.astype(np.float64)
    sad_residual = float(sad.mean() * volume - ne)
    sad -= sad_residual / volume
    densities = {}
    stats = dict(native_parity_max_e_A3=parity, sad_error_e=sad_residual, nelect=ne)
    for mode, delta in zip(MODES, fields):
        raw = float(delta.mean() * volume)
        delta -= delta.mean()
        densities[mode] = rho = sad + delta
        stats[mode] = dict(result[mode][1], raw_e=raw, corrected_e=float(delta.mean()*volume),
                           total_error_e=float(rho.mean()*volume-ne),
                           min_e_A3=float(rho.min()))
        if not np.isfinite(rho).all() or abs(rho.mean()*volume-ne) > 1e-10:
            raise ValueError(stats)
    return densities, stats


def generate(case):
    if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() != HASH:
        raise ValueError("Wrong weights")
    directory = Path(case, "density")
    directory.mkdir(parents=True, exist_ok=True)
    potcar = directory / "POTCAR"
    potcar.write_bytes(potential_data(case))
    print(torch.cuda.get_device_name(), case, HASH)
    model = load_eval(CHECKPOINT, "cuda")

    def one(label, atoms, shape):
        path = directory / label
        path.mkdir(exist_ok=True)
        done = path / "metrics.json"
        if done.exists():
            return json.loads(done.read_text())
        densities, stats = evaluate(model, atoms, shape, potcar)
        for mode, rho in densities.items():
            np.save(path / mode, rho)
        stats["checkpoint"] = HASH
        done.write_text(json.dumps(stats, indent=2, allow_nan=False))
        print(label, stats["converged"]["scf_iters"], stats["converged"]["total_error_e"])
        return stats

    records = {f: one(f, optical(case, f), GRID) for f in FRAMES}
    prim = primitive(case)
    for i in range(len(prim)*3):
        for sign, tag in ((1, "plus"), (-1, "minus")):
            atoms = prim.repeat((2, 2, 2))
            atoms.positions[i // 3, i % 3] += sign * STEP
            label = f"d{i:02}_{tag}"
            records[label] = one(label, atoms, tuple(2*x for x in GRID))
    (directory / "summary.json").write_text(json.dumps(records, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=PAWS)
    if socket.gethostname().startswith("login"):
        raise SystemExit("Use jsub")
    generate(parser.parse_args().case)
