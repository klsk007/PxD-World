"""Zero-probe scalar NC workflow. Run via supercond.sh in v22/epc.

The prediction stage reads only the model, equilibrium QE data, structures
and the H3S mode direction. VASP and QE displaced SCF labels are consumed
by separate validation steps after the corresponding predictions.
"""
import argparse
import hashlib
import json
from pathlib import Path
import socket

import numpy as np
import torch

from pxd_epc.realspace_epc import (
    NCUPF, KBCorrection, WignerSeitz, deformation, nc_local_derivatives,
    transition_derivatives,
)
from pxd_epc.realspace_qe import QEWave
from supercond_vasp import primitive, potential_data, optical, FRAMES, STEP, GRID

LEGACY = Path("../../pxd_world_v21_supercond")
MODES = ("converged", "frozen_trial")
REPS = (2, 2, 2)


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def generate(case, root, version, reps=REPS):
    from train_pxd_world_v21_dft1616 import load_eval, predict_coeff
    from eval_pxd_world_v21_dft1616 import reconstruct_both
    from supercond_density import evaluate, HASH

    if version == "v22":
        meta = json.loads(Path("../train/training.json").read_text())
        if not meta["complete"] or meta["decoder_parameters"]:
            raise RuntimeError("Training or reload check incomplete")
        ckpt = Path("../train/PxD-World-v22-Paired-SADL.pt")
        digest = meta["checkpoint_sha256"]
    else:
        ckpt = Path("../../pxd_world_v21_dft1616/PxD-World-v21-PAWBasis-DFT1616.pt")
        digest = HASH
    if hashlib.sha256(ckpt.read_bytes()).hexdigest() != digest:
        raise ValueError("Checkpoint mismatch")
    model = load_eval(ckpt, "cuda")
    potcar = root / "POTCAR"
    potcar.write_bytes(potential_data(case))
    audit = dict(checkpoint_sha256=digest, decoder_parameters=sum(p.numel() for p in
                                                                 model.decoder.parameters()))
    for frame in FRAMES:
        densities, audit[frame] = evaluate(model, optical(case, frame), GRID, potcar)
        for mode in MODES:
            np.save(root/f"{mode}_{frame}", densities[mode])
    atoms = primitive(case).repeat(reps)
    shape = tuple(np.array(GRID)*reps)
    fields = {m: np.empty((3*len(primitive(case)), *shape)) for m in MODES}
    for i in range(len(fields[MODES[0]])):
        pair = []
        for sign in (1, -1):
            pert = atoms.copy()
            pert.positions[i//3, i%3] += sign*STEP
            torch.manual_seed(1616)
            out = predict_coeff(model, pert)
            rows, parity = reconstruct_both(model.decoder, pert, shape, [out[m][0] for m in MODES])
            pair.append(rows)
            audit[f"d{i:02}_{sign}"] = {m: out[m][1] for m in MODES}
            assert out["converged"][1]["scf_converged"] and not out["frozen_trial"][1]["scf_iters"]
        for mode, p, m in zip(MODES, *pair):
            fields[mode][i] = deformation(p, m, STEP, atoms.get_volume())[0]
        print("pair", i, parity)
    for m, v in fields.items():
        np.save(root/f"{m}_deformation", v)
    save(root/"density.json", audit)


def validate_density(case, root):
    """Read-only v2.1 VASP labels for the same optical displacement."""
    from pxd_epc.realspace_potential import read_grid
    ref = {f: read_grid(LEGACY/case/"scf"/f/"CHGCAR", density=True)[1] for f in FRAMES}
    result = {}
    for m in MODES:
        pred = {f: np.load(root/f"{m}_{f}.npy") for f in FRAMES}
        errors = {f: float(np.abs(pred[f]-ref[f]).mean()/ref[f].mean()*100) for f in FRAMES}
        d, r = [(v["plus"]-v["minus"])/(2*STEP) for v in (pred, ref)]
        result[m] = dict(primitive_density_L1_percent=errors,
                         optical_drho_relative_L2=float(np.linalg.norm(d-r)/np.linalg.norm(r)))
    save(root/"validation.json", result)
    print(result)


def load_wave(case):
    folder = Path("../qe")/case/"eq/out"/f"{case}.save"
    wave = QEWave(folder)
    atoms = primitive(case)
    np.testing.assert_allclose(wave.cell, atoms.cell, atol=1e-6)
    np.testing.assert_allclose(wave.positions, atoms.positions, atol=1e-6)
    assert wave.symbols == atoms.get_chemical_symbols()
    assert wave.nk == 12**3 and wave.shape == GRID
    pseudo = {s: NCUPF.read(folder/f"{s}.upf") for s in set(wave.symbols)}
    assert all(pp.element == s for s, pp in pseudo.items())
    kb = KBCorrection(wave, wave.positions, [pseudo[s] for s in wave.symbols])
    print("states", wave.nk, wave.nb, wave.fermi, wave.norm_error)
    return wave, kb


def splitting(case, wave, kb, dv, reps, ws):
    if case == "mgb2":
        ik = jk = 0
        bands = [6, 7]
        q = np.zeros(3)
        u = (optical(case, "plus").positions-primitive(case).positions)/STEP
    else:
        ik, jk = 432, 1296
        bands = [4]
        with np.load(LEGACY/"phonons/h3s.npz") as modes:
            q = modes["qpoints"][4]
            u = modes["eigenvectors"][4, 11] / np.sqrt(modes["masses"][:, None])
            u = np.real_if_close(u/np.linalg.norm(u))
            np.testing.assert_allclose(q, [.5, 0, 0])
            np.testing.assert_allclose(abs(wave.kpoints[ik]), [.25, 0, 0], atol=1e-8)
    np.testing.assert_allclose(wave.energies[ik, bands], wave.energies[jk, bands[::-1]], atol=1e-4)
    parts = transition_derivatives(wave, dv, reps, [q], 0, ik, jk, bands, bands, kb,
                                   interpolation=ws)
    reverse = transition_derivatives(wave, dv, reps, [-q], 0, jk, ik, bands, bands, kb,
                                     interpolation=ws)[1]
    defect = abs(parts[1]-reverse.conj().transpose(0, 2, 1)).max()
    if defect > 1e-9:
        raise ValueError("Broken reciprocity")
    result = dict(q=q.tolist(), k=wave.kpoints[ik].tolist(), bands_1based=[n+1 for n in bands],
                  direction=u.tolist(), step_A=STEP, reciprocity_max_eV_A=float(defect))
    for name, v in zip(("local", "total"), parts):
        matrix = np.einsum("i,imn->mn", u.ravel(), v)
        gap = np.ptp(np.linalg.eigvalsh(matrix)) if ik == jk else 2*abs(matrix.item())
        result[name+"_gap_meV"] = float(1e3*STEP*gap)
    return result


def vertex(case, root, reps=REPS):
    wave, kb = load_wave(case)
    rho = wave.density()
    ws = None
    if case == "h3s" and reps[0] % 2:
        ws = WignerSeitz(wave.cell, wave.positions, reps, np.array(wave.shape)*reps)
    report = dict(nk=wave.nk, nb=wave.nb, supercell=reps,
                  fermi_eV=wave.fermi, norm_max_error=wave.norm_error,
                  displaced_dft_probes=kb.displaced_dft_probes, equilibrium_dft_runs=1)
    for mode in MODES:
        drho = np.load(root/f"{mode}_deformation.npy")
        dv = nc_local_derivatives(wave.cell, wave.positions, kb.upfs, reps, rho, drho,
                                  ecutrho_Ry=wave.ecutrho_Ry, device="cuda")
        np.save(root/f"{mode}_dv", dv)
        report[mode] = splitting(case, wave, kb, dv, reps, ws)
        print(mode, report[mode])
    save(root/"optical.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("mgb2", "h3s"))
    parser.add_argument("version", choices=("v21", "v22"))
    parser.add_argument("tasks", nargs="+", choices=("density", "validate", "vertex", "dense"))
    parser.add_argument("--larger", action="store_true", help="3×3×2 MgB2 or 3³ H3S")
    args = parser.parse_args()
    if socket.gethostname().startswith("login"):
        raise SystemExit("Use jsub")
    reps = (3, 3, 2 if args.case == "mgb2" else 3) if args.larger else REPS
    root = Path(args.version+("_large" if args.larger else ""))/args.case
    root.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        if task == "density":
            generate(args.case, root, args.version, reps)
        elif task == "validate":
            validate_density(args.case, root)
        elif task == "vertex":
            vertex(args.case, root, reps)
        else:
            from v22_dense import integrate
            integrate(args.case, root, *load_wave(args.case), reps=reps)


if __name__ == "__main__":
    main()

