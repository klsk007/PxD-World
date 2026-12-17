"""Frozen OMat24 relaxation/IFCs and paired v2.2 Gamma softening.

Run from the benchmark root with the repository's src on PYTHONPATH.
Each shard handles a disjoint slice of sorted CIF paths. Results are
committed by atomic rename and validated by hash when resuming.
"""
from argparse import ArgumentParser
from datetime import datetime, timezone
import gc
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import socket
import time
import traceback

import numpy as np
import torch
from ase import units
from ase.calculators.calculator import Calculator, all_changes
from ase.filters import FrechetCellFilter
from ase.io import read, write
from ase.optimize import BFGS
from ase.stress import full_3x3_to_voigt_6_stress
from scipy.spatial import cKDTree

from pxd_epc import AnalyticalPhysicalBasisDecoder, PxDSCFModel
from pxd_epc.backbone import OMAT_SHA256
from pxd_epc.realspace_phonons import (
    MEV_PER_SQRT_EV_AMU_A2, finite_displacement_phonons,
    frozen_backbone_forces, mode_softening,
)

V22 = "14ba582eaf353ecaf6d6fa83b95f42bbf0eb193d4502da21a8f2e552218e839b"
REP = (2, 2, 2)
DENSE = (6, 6, 6)
LIMIT = -0.5


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class FrozenOMat(Calculator):
    """Differentiate the frozen OMat24 energy alone at fixed fractional sites."""
    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(self, backbone):
        super().__init__()
        self.net = backbone

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        torch.manual_seed(42)
        z = torch.tensor(atoms.numbers, dtype=torch.long, device="cuda")
        x = torch.tensor(atoms.positions, dtype=torch.float32, device="cuda", requires_grad=True)
        cell = torch.tensor(atoms.cell.array, dtype=x.dtype, device="cuda")
        deform = torch.eye(3, device="cuda", dtype=x.dtype, requires_grad=True)
        energy = self.net(z, x @ deform, cell @ deform)[0]
        gradient, virial = torch.autograd.grad(energy, (x, deform))
        stress = virial.detach().cpu().double().numpy() / atoms.get_volume()
        self.results = dict(energy=energy.item(), free_energy=energy.item(),
                            forces=-gradient.detach().cpu().double().numpy(),
                            stress=full_3x3_to_voigt_6_stress(stress))


def ws_modes(atoms, modes, grid=DENSE):
    """Interpolate a symmetrized IFC with the cell-only Bloch phase.

    Average over all supercell origins and shortest images for each basis
    pair. Project only rigid translations from the full mass-weighted IFC.
    Check every commensurate mode against the direct supercell result.
    """
    n = len(atoms)
    site, images, phi = (modes[key] for key in ("site", "images", "phi"))
    mass = atoms.get_masses()[site]
    nsc = len(site)
    scale = np.sqrt(mass.repeat(3))
    mat = (phi + phi.T) / (2 * np.outer(scale, scale))
    rigid = np.kron(np.sqrt(mass[:, None]/mass.sum()), np.eye(3))
    internal = np.eye(3*nsc) - rigid @ rigid.T
    blocks = (internal @ mat @ internal).reshape(nsc, 3, nsc, 3).transpose(0, 2, 1, 3)
    cell = atoms.cell.array
    sc = cell * np.array(REP)[:, None]
    trans = (images[None] - images[:, None]).reshape(-1, 3)
    x = atoms.positions[site]
    delta = (x[None] - x[:, None]).reshape(-1, 3) + trans @ cell
    inv = np.linalg.inv(sc)
    base = np.rint(delta @ inv).astype(int)
    rem = delta - base @ sc
    # Cauchy-Schwarz bound on every coordinate in fractional space.
    tol = 1e-6
    radius = np.linalg.norm(rem, axis=1).max() + tol
    bound = np.floor(.5 + radius * np.linalg.norm(inv, axis=0)).astype(int)
    offsets = np.array(list(product(*(range(-b, b+1) for b in bound))))
    tree = cKDTree(offsets @ sc)
    ties = tree.query_ball_point(rem, tree.query(rem)[0] + tol)
    counts = np.array([len(t) for t in ties])
    ids = np.repeat(np.arange(len(rem)), counts)
    shifts = trans[ids] - (base[ids] + offsets[np.concatenate(ties).astype(int)]) * REP
    unique, rev = np.unique(shifts, axis=0, return_inverse=True)
    table = np.zeros((len(unique), n, n, 3, 3))
    np.add.at(table, (rev.ravel(), site[ids // nsc], site[ids % nsc]),
              blocks.reshape(-1, 3, 3)[ids] / (counts[ids, None, None] * np.prod(REP)))
    iq = np.array(list(np.ndindex(*grid)))
    q = iq / grid
    phases = np.exp((2j*np.pi) * (q @ unique.T))
    dyn = (phases @ table.transpose(0, 1, 3, 2, 4).reshape(len(unique), -1))
    dyn = dyn.reshape(len(q), 3*n, 3*n)
    np.testing.assert_allclose(dyn, dyn.conj().transpose(0, 2, 1), atol=1e-9)
    partner = np.ravel_multi_index((-iq % grid).T, grid)
    np.testing.assert_allclose(dyn, dyn[partner].conj(), atol=1e-9)
    dyn[partner == np.arange(len(q))] = dyn[partner == np.arange(len(q))].real
    w2, e = np.linalg.eigh((dyn + dyn.conj().transpose(0, 2, 1))/2)
    other = partner < np.arange(len(q))
    e[other] = e[partner[other]].conj()
    w2[other] = w2[partner[other]]
    np.testing.assert_allclose(dyn @ e, e * w2[:, None, :], atol=1e-9)
    w2[abs(w2) < 1e-12] = 0.
    energies = np.sign(w2) * np.sqrt(np.abs(w2)) * MEV_PER_SQRT_EV_AMU_A2
    direct = np.ravel_multi_index(np.rint(modes["qpoints"] * grid).astype(int).T, grid)
    defect = float(abs(energies[direct] - modes["energies_meV"]).max())
    if defect >= 1e-5:
        raise ValueError(f"Commensurate mode mismatch {defect} meV")
    # Move the Gamma translations first even when optical modes are unstable.
    perm = gamma_order(energies)
    energies[0] = energies[0, perm]
    e[0] = e[0][:, perm]
    return dict(qpoints=q, energies_meV=energies, mesh=grid, masses=atoms.get_masses(),
                eigenvectors=e.transpose(0, 2, 1).reshape(len(q), 3*n, n, 3),
                positions=atoms.positions, cell=cell, symbols=np.array(atoms.get_chemical_symbols()),
                commensurate_max_error_meV=defect)


def gamma_order(energies):
    """ASR gives three exact Gamma zeros. Preserve every negative mode."""
    zero = np.flatnonzero(energies[0] == 0)
    if len(zero) < 3 or not np.isfinite(energies).all():
        raise ValueError("Invalid spectrum or missing Gamma translations")
    return np.r_[zero[:3], np.delete(np.arange(energies.shape[1]), zero[:3])]


def screen(cif, folder, model, row):
    timings = row["timings_s"]
    t0 = time.monotonic()
    atoms = read(cif, format="cif")
    atoms.info.clear()
    atoms.calc = FrozenOMat(model.backbone)
    row.update(nsites=len(atoms), formula=atoms.get_chemical_formula(),
               initial_volume_A3=atoms.get_volume(), target_pressure_GPa=0.)
    filt = FrechetCellFilter(atoms, scalar_pressure=0.)
    opt = BFGS(filt, maxstep=.075, logfile=str(folder / "relax.log"))
    ok = opt.run(fmax=.008, steps=500)
    fmax = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
    cellmax = float(np.linalg.norm(filt.get_forces(), axis=1).max())
    stress = atoms.get_stress(voigt=False) / units.GPa
    row.update(pressure_GPa=float(-np.trace(stress)/3), stress_GPa=stress.tolist(),
               volume_A3=atoms.get_volume(), energy_eV=atoms.get_potential_energy(),
               fmax_eV_A=fmax, filter_fmax_eV_A=cellmax, iterations=opt.nsteps,
               converged=bool(ok and fmax < .01 and cellmax < .01))
    timings["relax"] = time.monotonic() - t0
    if not row["converged"]:
        return "unconverged"
    atoms.calc = None
    # Keep the same images for each displacement, q phase, and equilibrium SCF.
    for ext in ("traj", "extxyz", "cif"):
        write(folder / ("relaxed." + ext), atoms, format=ext)
    t0 = time.monotonic()
    modes = finite_displacement_phonons(
        atoms, lambda a: frozen_backbone_forces(model, a), repeats=REP, step=.01)
    np.savez_compressed(folder / "modes.npz", **modes, cell=atoms.cell.array, mesh=REP,
                        positions=atoms.positions, symbols=atoms.get_chemical_symbols())
    energies = modes["energies_meV"]
    perm = gamma_order(energies)
    coarse_min = float(min(energies[0, perm[3:]].min(initial=np.inf), energies[1:].min()))
    row.update(qpoints=modes["qpoints"].tolist(), energies_meV=energies.tolist(),
               commensurate_min_meV=coarse_min, commensurate_stable=coarse_min >= LIMIT,
               max_force_drift_eV_A=float(modes["max_force_drift"]),
               n_displacements=len(modes["displacements"]), displacement_A=.01,
               repeats=REP, dense_q_mesh=DENSE, threshold_meV=LIMIT)
    timings["phonons"] = time.monotonic() - t0
    t0 = time.monotonic()
    dense = ws_modes(atoms, modes)
    band = dense["energies_meV"]
    iq, im = np.unravel_index(3 + np.argmin(band.ravel()[3:]), band.shape)
    minimum = float(band[iq, im])
    row.update(min_nontranslation_meV=minimum, min_q=dense["qpoints"][iq].tolist(),
               min_branch_1based=int(im)+1, count_below_limit=int((band < LIMIT).sum()),
               commensurate_max_error_meV=dense["commensurate_max_error_meV"],
               dynamically_stable=bool(min(coarse_min, minimum) >= LIMIT))
    timings["interpolation"] = time.monotonic() - t0
    if not row["dynamically_stable"]:
        return "unstable"
    np.savez_compressed(folder / "dense_modes.npz", **dense)
    # Gamma is periodic on the original cell. Its optical modes come from
    # the 2x2x2 IFC and are projected on the original-cell electronic form.
    gamma = {k: modes[k][:1] for k in ("energies_meV", "qpoints", "eigenvectors")}
    gamma["masses"] = modes["masses"]
    torch.manual_seed(42)
    t0 = time.monotonic()
    ratios, diagnostics = mode_softening(model, atoms, gamma, repeats=(1, 1, 1))
    timings["softening"] = time.monotonic() - t0
    optical = perm[3:]
    positive = optical[energies[0, optical] > 0.]
    if not len(positive) or not np.isfinite(ratios[0, positive]).all():
        raise ValueError("Undefined Gamma optical average")
    omega = float(np.exp(np.log(energies[0, positive]).mean()))
    mean = float(ratios[0, positive].mean())
    row.update(gamma_softening=[float(v) if np.isfinite(v) else None for v in ratios[0]],
               softening_diagnostics=diagnostics, n_positive_optical=len(positive),
               n_omitted_optical=len(optical)-len(positive), softening_mean=mean,
               softening_optical=mean, omega_opt_meV=omega, score=mean * omega)
    return "stable"


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--cifs", type=Path, default=Path("cifs"))
    ap.add_argument("--out", type=Path, default=Path("gpu"))
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/PxD-World-v22-Paired-SADL.pt"))
    ap.add_argument("--omat", type=Path, default=Path.home() / "running/eqv3_nep_v1/omat24_gradient.pt")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--ids", nargs="+")
    args = ap.parse_args()
    if "login" in socket.gethostname().lower():
        raise SystemExit("Submit with jsub -q gpu")
    if not 0 <= args.index < args.shards:
        ap.error("Require 0 <= index < shards")
    paths = ([args.cifs / (tag + ".cif") for tag in args.ids] if args.ids
             else sorted(args.cifs.glob("*.cif")))
    if not paths:
        ap.error("No input CIFs")
    t0 = time.monotonic()
    if digest(args.checkpoint) != V22:
        raise ValueError("Expected paired v2.2 checkpoint")
    model = PxDSCFModel.from_checkpoint(args.checkpoint, eqv3_checkpoint=args.omat,
                                        strict_eqv3_sha256=True, device="cuda")
    model.eval().requires_grad_(False)
    assert isinstance(model.decoder, AnalyticalPhysicalBasisDecoder)
    assert model.scf_layer.physical_basis is model.decoder and not list(model.decoder.parameters())
    torch.cuda.synchronize()
    provenance = dict(script_sha256=digest(__file__), checkpoint_sha256=V22, backbone_sha256=OMAT_SHA256,
                      decoder_parameters=0, dft_calls=0, seed=42, device=torch.cuda.get_device_name(),
                      hostname=socket.gethostname(), job_id=os.getenv("LSB_JOBID") or os.getenv("JCS_JOBID"),
                      initialization_s=time.monotonic()-t0)
    print(provenance, flush=True)
    for cif in paths[args.index::args.shards]:
        folder = args.out / cif.stem
        folder.mkdir(parents=True, exist_ok=True)
        result = folder / "result.json"
        input_hash = digest(cif)
        if result.exists():
            prev = json.loads(result.read_text())
            if (prev["status"] in ("stable", "unstable")
                    and prev["input_sha256"] == input_hash
                    and prev["script_sha256"] == provenance["script_sha256"]
                    and all((folder/name).is_file() and digest(folder/name) == value
                            for name, value in prev["files_sha256"].items())):
                print("resume", cif.stem, prev["status"], flush=True)
                continue
        print("start", cif.stem, flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()
        row = dict(**provenance, id=cif.stem, input_sha256=input_hash, timings_s={},
                   start_utc=datetime.now(timezone.utc).isoformat())
        try:
            row["status"] = screen(cif, folder, model, row)
            torch.cuda.synchronize()
        except Exception:
            row.update(status="error", error=traceback.format_exc())
            print(row["error"], flush=True)
        files = ["relax.log"]
        if row.get("converged"):
            files.extend(["relaxed.cif", "relaxed.traj", "relaxed.extxyz", "modes.npz"])
        if row.get("dynamically_stable"):
            files.append("dense_modes.npz")
        row.update(peak_gpu_GB=torch.cuda.max_memory_allocated()/1e9,
                   elapsed_s=time.monotonic()-t0, end_utc=datetime.now(timezone.utc).isoformat(),
                   files_sha256={f:digest(folder/f) for f in files if (folder/f).is_file()})
        tmp = result.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, allow_nan=False, indent=2) + "\n")
        tmp.replace(result)
        print("done", cif.stem, row["status"], row.get("score"), row["elapsed_s"], flush=True)


if __name__ == "__main__":
    main()
