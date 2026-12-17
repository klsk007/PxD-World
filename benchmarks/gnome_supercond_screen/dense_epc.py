"""Single-equilibrium-SCF v2.2 EPC for a screened metallic GNoME structure.

Run via jsub from the benchmark directory with src and scripts on PYTHONPATH.
The --verify mode works offline on the downloaded spectra, Cartesian tensors
and modes. Nothing here launches an electronic structure executable.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import socket
from time import perf_counter

from ase.io import read
import numpy as np
from scipy.constants import atomic_mass, electron_volt, hbar
import torch

from pxd_epc import realspace_epc as epc
import v22_dense

CHECKPOINT = "14ba582eaf353ecaf6d6fa83b95f42bbf0eb193d4502da21a8f2e552218e839b"
REPS = (2, 2, 2)
MESH = (6, 6, 6)
SIGMA_MRY = [15, 20, 25]
WIDTHS = np.asarray(SIGMA_MRY) * v22_dense.RY / 1000
MU = .10
STEP = .01


def digest(path):
    h = sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def deformation_response(atoms, shape, checkpoint):
    """Model-only central differences of the neutral deformation density.

    The native decoder parity test in reconstruct_both evaluates both arms.
    Only the converged variational arm is used in the electronic vertex.
    """
    from train_pxd_world_v21_dft1616 import load_eval, predict_coeff
    from eval_pxd_world_v21_dft1616 import reconstruct_both

    if digest(checkpoint) != CHECKPOINT:
        raise ValueError("Wrong v2.2 checkpoint")
    model = load_eval(checkpoint, "cuda")
    if sum(p.numel() for p in model.decoder.parameters()) != 0:
        raise ValueError("Analytical decoder required")
    sc = atoms.repeat(REPS)
    volume = sc.get_volume()
    grid = tuple(np.asarray(shape)*REPS)
    response = np.empty((3*len(atoms), *grid))
    pairs = []
    for i in range(len(response)):
        densities, logs = [], {}
        for sign in (1, -1):
            pert = sc.copy()
            pert.positions[i//3, i%3] += sign*STEP
            torch.manual_seed(1616)
            out = predict_coeff(model, pert)
            coeff, info = out["converged"]
            if not info["scf_converged"]:
                raise RuntimeError("PxD variational solve did not converge")
            rows, parity = reconstruct_both(model.decoder, pert, grid, [coeff, out["frozen_trial"][0]])
            densities.append(rows[0])
            logs[str(sign)] = dict(info, decoder_parity_max_e_A3=parity)
        response[i], integral = epc.deformation(*densities, STEP, volume)
        pairs.append(dict(component=i, charge_before_projection_e_A=integral, signed=logs))
        print("model displacement pair", i+1, "/", len(response), flush=True)
    charge = abs(response.mean(axis=(1, 2, 3))*volume).max()
    if not charge < 1e-7:
        raise ValueError(f"Nonneutral deformation response {charge}")
    return response, dict(
        checkpoint_sha256=CHECKPOINT, decoder_parameters=0, arm="converged",
        step_A=STEP, supercell=REPS, model_evaluations=2*len(response), pairs=pairs,
        max_charge_error_e_A=float(charge), response_sha256=sha256(response).hexdigest(),
    )


def check_modes(modes):
    q = np.array(list(np.ndindex(*MESH)))/MESH
    np.testing.assert_allclose(modes["qpoints"], q, atol=1e-10)
    freq = modes["energies_meV"]
    np.testing.assert_allclose(freq[0, :3], 0., atol=1e-5)
    if not np.isfinite(freq).all() or freq.ravel()[3:].min() < -.5:
        raise ValueError("Unstable dense phonon mesh")
    rev = np.ravel_multi_index(np.rint(-q*MESH).astype(int).T, MESH, mode="wrap")
    np.testing.assert_allclose(freq[rev], freq, atol=1e-5)


def project(tensor, modes):
    """Validate the projection independently from the complex Cartesian tensor."""
    check_modes(modes)
    np.testing.assert_allclose(tensor["qpoints"], modes["qpoints"])
    np.testing.assert_allclose(tensor["widths"], WIDTHS)
    gram = tensor["gram"][0]
    dos = tensor["dos"]
    if (dos <= 0).any() or np.linalg.eigvalsh(gram).min() < -1e-8:
        raise ValueError("Nonpositive DOS or indefinite Gram tensor")
    data = v22_dense.project(gram, tensor["joint"], modes, dos, widths=WIDTHS, mu=MU)
    freq = modes["energies_meV"]
    nq, nm = freq.shape
    e = modes["eigenvectors"].reshape(nq, nm, nm) / np.sqrt(modes["masses"].repeat(3))
    valid = np.array(data["included_qnu"])
    data.update(qpoints=modes["qpoints"].tolist(), q_weight=1/nq, mu_star=MU,
                stick_units="meV including q weight", min_energy_meV=.1,
                sigma_definition="exp(-(E/sigma)^2)/(sqrt(pi)*sigma)")
    for j, row in enumerate(data["results"]):
        raw = np.einsum("qni,qij,qnj->qn", e.conj(), gram[j], e).real
        direct = raw*hbar**2*1e26/(atomic_mass*electron_volt*dos[j])
        direct[~valid] = 0.
        direct[valid] /= freq[valid]**2
        sticks = np.array(row["alpha2F_weights_meV_qnu"])
        np.testing.assert_allclose(direct, row["lambda_qnu"], rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(sticks, direct*freq/(2*nq), rtol=1e-8, atol=1e-12)
        weights = 2*sticks[valid]/freq[valid]
        lam = weights.sum()
        np.testing.assert_allclose(lam, row["lambda_epc"], rtol=1e-9)
        if lam > 0:
            log_mean = np.exp(weights @ np.log(freq[valid])/lam)
            rms = np.sqrt(weights @ freq[valid]**2/lam)
            for key, value in epc.allen_dynes(lam, log_mean, rms, MU).items():
                np.testing.assert_allclose(value, row[key], rtol=1e-8, atol=1e-10)
        row.update(sigma_mRy=SIGMA_MRY[j], gaussian_fermi_eV=float(tensor["levels"][j]),
                   lambda_below_5meV=float(direct[freq < 5].sum()/nq),
                   lambda_below_10meV=float(direct[freq < 10].sum()/nq),
                   max_single_q_contribution=float(direct.sum(axis=1).max()/nq))
    return data


def reduced(data):
    return [{k: v for k, v in row.items() if not isinstance(v, list)} for row in data["results"]]


def run(root, name, checkpoint):
    start = perf_counter()
    utc = datetime.now(timezone.utc).isoformat()
    gpu, qe, out = [root/sub/name for sub in ("gpu", "qe", "dense")]
    gate = json.loads((qe/"result.json").read_text(encoding="utf8"))
    if not gate["converged"] or not gate["metallic"]:
        raise ValueError("Only converged metallic SCFs enter the dense calculation")
    out.mkdir(parents=True, exist_ok=True)
    saved = qe/"out/eq.save"
    atoms = read(gpu/"relaxed.traj")
    modes_path = gpu/"dense_modes.npz"
    with np.load(modes_path) as f:
        modes = dict(f)
    check_modes(modes)
    wave = epc.QEWave(saved)
    np.testing.assert_array_equal(wave.symbols, modes["symbols"])
    np.testing.assert_array_equal(wave.symbols, atoms.get_chemical_symbols())
    np.testing.assert_allclose(atoms.get_masses(), modes["masses"])
    np.testing.assert_allclose(atoms.positions, modes["positions"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(atoms.cell, modes["cell"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(wave.cell, modes["cell"], atol=1e-6, rtol=0)
    offset = (wave.positions-atoms.positions) @ np.linalg.inv(wave.cell)
    np.testing.assert_allclose(offset, np.rint(offset), atol=5e-7, rtol=0)
    k = np.rint(wave.kpoints*MESH).astype(int)
    np.testing.assert_allclose(wave.kpoints*MESH, k, atol=1e-7, rtol=0)
    if len(np.unique(k % MESH, axis=0)) != wave.nk or wave.nk != np.prod(MESH):
        raise ValueError("Wrong electronic mesh")
    pp_paths = {s: saved/f"{s}.upf" for s in sorted(set(wave.symbols))}
    pseudo = {s: epc.NCUPF.read(p) for s, p in pp_paths.items()}
    if any(pp.element != s for s, pp in pseudo.items()):
        raise ValueError("Pseudopotential species mismatch")
    # All perturbations and projections use the displacements' home-cell images.
    pos = atoms.positions
    kb = epc.KBCorrection(wave, pos, [pseudo[s] for s in wave.symbols])
    np.testing.assert_allclose(sum(pp.zval for pp in kb.upfs), wave.nelec)
    rho = wave.density()
    levels, dos, use, _ = v22_dense.integration_weights(wave, WIDTHS, None)
    for i, sigma in enumerate(SIGMA_MRY):
        row, = [d for d in gate["dos"] if d["sigma_mRy"] == sigma]
        np.testing.assert_allclose(dos[i], row["dos_per_spin_eV"], rtol=1e-6)
        np.testing.assert_allclose(levels[i], row["gaussian_fermi_eV"], atol=1e-6)
    print(name, "FFT", wave.shape, "DOS/spin", dos, "selected states", int(use.sum()), flush=True)
    t1 = perf_counter()
    drho, audit = deformation_response(atoms, wave.shape, checkpoint)
    torch.cuda.empty_cache()
    save(out/"density.json", audit)
    t2 = perf_counter()
    dv = epc.nc_local_derivatives(wave.cell, pos, kb.upfs, REPS, rho, drho,
                                  ecutrho_Ry=wave.ecutrho_Ry, device="cuda")
    del drho
    t3 = perf_counter()
    ws = epc.WignerSeitz(wave.cell, pos, REPS, dv.shape[1:])
    t4 = perf_counter()
    tensor = v22_dense.gram_matrix(wave, ws, [dv], modes["qpoints"], kb, widths=WIDTHS)
    del ws, dv
    t5 = perf_counter()
    cart = out/"cartesian.npz"
    np.savez_compressed(cart, **tensor)
    data = project(tensor, modes)
    save(out/"spectra.json", data)
    report = dict(
        id=name, status="complete", started_utc=utc, host=socket.gethostname(),
        device=torch.cuda.get_device_name(), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        checkpoint_sha256=CHECKPOINT, decoder_parameters=0, model_evaluations=audit["model_evaluations"],
        step_A=STEP, equilibrium_dft_runs=1, displaced_dft_probes=kb.displaced_dft_probes,
        wannier90_runs=0, dfpt_runs=0, nk=wave.nk, nb=wave.nb, kmesh=MESH, qmesh=MESH,
        supercell=REPS, mu_star=MU, sigma_mRy=SIGMA_MRY, pw_fermi_eV=wave.fermi,
        fft_grid=wave.shape, ecutrho_Ry=wave.ecutrho_Ry, fermi_window_sigma=5,
        highest_band_in_window=bool(use[:, -1].any()), states_in_window=int(use.sum()),
        transition_filter_eV_minus2=1e-14, wave_norm_max_error=wave.norm_error,
        max_charge_error_e_A=audit["max_charge_error_e_A"],
        omitted_nontranslations=data["omitted_nontranslations"],
        min_nontranslational_meV=float(modes["energies_meV"].ravel()[3:].min()),
        fold_max_error_eV_A=float(tensor["fold_max_error_eV_A"]),
        reciprocity_max_error_A_minus2=float(tensor["reciprocity_max_error_A_minus2"]),
        upf_sha256={s: digest(p) for s, p in pp_paths.items()},
        qe_xml_sha256=digest(saved/"data-file-schema.xml"), modes_sha256=digest(modes_path),
        script_sha256=digest(__file__), engine_sha256=digest(epc.__file__),
        integration_sha256=digest(v22_dense.__file__), density_sha256=digest(out/"density.json"),
        cartesian_sha256=digest(cart), spectra_sha256=digest(out/"spectra.json"), results=reduced(data),
    )
    end = perf_counter()
    report["timings_s"] = dict(load=t1-start, deformation=t2-t1, local_vertex=t3-t2,
                               wigner_seitz=t4-t3, gram_with_KB=t5-t4,
                               projection_and_export=end-t5, total=end-start)
    save(out/"result.json", report)
    print(report["results"], report["timings_s"], flush=True)


def verify(root, name):
    out = root/"dense"/name
    modes = root/"gpu"/name/"dense_modes.npz"
    report = json.loads((out/"result.json").read_text(encoding="utf8"))
    for key, path in [("modes", modes), ("cartesian", out/"cartesian.npz"),
                      ("density", out/"density.json"), ("spectra", out/"spectra.json")]:
        if report[key+"_sha256"] != digest(path):
            raise ValueError(f"Checksum failure for {path}")
    with np.load(out/"cartesian.npz") as tensor, np.load(modes) as phonons:
        fresh = project(tensor, phonons)
    data = json.loads((out/"spectra.json").read_text(encoding="utf8"))
    if reduced(data) != report["results"] or report["checkpoint_sha256"] != CHECKPOINT:
        raise ValueError("Inconsistent results or checkpoint")
    for key in ("frequencies_meV", "qpoints", "included_qnu"):
        np.testing.assert_allclose(data[key], fresh[key])
    for old, new in zip(data["results"], fresh["results"], strict=True):
        for k, value in new.items():
            if isinstance(value, dict):
                for sub, v in value.items():
                    np.testing.assert_allclose(old[k][sub], v, rtol=1e-8, atol=1e-10)
            else:
                np.testing.assert_allclose(old[k], value, rtol=1e-8, atol=1e-10)
    print(name, "verified dense spectra, projections and moments")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("../v22/train/PxD-World-v22-Paired-SADL.pt"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    for name in args.names:
        if args.verify:
            verify(args.root, name)
        else:
            if "login" in socket.gethostname().lower() or not torch.cuda.is_available():
                raise SystemExit("Use jsub -q gpu on a compute node")
            run(args.root, name, args.checkpoint)
