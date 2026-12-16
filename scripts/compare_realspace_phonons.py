"""Audit OMat24 modes against the existing Route A QE DFPT files.

Retain the direct ph.x mode sums separately from interpolated matdyn output.
No DFPT calculation is launched. No DFPT output enters a predicted mode.
"""
from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy.constants import Boltzmann, electron_volt, h, physical_constants

RY = physical_constants["Rydberg constant times hc in eV"][0]
THZ_MEV = 1e15 * h / electron_volt
MEV_K = electron_volt * 1e-3 / Boltzmann


def simplified_tc(lam, wlog, mu=0.1):
    return wlog / 1.2 * math.exp(-1.04 * (1 + lam) / (lam - mu * (1 + 0.62 * lam)))


def direct_sums(freq, couplings, mu=0.1):
    """Uniform full q mesh, Γ first. Omit its three translations only."""
    w = freq.ravel()[3:] * MEV_K
    lam = couplings.ravel()[3:] / len(freq)
    if not (np.all(w > 0) and np.all(lam >= 0)):
        raise ValueError("Unexpected unstable mode or negative direct coupling")
    total = lam.sum()
    log = np.exp(np.average(np.log(w), weights=lam))
    rms = np.sqrt(np.average(w**2, weights=lam))
    ratio = rms / log
    f1 = (1 + (total / (2.46 * (1 + 3.8 * mu))) ** 1.5) ** (1 / 3)
    f2 = 1 + (ratio - 1) * total**2 / (total**2 + (1.82 * (1 + 6.3 * mu) * ratio)**2)
    tc = simplified_tc(total, log, mu)
    return {"lambda": total, "omega_log_K": log, "omega_rms_K": rms, "Tc_K": tc,
            "f1": f1, "f2": f2, "Tc_ad_K": tc * f1 * f2}


def read_direct(path, tag, qpoints, cell, sigmas):
    """Map every q in a dyn file star to the same representative mode list."""
    lines = (path / f"{tag}.dyn0").read_text().splitlines()
    shape = np.fromstring(lines[0], sep=" ", dtype=int)
    rows = {}
    for ir in range(1, int(lines[1]) + 1):
        dyn = (path / f"{tag}.dyn{ir}").read_text()
        axes = np.loadtxt(io.StringIO(dyn), skiprows=4, max_rows=3)
        if not np.allclose(axes, cell / np.linalg.norm(cell[0]), atol=1e-7):
            raise ValueError("DFPT lattice mismatch")
        points = re.findall(r"q\s*=\s*\(([^)]+)\)", dyn)
        freq = np.array(re.findall(r"freq\s*\(\s*\d+\)\s*=\s*([-\d.]+)\s*\[THz\]", dyn), float)
        ep = (path / "elph_dir" / f"elph.inp_lambda.{ir}").read_text()
        data = ep.split("Gaussian Broadening:")
        if not np.allclose(np.fromstring(data[0].splitlines()[0], sep=" ")[:3],
                           np.fromstring(points[0], sep=" "), atol=1e-6):
            raise ValueError("DFPT mode indexing mismatch")
        if not np.allclose([float(d.split()[0]) for d in data[1:]], sigmas):
            raise ValueError("DFPT sigma mismatch")
        lambdas = np.array([re.findall(r"lambda\(\s*\d+\)=\s*([-\d.]+)", d)
                            for d in data[1:]], float)
        if lambdas.shape != (len(sigmas), len(freq)):
            raise ValueError("Incomplete mode table")
        for line in points:
            q = axes @ np.fromstring(line, sep=" ")
            scaled = shape * q
            if not np.allclose(scaled, scaled.round(), atol=1e-6):
                raise ValueError("DFPT points are not commensurate")
            key = tuple(scaled.round().astype(int) % shape)
            if key in rows and rows[key][2] != ir:
                raise ValueError("Overlapping q stars")
            rows[key] = freq * THZ_MEV, lambdas, ir
    if len(rows) != shape.prod():
        raise ValueError("Incomplete q stars")
    keys = sorted(rows)
    common = np.array([keys.index(tuple(v)) for v in (qpoints * shape).round().astype(int)])
    if not np.allclose(np.array(keys)[common] / shape, qpoints):
        raise ValueError("No exact q match")
    f, lam, rep = zip(*(rows[k] for k in keys))
    return shape.tolist(), np.stack(f), np.stack(lam, axis=1), np.array(rep), common


def compare(path, tag, out):
    modes = dict(np.load(out / f"{tag}_modes.npz"))
    broadening = [line.split() for line in (path / "lambda").read_text().splitlines()
                  if "Broadening" in line]
    widths = [float(line[1]) for line in broadening]
    shape, full, couplings, rep, common = read_direct(
        path, tag, modes["qpoints"], modes["cell"], widths
    )
    dfpt = full[common]
    interp = np.loadtxt(path / f"{tag}.freq.gp")[:, 1:]
    pressures = re.findall(r"total\s+stress.+P=\s*([-\d.]+)", (path / "scf_dense.out").read_text())
    qdense = [int(v) for v in re.findall(r"nk\d\s*=\s*(\d+)", (path / "matdyn.in").read_text())]
    refs = []
    a2f = []
    energies = None
    for i, (line, sigma) in enumerate(zip(broadening, widths)):
        lam, dos, wlog = map(float, (line[3], line[5], line[8]))
        content = (path / f"a2F.dos{i + 1}").read_text()
        data, footer = content.split("lambda =")
        freq, spec = np.loadtxt(io.StringIO(data), usecols=(0, 1), unpack=True)
        if energies is not None and not np.array_equal(freq, energies):
            raise ValueError("Unexpected alpha2F frequency grid")
        energies = freq
        a2f.append(spec)
        iq, im = np.unravel_index(3 + np.argmax(couplings[i].ravel()[3:]), full.shape)
        multiplicity = int(np.sum(rep == rep[iq]))
        largest = couplings[i, iq, im]
        refs.append({
            "sigma_Ry": sigma, "sigma_eV": sigma * RY, "gaussian_std_eV": sigma * RY / np.sqrt(2),
            "dos_per_spin_Ry": dos, "lambda": lam, "omega_log_K": wlog,
            "Tc_K": simplified_tc(lam, wlog), "a2f_footer_lambda": float(footer.split()[0]),
            "direct_222": direct_sums(dfpt, couplings[i, common]),
            "direct_full": direct_sums(full, couplings[i]),
            "largest_direct_mode": {
                "star_file": f"elph.inp_lambda.{rep[iq]}", "star_size": multiplicity,
                "mode_1based": int(im + 1), "energy_meV": full[iq, im],
                "lambda_qnu": largest, "lambda_contribution": largest * multiplicity / len(full),
            },
        })
    e = modes["energies_meV"]
    if not np.all(e[0, :3] == 0):
        raise ValueError("Check acoustic mode indices")
    err = (e - dfpt).ravel()[3:]
    audit = dict(
        source=str(path), pressure_GPa=float(pressures[-1]) / 10, qe_direct_mesh=shape,
        qe_matdyn_mesh=qdense, qe_matdyn_irreducible_q=len(interp),
        qe_matdyn_irreducible_imaginary_modes=int((interp < -0.001).sum()),
        qe_matdyn_min_cm1=interp.min(), qe_direct_min_nontranslation_meV=full.ravel()[3:].min(),
        qpoints=modes["qpoints"].tolist(), dfpt_star_indices=rep[common].tolist(),
        energies_meV=e.tolist(), dfpt_meV=dfpt.tolist(),
        sorted_mae_excl_translations_meV=np.abs(err).mean(),
        sorted_rmse_excl_translations_meV=np.sqrt((err**2).mean()),
        max_displacement_step_change_meV=abs(e - modes["step_check_meV"]).max(),
        gamma_meV_002A=modes["step_check_meV"][0].tolist(),
        num_signed_displacements=len(modes["forces"]),
        softening=[[float(x) if np.isfinite(x) else None for x in row] for row in modes["softening"]],
        references=refs, mu_star=0.1,
        conventions=[
            "DFPT frequencies from *.dynN raw signed THz; one representative per q-star. Sorted comparisons omit the three Gamma translations.",
            "Direct sums use printed ph.x elph.inp_lambda.N mode couplings (4 decimals), uniform q weights and no Gamma translations. Treat degenerate multiplets as sums.",
            "Top-level reference lambda and omega_log_K come from QE lambda file. a2f_footer_lambda is separate and can differ. Tc_K is simplified Allen-Dynes, Tc_ad_K includes f1 and f2.",
            "sigma_eV is the QE Gaussian width; gaussian_std_eV is the standard deviation.",
            "OMat24 frozen energy gradient, central ±0.01 Å, check ±0.02 Å. Symmetrized IFC with projected translations. Positive softening is a relative relaxation magnitude.",
            "SCF mixed derivative is taken at fixed variational shift relative to the geometry-dependent trial. This is a model diagnostic, not an additive correction to OMat24 frequencies.",
        ],
    )
    for key in ("scf_iters", "scf_rms", "max_pcg_relative_residual", "max_adjoint_abs_error",
                "max_force_drift", "checkpoint_sha256", "backbone_sha256"):
        audit[key] = modes[key].item()
    np.savez_compressed(out / f"{tag}.npz", **modes, dfpt_meV=dfpt, dfpt_lambda=couplings[:, common],
                        dfpt_full_meV=full, dfpt_full_lambda=couplings, a2f_meV=energies * RY * 1e3,
                        dfpt_full_qpoints=np.array(list(np.ndindex(*shape))) / shape,
                        dfpt_full_stars=rep, sigma_Ry=widths, a2f=np.array(a2f))
    (out / f"{tag}.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    print(tag, "mae", audit["sorted_mae_excl_translations_meV"], refs[3])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--qe", type=Path, default=Path("../bench_routeA"))
    ap.add_argument("--out", type=Path, default=Path("phonons"))
    args = ap.parse_args()
    compare(args.qe / "MgB2_dfpt", "mgb2", args.out)
    compare(args.qe / "H3S_175GPa_dfpt", "h3s", args.out)
