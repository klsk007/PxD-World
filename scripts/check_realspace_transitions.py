"""Independently check every retained transition on the 2×2×2 q mesh.

Each q is its own inverse modulo a reciprocal vector. The phonon modes
are real in the cell-phase convention, so the two directions must have
conjugate vertices even inside a degenerate multiplet.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def audit(path, report=None):
    if report is None:
        report = json.loads(path.with_suffix(".json").read_text())
    with np.load(path, allow_pickle=False) as data:
        iq, ik, jk, n, m = [data[key] for key in ("iq", "ik", "jk", "n", "m")]
        q, k = data["qpoints"], data["kpoints"]
        energies = data["energies_eV"] - data["fermi_eV"]
        omega = data["frequencies_meV"] / 1000
        valid = data["included_qnu"]
        total, smooth = data["g_eV"], data["local_g_eV"]
        widths, stored = data["sigma_eV"], data["delta_delta_eV_minus2"]
    np.testing.assert_allclose(2*q, np.rint(2*q), atol=1e-10)
    wrap = k[ik] + q[iq] - k[jk]
    np.testing.assert_allclose(wrap, np.rint(wrap), rtol=0, atol=1e-7)
    rows = list(zip(iq, ik, jk, n, m))
    index = dict(zip(rows, range(len(iq))))
    if len(rows) != len(index):
        raise ValueError(f"Duplicate transition in {path}")
    reverse = np.array([index[(i, b, a, y, x)] for i, a, b, x, y in rows])
    # All band pairs within the window should be present for every (q,k).
    counts = np.sum(abs(energies) <= report["fermi_window_eV"], axis=1)
    mesh = round(len(k)**(1/3))
    addresses = {tuple(np.rint(mesh*point).astype(int) % mesh): i for i, point in enumerate(k)}
    if len(addresses) != mesh**3 or len(k) != mesh**3:
        raise ValueError("Expected a complete cubic electronic mesh")
    expected = np.array([[c * counts[addresses[tuple(np.rint(mesh*(ki+qi)).astype(int) % mesh)]]
                          for c, ki in zip(counts, k)] for qi in q])
    observed = np.zeros_like(expected)
    np.add.at(observed, (iq, ik), 1)
    np.testing.assert_array_equal(observed, expected)
    summary = dict(rows=len(rows), mode_elements=int(total.size),
                   included_mode_elements=int(valid[iq].sum()))
    for branch, g, result in [("full", total, report), ("local", smooth, report["local"])]:
        hermitian = float(np.max(np.abs(g - g[reverse].conj())))
        magnitude = float(np.max(np.abs(abs(g) - abs(g[reverse]))))
        if hermitian > 1.e-10 or np.any(g[~valid[iq]]):
            raise ValueError(f"Reciprocity or mode mask failure in {path}")
        errors, moments = [], []
        for s, width in enumerate(widths):
            row = result["results"][s]
            # Independent Gaussian recomputation using a conventional normal
            # distribution with standard deviation width/sqrt(2).
            sd = width / np.sqrt(2)
            delta = np.exp(-0.5 * (energies / sd)**2) / (np.sqrt(2*np.pi) * sd)
            dd = delta[ik, n] * delta[jk, m]
            np.testing.assert_allclose(dd, stored[:, s], rtol=1.e-10, atol=1.e-20)
            weight = np.zeros_like(omega)
            np.add.at(weight, iq, dd[:, None] * abs(g)**2)
            weight *= 2 / delta.sum()
            weight[valid] /= omega[valid]
            errors.append(float(abs(weight - np.array(row["lambda_qnu"])).max()))
            errors.append(float(abs(weight.sum() / len(q) - row["lambda_epc"])))
            logw = np.average(np.log(omega[valid]), weights=weight[valid])
            moments.append(float(abs(1000*np.exp(logw) - row["omega_log_meV"])))
        if max(errors) > 1.e-9 or max(moments) > 1.e-9:
            raise ValueError(f"Spectral sum failure in {path}")
        summary[branch] = dict(max_reciprocity_eV=hermitian, max_abs_g_difference_eV=magnitude,
                               max_lambda_error=max(errors), max_omega_log_error_meV=max(moments))
    return summary


if __name__ == "__main__":
    results = {}
    for case in ("mgb2", "h3s"):
        for mode in ("converged", "frozen_trial"):
            bases = [mode, "scf"]
            if mode == "converged":
                bases += ["converged_k12", "converged_k16", "converged_k24"]
            for basis in bases:
                source = Path(case, f"{mode}_{basis}.npz")
                results[str(source)] = audit(source)
                print(source, results[str(source)], flush=True)
    Path("transition_audit.json").write_text(json.dumps(results, indent=2, allow_nan=False))
