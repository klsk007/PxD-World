"""Assemble the numerical report on the cluster. Export no POTCAR or wavefunctions."""
from pathlib import Path
import hashlib
import json
import shutil

import numpy as np

from check_realspace_transitions import audit

DEST = Path("results")
CASES = ("mgb2", "h3s")
MODES = ("converged", "frozen_trial")
WIDTH = 3   # 0.020 Ry, not selected by agreement with any experimental Tc
MAIN = "converged_converged_k24"


def read(path):
    return json.loads(Path(path).read_text())


def put(name, data):
    (DEST / name).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")


def compare(case, model, gamma, folded, method):
    if case == "mgb2":
        observed = gamma["scf"]["blocks"][0]["mean_gap_meV"]
        fixed = gamma[method]["blocks"][0]["mean_gap_meV"]
        local, total = [model["optical"][k]["linear_gaps_meV"][0] for k in ("local", "paw")]
    else:
        check = model["optical"]["folded"]
        np.testing.assert_allclose(check["displacement"], folded["displacement"], atol=1e-9)
        observed = 1000*folded["results"]["scf"]["splitting_eV"]
        fixed = 1000*folded["results"][method]["splitting_eV"]
        local, total = [2000*folded["step_A"]*check[k] for k in ("local_eV_A", "paw_eV_A")]
    return dict(scf_meV=observed, icharg11_meV=fixed, smooth_meV=local, paw_meV=total,
                paw_minus_scf_meV=total-observed, paw_minus_icharg11_meV=total-fixed,
                icharg11_minus_scf_meV=fixed-observed, paw_vs_scf_percent=(total/observed-1)*100,
                smooth_vs_scf_percent=(local/observed-1)*100)


def summary_row(run, index):
    total, local = (x["results"][index] for x in (run, run["local"]))
    return dict(k_mesh=round(run["nk"]**(1/3)), sigma_eV=total["sigma_eV"],
                lambda_epc=total["lambda_epc"], omega_log_K=total["omega_log_K"],
                tc_allen_dynes_K=total["tc_allen_dynes_K"], tc_mcmillan_K=total["tc_mcmillan_K"],
                lambda_local=local["lambda_epc"], lambda_nonlocal=total["lambda_epc_nonlocal"],
                lambda_cross=total["lambda_epc_cross"],
                lambda_from_gamma=sum(total["lambda_qnu"][0])/len(run["qpoints"]),
                softening_gamma=total["softening"]["gamma"], softening_optical=total["softening"]["optical"])


def collect(case, audit_rows):
    root = Path(case)
    ref = read(f"phonons/{case}.json")
    gamma = read(root / "gamma.json")
    folded = read(root / "folded.json") if case == "h3s" else None
    potential = read(root / "potential.json")
    density = read(root / "density/audit.json")
    checks = {b: read(root / "operators" / b / "checks.json") for b in MODES}
    runs, controls, hashes = {}, {}, {}
    for mode in MODES:
        bases = [mode, "scf"]
        if mode == "converged":
            bases += [f"converged_k{n}" for n in (12, 16, 24)]
        for basis in bases:
            label = f"{mode}_{basis}"
            data = root / f"{label}.npz"
            audit_rows[data.as_posix()] = audit(data)
            name = f"g/{case}_{label}.npz"
            shutil.copyfile(data, DEST / name)
            hashes[name] = hashlib.sha256(data.read_bytes()).hexdigest()
            electronic = read(root / basis / "eq/complete.json")
            row = read(root / f"{label}.json")
            if row["n_imaginary_below_cutoff"] or np.count_nonzero(row["included_qnu"]) != len(ref["qpoints"])*len(ref["energies_meV"][0])-3:
                raise ValueError("Unexpected unstable or excluded mode")
            np.testing.assert_allclose(row["frequencies_meV"], ref["energies_meV"], atol=1e-9)
            np.testing.assert_allclose([s["sigma_eV"] for s in row["results"]],
                                       [s["sigma_eV"] for s in ref["references"][:5]])
            row.update(g_file=name, equilibrium_manifest=electronic)
            runs[label] = row
        controls[mode] = compare(case, runs[f"{mode}_{mode}"], gamma, folded, mode)
    shutil.copyfile(root / "potential.npz", DEST / f"source_data/{case}_potential.npz")
    for ext in ("json", "npz"):
        filename = f"phonons/{case}.{ext}"
        shutil.copyfile(filename, DEST / filename)
    primary = summary_row(runs[MAIN], WIDTH)
    reference = ref["references"][WIDTH]
    delta = {}
    for key in ["direct_222", "direct_full"]:
        r = reference[key]
        delta[key] = dict(lambda_epc=primary["lambda_epc"]-r["lambda"],
                          omega_log_K=primary["omega_log_K"]-r["omega_log_K"],
                          tc_allen_dynes_K=primary["tc_allen_dynes_K"]-r["Tc_ad_K"])
    summary = dict(
        primary=primary, dfpt=reference, prediction_minus_dfpt=delta,
        qe_pressure_GPa=ref["pressure_GPa"], vasp_pressure_GPa=gamma["scf"]["pressure_GPa"],
        phonon_sorted_mae_meV=ref["sorted_mae_excl_translations_meV"],
        smearing=[summary_row(runs[MAIN], i) for i in range(5)],
        sampling_and_ablations={k: summary_row(x, WIDTH) for k, x in runs.items()},
        potential={k: {metric: potential["branches"][k][metric] for metric in
                       ["python_vs_locpot", "python_vs_scf", "locpot_vs_scf"]} for k in ("scf", *MODES)},
        optical_splittings=controls,
    )
    put(f"{case}_epc.json", dict(summary=summary, runs=runs, potential=potential, gamma=gamma,
        folded=folded, operators=checks, density=density, density_frames=read(root / "density/summary.json"),
        phonons=ref, sha256=hashes))
    print(case, primary, controls)
    return summary


def main():
    for folder in ("g", "phonons", "source_data"):
        (DEST / folder).mkdir(parents=True, exist_ok=True)
    audits = {}
    cases = {c: collect(c, audits) for c in CASES}
    put("transition_audit.json", audits)
    for name in ("projector_audit.json", "gpu_parity.json"):
        shutil.copyfile(name, DEST / name)
    if len(read("projector_audit.json")) != 12:
        raise ValueError("Incomplete projector audit")
    put("summary.json", dict(
        title="PxD-World v2.1 real-space superconductivity benchmark",
        checkpoint_sha256=read("phonons/mgb2.json")["checkpoint_sha256"],
        mu_star=.10, q_mesh=[2]*3, primary_k_mesh=[24]*3, primary_run=MAIN,
        primary_sigma_Ry=.020, primary_sigma_index=WIDTH, step_A=.01, fine_grid_supercell=[96]*3,
        conventions=[
            "Spin-degenerate PAW, per-spin DOS. Uniform k and q. Gaussian exp(-(E/sigma)^2)/(sqrt(pi)*sigma).",
            "Phonon energies in meV. Sticks alpha2F_weights_meV_qnu include q weights. lambda_qnu do not.",
            "Primary vertex includes the PAW projector, one-center strength and symmetric overlap derivatives at fixed atomic on-site occupancies.",
            "direct_222 and direct_full use QE printed mode sums. Top-level DFPT lambda and omega_log_K are the separate interpolated lambda file.",
            "Tc_ad_K and tc_allen_dynes_K include f1 and f2. Tc_K and tc_mcmillan_K omit both.",
            "H3S_175GPa is the source directory label. See QE and VASP calculated pressures. Interpolated H3S phonons include imaginary values.",
            "Harmonic estimates on a coarse q grid. No mesh convergence or experimental accuracy claim.",
        ], cases=cases, active_matrix_elements=sum(x["included_mode_elements"] for x in audits.values()),
        max_reciprocity_eV=max(x["full"]["max_reciprocity_eV"] for x in audits.values()),
        max_recomputed_lambda_error=max(x["full"]["max_lambda_error"] for x in audits.values())))


if __name__ == "__main__":
    main()
