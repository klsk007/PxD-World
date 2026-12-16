"""Offline validation of exported transition archives, spectral moments and controls."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
from scipy.constants import Boltzmann, electron_volt

from check_realspace_transitions import audit
from compare_realspace_phonons import direct_sums


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)


def verify_sticks(run, mu):
    w = np.array(run["frequencies_meV"])
    keep = np.array(run["included_qnu"])
    for row in run["results"]:
        sticks = np.array(row["alpha2F_weights_meV_qnu"])
        if np.any(sticks < 0) or np.any(sticks[~keep] != 0):
            raise ValueError("Nonphysical stick weights")
        contributions = 2 * sticks[keep]/w[keep]
        lam = contributions.sum()
        close(lam, row["lambda_epc"])
        close(contributions*len(w), np.array(row["lambda_qnu"])[keep])
        moments = contributions / lam
        log = np.exp(moments @ np.log(w[keep]))
        rms = np.sqrt(moments @ (w[keep]**2))
        kelvin = log * electron_volt/(1000*Boltzmann)
        close(log, row["omega_log_meV"])
        close(rms, row["omega_2_meV"])
        close(kelvin, row["omega_log_K"])
        ratio = rms/log
        tc = kelvin / 1.2 * math.exp(-1.04*(1+lam)/(lam-mu*(1+.62*lam)))
        close(tc, row["tc_mcmillan_K"])
        tc *= (1+(lam/(2.46*(1+3.8*mu)))**1.5)**(1/3)
        tc *= 1+(ratio-1)/(1+(1.82*(1+6.3*mu)*ratio/lam)**2)
        close(tc, row["tc_allen_dynes_K"])


def verify(root):
    summary = json.loads((root/"summary.json").read_text())
    model = root.parent/"pxd_world_v21_dft1616/PxD-World-v21-PAWBasis-DFT1616.pt"
    if model.exists() and sha256(model.read_bytes()).hexdigest() != summary["checkpoint_sha256"]:
        raise ValueError("Checkpoint digest mismatch")
    elements = 0
    for case, expected in summary["cases"].items():
        data = json.loads((root/f"{case}_epc.json").read_text())
        if data["summary"] != expected:
            raise ValueError(f"{case} summary mismatch")
        ph = np.load(root / f"phonons/{case}.npz")
        for i, ref in enumerate(data["phonons"]["references"]):
            for key, prefix in [("direct_222","dfpt"), ("direct_full","dfpt_full")]:
                row = direct_sums(ph[prefix+"_meV"], ph[prefix+"_lambda"][i])
                for metric, value in row.items():
                    close(value, ref[key][metric])
        for label, run in data["runs"].items():
            source = root / run["g_file"]
            if sha256(source.read_bytes()).hexdigest() != data["sha256"][run["g_file"]]:
                raise ValueError(source)
            checks = audit(source, run)
            elements += checks["included_mode_elements"]
            for branch in [run, run["local"]]:
                verify_sticks(branch, summary["mu_star"])
            for row, local in zip(run["results"], run["local"]["results"]):
                close(row["lambda_epc"], local["lambda_epc"]+row["lambda_epc_nonlocal"]+row["lambda_epc_cross"])
            if label == summary["primary_run"]:
                row = run["results"][summary["primary_sigma_index"]]
                for key in ("lambda_epc", "omega_log_K", "tc_allen_dynes_K"):
                    close(row[key], expected["primary"][key])
            print(case, label, checks["included_mode_elements"], "active couplings")
        for f in data["density_frames"].values():
            if (f["checkpoint"] != summary["checkpoint_sha256"] or not f["converged"]["scf_converged"]
                    or f["frozen_trial"]["scf_iters"] != 0):
                raise ValueError(f"Invalid density frame for {case}")
    close(elements, summary["active_matrix_elements"])
    print("Verified", elements, "active couplings and both sets of spectra.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("benchmarks/pxd_world_v21_supercond"))
    verify(parser.parse_args().root)
