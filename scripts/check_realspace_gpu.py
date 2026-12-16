"""Compare the CUDA batches to the NumPy path for all retained 8³ couplings."""
from pathlib import Path
import json
import socket

import numpy as np
from pxd_epc.realspace_epc import spectrum
from supercond_integrate import load, REPEATS, SIGMAS


if __name__ == "__main__":
    if socket.gethostname().startswith("login"):
        raise SystemExit("Use jsub")
    parity = {}
    for case in ("mgb2", "h3s"):
        phonons, wave, dv, correction = load(case, "converged", "converged")
        cuda = Path(case, "gpu_test.npz")
        spectrum(wave, dv, REPEATS, phonons, SIGMAS, correction=correction,
                 save_g=cuda, device="cuda")
        parity[case] = {}
        with np.load(Path(case, "converged_converged.npz")) as a, np.load(cuda) as b:
            for key in ["iq", "ik", "jk", "n", "m"]:
                np.testing.assert_array_equal(a[key], b[key])
            for key in ["g_eV", "local_g_eV"]:
                np.testing.assert_allclose(a[key], b[key], atol=1e-10, rtol=0)
                parity[case][key] = float(abs(a[key]-b[key]).max())
        print(case, parity[case])
    Path("gpu_parity.json").write_text(json.dumps(parity, indent=2))
