"""Standalone preflight on the existing band files. No model or QE runs."""
import sys
from pathlib import Path
import json
import numpy as np
from scipy.special import erfc

sys.dont_write_bytecode = True
sys.path[:0] = ["../gnome_supercond_screen","../../src","../../scripts"]
from rigid_analyze import pdos_diagnostic
from dense_epc import WIDTHS, SIGMA_MRY, v22_dense, digest, save


def charge_check(name):
    src = Path("../gnome_supercond_screen")
    root = src/"qe"/name
    parent = json.loads((root/"result.json").read_text())
    checksum = digest(root/"bands.npz")
    assert checksum == parent["sha256"]["bands.npz"]
    energy = np.load(root/"bands.npz")["energies_eV"]
    n = parent["input"]["nelec"]
    levels,_,dos = map(np.asarray,zip(*[
        v22_dense.gaussian_fermi(energy, n+x, WIDTHS)
        for x in (0,.5,1)]))
    charge = erfc((energy[...,None]-levels[0]-.48)/WIDTHS).sum(axis=(0,1))/len(energy)-n
    return dict(bands_sha256=checksum, target_0p48_pdos=pdos_diagnostic(src,name),
                sigma_mRy=SIGMA_MRY, delta_ne=[0,.5,1], shift_eV=(levels-levels[0]).tolist(),
                dos_total_eV=(2*dos).tolist(), charge_to_shift_0p48_eV=charge.tolist())


if __name__=="__main__":
    Path("rigid").mkdir(exist_ok=True)
    save(Path("rigid/charge.json"),{n:charge_check(n) for n in ("0f97a7734c","1681f14701")})
