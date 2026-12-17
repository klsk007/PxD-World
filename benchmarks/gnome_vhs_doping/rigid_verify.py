"""Offline cross-checks for both parent sweeps. Run with python -B."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import erfc
from scipy.optimize import minimize_scalar

sys.dont_write_bytecode = True
sys.path[:0] = ["../gnome_supercond_screen","../../src","../../scripts"]
from dense_epc import digest, epc, save, v22_dense


def verify(name):
    src = Path("../gnome_supercond_screen")
    folder = Path("rigid")/name
    data = json.loads((folder/"result.json").read_text())
    files = {
        "rigid.py":data["inputs"]["driver_sha256"],
        "rigid_sweep.py":data["inputs"]["sweep_sha256"],
        "rigid_analyze.py":data["analysis_sha256"],
        folder/"parent_cartesian.npz":data["inputs"]["cartesian_sha256"],
        src/"gpu"/name/"dense_modes.npz":data["inputs"]["modes_sha256"],
        src/"dense"/name/"result.json":data["inputs"]["parent_result_sha256"],
        src/"dense"/name/"spectra.json":data["inputs"]["spectra_sha256"],
    }
    for f in ("grams.npz","moments.npz","spectra.npz","density.json","curves.json"):
        files[folder/f] = data[Path(f).stem+"_sha256"]
    for p,expected in files.items():
        assert digest(p)==expected,p
    with np.load(folder/"moments.npz") as f:
        E, use, mat = f["energies"],f["use"],f["moments"]
        np.testing.assert_array_equal(E,np.load(src/"qe"/name/"bands.npz")["energies_eV"])
    with np.load(folder/"grams.npz") as f:
        gram = f["gram"]
        levels = f["levels"]
        fillings = f["fillings"]
        widths = f["widths"]
    with np.load(folder/"gamma.npz") as f:
        i,j,n,m = f["labels"]
        total = f["g"]
    with np.load(folder/"spectra.npz") as f:
        omega = f["frequencies_meV"]
        good = omega>.1
        sticks = f["alpha2F_weights_meV_qnu"]
    assert len(data["rows"])==33
    max_gram = max_tc = max_shift = 0.
    for ix,x in enumerate(fillings):
        ef,delta,dos = v22_dense.gaussian_fermi(E,data["nelec"]+x,widths)
        max_shift = max(max_shift,float(abs(ef-levels[ix]).max()))
        dd = delta[i,n]*delta[j,m]
        direct = total.conj().T @ (dd.T[:,:,None]*total) / len(E)
        max_gram = max(max_gram,float(abs(direct-gram[ix,:,0]).max()))
        for k in range(3):
            valid = omega[good]
            contributors = 2*sticks[ix,k][good]/valid
            lam = contributors.sum()
            r = epc.allen_dynes(lam,np.exp(contributors@np.log(valid)/lam),
                                 np.sqrt(contributors@(valid**2)/lam),data["mu_star"])
            logged = data["rows"][3*ix+k]
            assert logged["delta_ne"]==x and logged["sigma_mRy"]==data["sigma_mRy"][k]
            np.testing.assert_allclose(logged["dos_total_eV"],2*dos[k],rtol=1e-10)
            for key in r:
                np.testing.assert_allclose(r[key],logged[key],rtol=1e-10)
            max_tc = max(max_tc,abs(r["tc_allen_dynes_K"]-logged["tc_allen_dynes_K"]))
    assert max_shift<1e-10 and max_gram<1e-10
    # Independent continuous check by scalar maximization between all
    # adjacent sampled Fermi levels. Compare each endpoint explicitly.
    peaks = []
    for j,w in enumerate(widths):
        def neg_tc(ef):
            delta = np.exp(-((E-ef)/w)**2)/(np.sqrt(np.pi)*w)
            d = delta[use]
            A,B,C = (mat@d)@d
            r = epc.allen_dynes(A*len(E)/delta.sum(),np.exp(B/A),np.sqrt(C/A),data["mu_star"])
            return -r["tc_allen_dynes_K"]
        candidates = [(neg_tc(mu),mu) for mu in levels[:,j]]
        for l,r in zip(levels[:-1,j],levels[1:,j]):
            opt = minimize_scalar(neg_tc,bounds=(l,r),method="bounded",options={"xatol":1e-12})
            assert opt.success
            candidates.append((opt.fun,opt.x))
        neg,mu = min(candidates)
        delta_ne = erfc((E-mu)/w).sum()/len(E)-data["nelec"]
        logged = data["optimum_continuous"][j]
        np.testing.assert_allclose(logged["delta_ne"],delta_ne,atol=2e-5)
        np.testing.assert_allclose(logged["tc_allen_dynes_K"],-neg,atol=1e-8,rtol=1e-10)
        peaks.append(dict(sigma_mRy=data["sigma_mRy"][j],delta_ne=delta_ne,tc_allen_dynes_K=-neg))
    return dict(result_sha256=digest(folder/"result.json"),verified_sha256_count=len(files),
                gamma_sha256=digest(folder/"gamma.npz"), max_gamma_gram_difference_A_minus2=max_gram,
                max_charge_level_error_eV=max_shift, max_alpha2F_tc_error_K=max_tc,
                independent_optimum_checks=peaks)


if __name__=="__main__":
    result = {name:verify(name) for name in ("0f97a7734c","1681f14701")}
    save(Path("rigid/verification.json"),result)
    print(json.dumps(result,indent=2))
