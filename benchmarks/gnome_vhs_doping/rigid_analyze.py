"""Project all sampled Grams and refine the optimum from pair moments.

Offline verification from the benchmark directory:
  python -B rigid_analyze.py 0f97a7734c 1681f14701
"""
from pathlib import Path
from time import perf_counter
import json
import sys
import numpy as np
from scipy.optimize import brentq
from scipy.special import erfc
from scipy.integrate import trapezoid

if __name__=="__main__":
    sys.dont_write_bytecode = True
    sys.path[:0] = ["../gnome_supercond_screen", "../../src", "../../scripts"]
from dense_epc import epc, v22_dense, save, digest, SIGMA_MRY, MU


class PairModel:
    """Analytic Gaussian reweighting of the projected mode sums."""
    def __init__(self, arrays, sigma_eV, sigma_mRy, neutral):
        self.energy = arrays["energies"]
        self.n = float(arrays["nelec"])
        self.use = arrays["use"]
        self.mat = arrays["moments"]
        self.sigma = sigma_eV
        self.mry = sigma_mRy
        self.ref = neutral

    def charge(self,ef):
        return float(erfc((self.energy-ef)/self.sigma).sum()/len(self.energy)-self.n)

    def evaluate(self,ef,deriv=False):
        # d(delta)/d(mu) and contractions of the three fixed moment kernels.
        t = (self.energy-ef)/self.sigma
        delta = np.exp(-t**2)/(np.sqrt(np.pi)*self.sigma)
        d = delta[self.use]
        md = self.mat @ d
        A,B,C = md @ d
        D = delta.sum()/len(self.energy)
        if deriv:
            dd = 2*t*delta/self.sigma
            dg = dd[self.use]
            gp = md @ dg + (self.mat @ dg) @ d
            # Complex step in four scalar inputs to Allen-Dynes.
            h = 1e-25
            A,B,C = np.array([A,B,C])+1j*h*gp
            D += 1j*h*dd.sum()/len(self.energy)
            lam,rms,log = A/D,np.sqrt(C/A),np.exp(B/A)
            r = rms/log
            f1 = (1+(lam/(2.46*(1+3.8*MU)))**1.5)**(1/3)
            f2 = 1+(r-1)*lam**2/(lam**2+(1.82*(1+6.3*MU)*r)**2)
            den = lam-MU*(1+.62*lam)
            assert den.real>0
            tc = f1*f2*log*np.exp(-1.04*(1+lam)/den)
            return float(tc.imag/h)  # positive constant omitted
        return dict(sigma_mRy=self.mry, sigma_eV=self.sigma,
                    delta_ne=self.charge(ef), gaussian_fermi_eV=ef, shift_eV=ef-self.ref,
                    dos_per_spin_eV=D, dos_total_eV=2*D,
                    **epc.allen_dynes(A/D,np.exp(B/A),np.sqrt(C/A),MU))

    def optimum(self,upper):
        # Grid 256 intervals in chemical potential, then bracket every sign
        # change of dTc/dmu. Charge is strictly monotone on this interval.
        mesh = np.linspace(self.ref,upper,257)
        deriv = lambda ef:self.evaluate(ef,True)
        slopes = np.array([deriv(mu) for mu in mesh])
        roots = [brentq(deriv,mesh[i],mesh[i+1],xtol=5e-14)
                 for i in np.flatnonzero(slopes[1:]*slopes[:-1]<0)]
        roots.extend(mesh[slopes==0])
        rows = [self.evaluate(mu) for mu in [self.ref,*roots,upper]]
        for i,x in [(0,0.),(-1,1.)]:
            np.testing.assert_allclose(rows[i]["delta_ne"],x,atol=1e-10)
            rows[i]["delta_ne"] = x
        return max(rows,key=lambda r:r["tc_allen_dynes_K"]), rows


def pdos_diagnostic(src,name):
    local = src/"bands_pdos"/(("Li" if name=="0f97a7734c" else "Na")+"ZrH6Ru_bands_pdos.json")
    p = local if local.exists() else src/"bands_pdos"/name/"bands_pdos.json"
    data = json.loads(p.read_text())
    assert data["tag"]==name
    E,D = np.array(data["dos_energy_rel_eV"]),np.array(data["dos_tot"])
    grid = np.r_[0.,E[(E>0)&(E<.48)],.48]
    j = np.argmin(abs(E-.48))
    return dict(source_sha256=digest(p), method="Piecewise linear trapezoid on original DOS from 0 to +0.48 eV; diagnostic only",
                nearest_shift_eV=E[j],nearest_dos_total_eV=D[j],
                delta_ne=float(trapezoid(np.interp(grid,E,D),grid)))


def analyze(out,parent,ref,meta,modes,verify=False):
    t0 = perf_counter()
    assert digest(out/"grams.npz")==meta["grams_sha256"]
    assert digest(out/"moments.npz")==meta["moments_sha256"]
    src = parent.parent.parent
    with np.load(out/"grams.npz") as f:
        data = dict(f)
    with np.load(out/"moments.npz") as f:
        pairs = dict(f)
    widths,levels,gram = data["widths"],data["levels"],data["gram"]
    q = data["qpoints"]
    rev = np.ravel_multi_index(np.rint(-q*6).astype(int).T,(6,6,6),mode="wrap")
    np.testing.assert_allclose(q,modes["qpoints"])
    reciprocity = float(np.max(abs(gram[:,:,rev]-gram.conj())))
    assert reciprocity<1e-8 and meta["fold_max_error_eV_A"]<1e-8
    cart = parent/"cartesian.npz"
    if not cart.exists():
        cart = out/"parent_cartesian.npz"
    assert digest(cart)==ref["cartesian_sha256"]
    with np.load(cart) as old:
        gram_error = float(np.max(abs(gram[0]-old["gram"][0])))
        gram_rel_error = float(np.linalg.norm(gram[0]-old["gram"][0])/np.linalg.norm(old["gram"][0]))
        np.testing.assert_allclose(old["dos"],data["dos"][0],rtol=1e-10)
        np.testing.assert_allclose(old["levels"],levels[0],rtol=1e-10)
    pair_models = [PairModel(pairs,w,mry,ref_ef)
                   for w,mry,ref_ef in zip(widths,SIGMA_MRY,levels[0])]
    old_tc_error,old_lam_error,pair_error,charge_error = 0.,0.,0.,0.
    rows = []
    sticks = []
    for ix,x in enumerate(data["fillings"]):
        projected = v22_dense.project(gram[ix],data["joint"][ix],modes,data["dos"][ix],
                                      widths=widths,mu=MU)
        sticks.append([row["alpha2F_weights_meV_qnu"] for row in projected["results"]])
        for j,r in enumerate(projected["results"]):
            row = {k:v for k,v in r.items() if not isinstance(v,list)}
            ef = levels[ix,j]
            row.update(sigma_mRy=SIGMA_MRY[j], delta_ne=x, gaussian_fermi_eV=ef,
                       shift_eV=ef-levels[0,j], dos_total_eV=2*r["dos_per_spin_eV"])
            pair = pair_models[j].evaluate(ef)
            row["charge_residual_e"] = pair["delta_ne"]-x
            charge_error = max(charge_error,abs(row["charge_residual_e"]))
            pair_error = max(pair_error,abs(pair["tc_allen_dynes_K"]-r["tc_allen_dynes_K"]))
            for key in ("lambda_epc","omega_log_K","omega_2_meV","tc_allen_dynes_K","dos_total_eV"):
                np.testing.assert_allclose(row[key],pair[key],atol=1e-9,rtol=1e-10)
            if ix==0:
                old = ref["results"][j]
                old_tc_error = max(old_tc_error,abs(row["tc_allen_dynes_K"]-old["tc_allen_dynes_K"]))
                old_lam_error = max(old_lam_error,abs(row["lambda_epc"]-old["lambda_epc"]))
            rows.append(row)
    validation = dict(parent_gram_abs_max_A_minus2=gram_error,parent_gram_relative_norm=gram_rel_error,
                      parent_tc_abs_max_K=old_tc_error,parent_lambda_abs_max=old_lam_error,
                      charge_residual_abs_max_e=charge_error, reciprocity_max_error_A_minus2=reciprocity,
                      projected_vs_pair_tc_abs_max_K=pair_error)
    print("validation", validation)
    assert charge_error < 1e-10 and old_tc_error<.005 and gram_rel_error < 1e-3
    if not verify:
        np.savez_compressed(out/"spectra.npz",alpha2F_weights_meV_qnu=np.array(sticks),
                            frequencies_meV=modes["energies_meV"],fillings=data["fillings"],
                            sigma_mRy=SIGMA_MRY,qpoints=q)
    else:
        with np.load(out/"spectra.npz") as cached:
            np.testing.assert_allclose(cached["alpha2F_weights_meV_qnu"],sticks,atol=1e-11)
    grid_best,cont_best,candidates,target,curves = [],[],[],[],[]
    for j,model in enumerate(pair_models):
        grid_best.append(max(rows[j::3],key=lambda r:r["tc_allen_dynes_K"]))
        best,extrema = model.optimum(levels[-1,j])
        cont_best.append(best)
        candidates.append(extrema)
        target.append(dict(sigma_mRy=SIGMA_MRY[j],delta_ne=model.charge(model.ref+.48),
                           delta_ne_relative_to_pw_fermi=model.charge(meta["pw_fermi_eV"]+.48)))
        for x in np.linspace(0,1,101):
            ef = brentq(lambda mu:model.charge(mu)-x,model.ref-.01,levels[-1,j]+.01)
            row = model.evaluate(ef)
            row["delta_ne"] = x
            curves.append(row)
        print("optimum",best,"target",target[-1])
    if not verify:
        save(out/"curves.json",curves)
    meta.update(rows=rows,optimum_grid=grid_best,optimum_continuous=cont_best,
                stationary_and_boundaries=candidates,target_0p48=target,validation=validation,
                target_0p48_pdos=pdos_diagnostic(src,meta["id"]),
                analysis_sha256=digest(__file__), spectra_sha256=digest(out/"spectra.npz"),
                curves_sha256=digest(out/"curves.json"),status="complete",
                charge_method="erfc occupations incl. both spins on 216 equal-weight k points; EF solved separately at each width",
                shift_reference="neutral chemical potential at matched width",
                optimization="all derivative sign changes on 256 equal EF intervals refined by brentq (xtol 5e-14 eV), both endpoints compared")
    meta["timings_s"]["projection_validation_and_optimization"] = perf_counter()-t0


if __name__=="__main__":
    for name in sys.argv[1:]:
        out = Path("rigid")/name
        src = Path("../gnome_supercond_screen")
        parent = src/"dense"/name
        ref = json.loads((parent/"result.json").read_text())
        meta = json.loads((out/"integrals.json").read_text())
        with np.load(src/"gpu"/name/"dense_modes.npz") as f:
            modes = dict(f)
        analyze(out,parent,ref,meta,modes,verify=True)
        logged = json.loads((out/"result.json").read_text())
        for key in ("rows","optimum_grid","optimum_continuous","target_0p48"):
            for actual,expected in zip(meta[key],logged[key],strict=True):
                for k,v in actual.items():
                    if np.isscalar(v):
                        np.testing.assert_allclose(v,expected[k],atol=1e-9,rtol=1e-10)
        print(name,"verified")
