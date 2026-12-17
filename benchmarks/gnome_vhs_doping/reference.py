"""Extract unmodified parent results and test the requested +0.48 eV target."""
import hashlib
import json
from pathlib import Path
from shutil import copyfile
import numpy as np
from scipy.integrate import trapezoid
from scipy.special import erfc
from scipy.optimize import brentq
from make_inputs import parents, digest

def extract():
    src=Path("../gnome_supercond_screen")
    report={}
    for base,key in parents.items():
        name=base+"ZrH6Ru"
        dest=Path("parents")/key
        dest.mkdir(parents=True,exist_ok=True)
        for f in ("result.json","spectra.json"):
            copyfile(src/"dense"/key/f,dest/f)
        ref=json.loads((dest/"result.json").read_text())
        assert digest(dest/"spectra.json")==ref["spectra_sha256"]
        assert digest(Path("../../checkpoints/PxD-World-v22-Paired-SADL.pt"))==ref["checkpoint_sha256"]
        qe=json.loads((src/"qe"/key/"result.json").read_text())
        copyfile(src/"qe"/key/"bands.npz",dest/"bands.npz")
        assert digest(dest/"bands.npz")==qe["sha256"]["bands.npz"]
        bands=np.load(dest/"bands.npz")["energies_eV"]
        n0=qe["input"]["nelec"]
        p=src/"bands_pdos"/(name+"_bands_pdos.json")
        raw=json.loads(p.read_text())
        assert raw["tag"]==key
        e=np.asarray(raw["dos_energy_rel_eV"])
        d=np.asarray(raw["dos_tot"])
        assert np.diff(e).min()>0
        def area(dx):
            nodes=np.r_[0.,e[(e>0.)&(e<dx)],dx]
            return float(trapezoid(np.interp(nodes,e,d),nodes))
        def point(i):
            return dict(energy_eV=float(e[i]),dos=float(d[i]),delta_ne_trapezoid=area(e[i]),
                        orbital_pdos={k:v[i] for k,v in raw["orb_pdos"].items()})
        i=int(np.argmin(abs(e-.48)))
        j=int(np.argmax(np.where((e>=.35)&(e<=.65),d,-np.inf)))
        entry=dict(parent_id=key,source_sha256=digest(p),parent_result_sha256=digest(dest/"result.json"),
            parent_bands_sha256=digest(dest/"bands.npz"),nelec=n0,qe_fermi_eV=qe["qe_fermi_eV"],
            pdos_at_ef=raw["elem_at_ef"],dos_at_ef=raw["dos_at_ef"],nearest_to_0p48=point(i),
            max_0p35_to_0p65=point(j),delta_ne_to_0p48_trapezoid=area(.48),
            shift_from_pdos_at_0p5_e=brentq(lambda x:area(x)-.5,0,1),
            shift_from_pdos_at_1_e=brentq(lambda x:area(x)-1,0,1),
            gaussian_charge=[])
        for row in ref["results"]:
            ef=row["gaussian_fermi_eV"]
            def dn(mu):
                return float(erfc((bands-mu)/row["sigma_eV"]).sum()/len(bands)-n0)
            assert abs(dn(ef))<1e-8
            entry["gaussian_charge"].append(dict(sigma_mRy=row["sigma_mRy"],
                delta_ne_0p48_from_own_neutral=dn(ef+.48),
                delta_ne_0p48_from_qe=dn(qe["qe_fermi_eV"]+.48),
                delta_ne_window_max_from_qe=dn(qe["qe_fermi_eV"]+e[j])))
        report[name]=entry
        print(name,entry["nearest_to_0p48"],entry["max_0p35_to_0p65"],entry["gaussian_charge"][1])
    Path("parents/reference.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    extract()
