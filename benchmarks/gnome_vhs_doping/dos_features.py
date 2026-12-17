"""Check if the doped crystals actually have a DOS maximum at the Fermi level."""
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.constants import physical_constants
from summarize import get,digest,export
SIGMA=.020*physical_constants["Rydberg constant times hc in eV"][0]
def feature(path,ref,fu):
    with np.load(path) as f:
        bands=f["energies_eV"]-ref
        weights={k[7:]:f[k] for k in f.files if k.startswith("weight_")}
    def delta(x):
        return 2*np.exp(-((bands-x)/SIGMA)**2)/(len(bands)*fu*SIGMA*np.sqrt(np.pi))
    def slope(x):
        return float((delta(x)*(bands-x)).sum()*2/SIGMA**2)
    points=np.linspace(-0.5,1.,751)
    slopes=np.array([slope(x) for x in points])
    roots=[brentq(slope,points[i],points[i+1]) for i in np.flatnonzero((slopes[1:]<=0)&(slopes[:-1]>0))]
    def value(x):
        d=delta(x)
        return dict(offset_eV=x,total_eV_fu=float(d.sum()),projected_eV_fu={k:float((d*v).sum()) for k,v in weights.items()})
    maxima=[value(x) for x in sorted(roots,key=abs)]
    return dict(bands_sha256=digest(path),neutral_fermi_eV=ref,at_ef=value(0.0),slope_at_ef=slope(0.0),maxima_by_distance=maxima)

def run():
    report=dict(sigma_mRy=20,sigma_eV=SIGMA,window_eV=[-.5,1.],method="Gaussian DOS from full NM SCF mesh. Roots of derivative with positive-to-negative slope crossing. No band matching between geometries.",materials={})
    for name,info in get("parents/reference.json").items():
        p=Path("parents")/info["parent_id"]
        ef=get(p/"result.json")["results"][1]["gaussian_fermi_eV"]
        report["materials"][name]=feature(p/"bands.npz",ef,1)
    for p in sorted(Path("qe").glob("*/result.json")):
        b=get(p)
        item=feature(p.parent/"bands.npz",b["dos"][1]["gaussian_fermi_eV"],b["fu_per_cell"])
        np.testing.assert_allclose(item["at_ef"]["total_eV_fu"],b["N_EF_states_eV_fu"],rtol=1e-7)
        np.testing.assert_allclose(item["at_ef"]["projected_eV_fu"]["H_s"],b["H_PDOS_EF_states_eV_fu"],rtol=1e-7)
        report["materials"][p.parent.name]=item
    export("dos_features.json",report)
    for name,r in report["materials"].items():
        print(name,round(r["at_ef"]["total_eV_fu"],5),round(r["slope_at_ef"],4),[(round(v["offset_eV"],5),round(v["total_eV_fu"],4)) for v in r["maxima_by_distance"]])
if __name__=="__main__":
    run()
