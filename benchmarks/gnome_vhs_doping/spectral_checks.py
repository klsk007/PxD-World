"""Independent coupling checks from unbroadened mode weights, with no QE calls."""
import numpy as np
import json
from pathlib import Path
from scipy.constants import electron_volt, k as boltz
from summarize import get,export,TC,digest

def moments(e,weights):
    valid=(e>0)&(weights>0)
    e,w=e[valid],weights[valid]
    x=2*w/e
    lam=x.sum()
    log=np.exp(x@np.log(e)/lam)
    rms=np.sqrt(x@(e**2)/lam)
    mu=.10
    ratio=rms/log
    f1=(1+(lam/(2.46*(1+3.8*mu)))**1.5)**(1/3)
    f2=1+(ratio-1)*lam**2/(lam**2+(1.82*(1+6.3*mu)*ratio)**2)
    K=log*electron_volt/(1000*boltz)
    tc=K*f1*f2/1.2*np.exp(-1.04*(1+lam)/(lam-mu*(1+.62*lam)))
    return dict(lambda_epc=lam,omega_log_K=K,tc_allen_dynes_K=tc)

def audit(path):
    path=Path(path)
    ans=get(path/"result.json")
    assert digest(path/"spectra.json")==ans["spectra_sha256"]
    data=get(path/"spectra.json")
    freq=np.asarray(data["frequencies_meV"])
    q=np.asarray(data["qpoints"])
    checks=[]
    for r,reference in zip(data["results"],ans["results"],strict=True):
        sticks=np.asarray(r["alpha2F_weights_meV_qnu"])
        base=moments(freq,sticks)
        for k,v in base.items():
            np.testing.assert_allclose(v,reference[k],rtol=1e-8)
        subsets={}
        for key,x in reference["nested_lambda"].items():
            dims=np.array(list(map(int,key.split("x"))))
            take=np.max(abs(q*dims-np.rint(q*dims)),axis=1)<1e-8
            assert take.sum()==dims.prod()
            sub=moments(freq[take],sticks[take]*len(freq)/take.sum())
            np.testing.assert_allclose(sub["lambda_epc"],x,rtol=1e-8)
            if "nested_moments" in reference:
                for k,v in sub.items():
                    np.testing.assert_allclose(reference["nested_moments"][key][k],v,rtol=1e-8)
            subsets[key]=sub
        bands=[]
        for low,high in [(0,5),(5,10),(10,30),(30,60),(60,100),(100,np.inf)]:
            keep=(freq>0)&(freq>=low)&(freq<high)
            delta=float(np.sum(2*sticks[keep]/freq[keep]))
            bands.append(dict(lower_meV=low,upper_meV=high if np.isfinite(high) else None,
                              lambda_epc=delta,fraction=delta/base["lambda_epc"]))
        np.testing.assert_allclose(sum(v["fraction"] for v in bands),1.,atol=1e-9)
        checks.append(dict(sigma_mRy=r["sigma_mRy"],direct=base,subsets=subsets,lambda_by_energy=bands,
                           exclude_below_5meV=moments(freq,sticks*(freq>=5)),
                           exclude_below_10meV=moments(freq,sticks*(freq>=10))))
    return dict(spectra_sha256=ans["spectra_sha256"],moments=checks)
if __name__=="__main__":
    out={k:audit("parents/"+v["parent_id"]) for k,v in get("parents/reference.json").items()}
    for path in sorted(Path("dense").glob("*/result.json")):
        out[path.parent.name]=audit(path.parent)
    export("spectral_checks.json",out)
    for name,row in out.items():
        s=row["moments"][1]
        print(name,s["direct"],s["exclude_below_5meV"],s["exclude_below_10meV"])
