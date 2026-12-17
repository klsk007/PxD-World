"""Audit every archived transition and recompute all pair moment kernels on CPU."""
import os
for var in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var]="2"
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.constants import atomic_mass,hbar,electron_volt
from summarize import get,export,digest

def check(tag):
    start=perf_counter()
    path=Path("rigid")/tag
    info=get(path/"result.json")
    with np.load(path/"moments.npz") as archive:
        use=archive["use"]
        ids=np.full(use.shape,-1)
        ids[use]=np.arange(use.sum())
        k=archive["kpoints"]
        moments=archive["moments"]
    modes=Path("../gnome_supercond_screen/gpu")/tag/"dense_modes.npz"
    assert digest(modes)==info["inputs"]["modes_sha256"]
    with np.load(modes) as src:
        omega=src["energies_meV"]
        mass=np.sqrt(src["masses"].repeat(3))
        eig=src["eigenvectors"].reshape(len(k),len(mass),len(mass))
        q=src["qpoints"]
    visited=np.zeros((use.sum(),use.sum()),np.int16)
    maxerr=np.zeros(3)
    lookup=get("rigid/vertices.json")[tag]["files"]
    for iq,vec in enumerate(q):
        p=path/"vertices"/f"{iq:03d}.npz"
        assert digest(p)==lookup[p.name]
        with np.load(p) as f:
            np.testing.assert_allclose(vec,f["q"],atol=1e-12)
            i,j,n,m=f["labels"]
            g=f["g"]
        err=k[i]+vec-k[j]
        np.testing.assert_allclose(err,err.round(),atol=1e-7)
        a=ids[i,n]
        b=ids[j,m]
        assert a.min()>=0 and b.min()>=0
        np.add.at(visited,(a,b),1)
        active=omega[iq]>.1
        if iq==0:
            active[:3]=False
        freq=omega[iq,active]
        g2=np.abs((g/mass)@eig[iq,active].T)**2
        weight=g2*hbar**2*1e26/(atomic_mass*electron_volt*len(k)*len(q))
        calc=np.stack((weight@(1/freq**2),weight@(np.log(freq)/freq**2),weight.sum(axis=1)))
        orig=moments[:,a,b]
        np.testing.assert_allclose(calc,orig,atol=1e-14,rtol=1e-10)
        maxerr=np.maximum(maxerr,abs(orig-calc).max(axis=1))
    assert np.all(visited==1)
    return dict(state_count=int(use.sum()),transition_count=visited.size,q_count=len(q),
                every_pair_visited_once=True,momentum_conservation_verified=True,
                max_abs_error_three_kernel_entries=maxerr.tolist(),elapsed_s=perf_counter()-start)
if __name__=="__main__":
    rows={tag:check(tag) for tag in ("0f97a7734c","1681f14701")}
    export("rigid/transition_audit.json",rows)
    print(rows)
