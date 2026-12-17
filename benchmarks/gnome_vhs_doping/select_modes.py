"""Produce matched 3×6×6 modes from the larger force constants, offline."""
from check_q import np, fourier_table, FACTOR, digest, check
from pathlib import Path
import sys,json

def build(tag):
    folder=Path("ifc_222")/tag
    record=json.loads((folder/"result.json").read_text())
    assert record["structure_sha256"]==digest(Path("gpu")/tag/"relaxed.traj")
    audit=check(folder)
    with np.load(folder/"modes.npz") as inp:
        raw=dict(inp)
    pos=raw["positions"]
    tr,tbl=fourier_table(raw)
    assert len(pos)==18
    mesh=(3,6,6)
    iq=np.array(list(np.ndindex(*mesh)))
    q=iq/mesh
    rev=np.ravel_multi_index((-iq%mesh).T,mesh)
    mat=(np.exp(2j*np.pi*(q@tr.T))@tbl).reshape(-1,54,54)
    np.testing.assert_allclose(mat,mat.conj().transpose(0,2,1),atol=1e-9)
    w,v=np.linalg.eigh((mat+mat.conj().transpose(0,2,1))/2)
    w[np.abs(w)<1e-12]=0.
    freq=np.sign(w)*np.sqrt(abs(w))*FACTOR
    zeros=np.flatnonzero(freq[0]==0)
    assert len(zeros)==3
    inds=np.r_[zeros,np.delete(np.arange(54),zeros)]
    freq[0]=freq[0,inds]
    v[0]=v[0][:,inds]
    other=rev<np.arange(len(q))
    v[other]=v[rev[other]].conj()
    freq[other]=freq[rev[other]]
    with np.load(folder/"stability.npz") as ref:
        sel=np.ravel_multi_index(np.rint(6*q).astype(int).T,(6,6,6))
        np.testing.assert_allclose(freq,ref["energies_meV"][sel],rtol=0,atol=1e-6)
    dest=Path("selected")/tag
    dest.mkdir(parents=True,exist_ok=True)
    mode_path=dest/"dense_modes.npz"
    np.savez_compressed(mode_path, qpoints=q, energies_meV=freq,mesh=mesh,masses=raw["masses"],
                        eigenvectors=v.transpose(0,2,1).reshape(len(q),54,18,3),
                        positions=pos, cell=raw["cell"], symbols=raw["symbols"])
    result=dict(id=tag,converged=record["converged"],repeats=[2,2,2],
                dynamically_stable=audit["meshes"]["12x12x12"]["dynamically_stable"],
                larger_ifc_sha256=digest(folder/"result.json"),script_sha256=digest(Path(__file__)),
                files_sha256={"dense_modes.npz":digest(mode_path),"relaxed.traj":record["structure_sha256"]})
    (dest/"result.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print(tag,result)

if __name__=="__main__":
    for tag in sys.argv[1:]:
        build(tag)
