"""Test doubled-axis IFC range on the existing 18-site relaxed geometries."""
import time, socket, sys, json
from pathlib import Path
from datetime import datetime, timezone
from screen import (read, np, PxDSCFModel, torch, digest, V22, OMAT_SHA256,
                    frozen_backbone_forces, finite_displacement_phonons, ws_modes)

def confirm(tag):
    t=time.monotonic()
    start=datetime.now(timezone.utc).isoformat()
    assert "login" not in socket.gethostname() and torch.cuda.is_available()
    folder=Path("gpu")/tag
    traj=folder/"relaxed.traj"
    # screen.py only writes the trajectory after both atomic and cell gradients converge.
    # The short-range phonons can run concurrently. The aggregator verifies the two hashes.
    assert float((folder/"relax.log").read_text().split()[-1]) < .006
    atoms=read(traj)
    assert len(atoms)==18 and min(atoms.cell.lengths()*[1,2,2]) >= 9.
    dest=Path("ifc_222")/tag
    dest.mkdir(exist_ok=True,parents=True)
    ck=Path("../v22/train/PxD-World-v22-Paired-SADL.pt")
    assert digest(ck)==V22
    omat=Path.home()/"running/eqv3_nep_v1/omat24_gradient.pt"
    model=PxDSCFModel.from_checkpoint(ck, eqv3_checkpoint=omat, strict_eqv3_sha256=True,device="cuda")
    model.eval().requires_grad_(False)
    t1=time.monotonic()
    rep=(2,2,2)
    modes=finite_displacement_phonons(atoms,lambda a:frozen_backbone_forces(model,a),repeats=rep,step=.01)
    t2=time.monotonic()
    np.savez_compressed(dest/"modes.npz",**modes,cell=atoms.cell.array,mesh=rep,
                        positions=atoms.positions,symbols=atoms.get_chemical_symbols())
    six=ws_modes(atoms,modes,(6,6,6),rep)
    np.savez_compressed(dest/"stability.npz",qpoints=six["qpoints"],energies_meV=six["energies_meV"])
    freq=six["energies_meV"]
    low=float(freq.ravel()[3:].min())
    row=dict(id=tag,host=socket.gethostname(),device=torch.cuda.get_device_name(),start_utc=start,
             repetitions=rep,step_A=.01,supercell_lengths_A=(2*atoms.cell.lengths()).tolist(),
             dft_calls=0,displacements=len(modes["displacements"]),
             commensurate_max_error_meV=six["commensurate_max_error_meV"],
             commensurate_min_meV=float(min(modes["energies_meV"][1:].min(),six["energies_meV"][0,3:].min())),
             min_nontranslation_meV=low, count_below_limit=int((freq<-.5).sum()),
             dynamically_stable=bool(low>=-.5),converged=True,
             timings_s=dict(init=t1-t,phonons=t2-t1,total=time.monotonic()-t),
             script_sha256=digest(__file__),screen_sha256=digest("screen.py"),
             checkpoint_sha256=V22,backbone_sha256=OMAT_SHA256,structure_sha256=digest(traj),
             files_sha256={p:digest(dest/p) for p in ("stability.npz","modes.npz")})
    (dest/"result.json").write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")
    print(row)

if __name__=="__main__":
    confirm(sys.argv[1])
