"""k-resolved extension of scripts/v22_dense.py for charge sweeps."""
from time import perf_counter
from pathlib import Path
import numpy as np
import torch
from scipy.constants import hbar, atomic_mass, electron_volt
from scipy.special import erfc
from dense_epc import (epc, v22_dense, save, digest, WIDTHS, SIGMA_MRY, MU)


def run(wave, ws, dv, kb, modes, out, parent, ref, meta):
    start = perf_counter()
    fillings = np.arange(11)/10.
    levels, delta, dos = map(np.asarray, zip(*[
        v22_dense.gaussian_fermi(wave.energies, wave.nelec+x, WIDTHS)
        for x in fillings]))
    use = ((wave.energies >= (levels[0]-5*WIDTHS).min()) &
           (wave.energies <= (levels[-1]+5*WIDTHS).max()))
    assert not use[:,-1].any()
    bands = [np.flatnonzero(row) for row in use]
    nt = int(use.sum())
    print("Number of selected states",nt,"shifts",levels[-1]-levels[0])
    meta.update(states_in_window=nt, highest_band_in_window=False,
                fermi_window_sigma=5, pair_weight_cutoff=0.)
    grid = ws.primitive
    ng = int(np.prod(grid))
    states = torch.empty((nt, ng), dtype=torch.complex128, device="cuda")
    ids = np.full(wave.energies.shape,-1,dtype=int)
    ids[use] = np.arange(nt)
    for ik, ib in enumerate(bands):
        if len(ib):
            block = wave.bloch(ik,ib,grid).reshape(-1,ng)
            states[ids[ik,ib]] = torch.as_tensor(block,device="cuda")
            kb._project(ik)
    qpoints = modes["qpoints"]
    nq,nm = len(qpoints),len(dv)
    # Gaussian factors multiply the same k,k' moments for any Fermi level.
    # Each pair uniquely identifies q in the full commensurate meshes.
    moments = np.full((3,nt,nt),np.nan)
    grams = np.empty((len(fillings),3,nq,nm,nm),complex)
    joint = np.empty((len(fillings),3,nq))
    freqs = modes["energies_meV"]
    mass = np.sqrt(modes["masses"].repeat(3))
    pref = hbar**2*1e26/(atomic_mass*electron_volt*nq*wave.nk)
    defect = 0.
    from hashlib import sha256
    h = sha256()
    archive = out/"vertices"
    archive.mkdir(exist_ok=True)
    for iq,q in enumerate(qpoints):
        partners = v22_dense._kmap(wave.kpoints,q)
        labels = np.array([(i,j,n,m) for i,j in enumerate(partners)
                           for m in bands[j] for n in bands[i]],dtype=int).reshape(-1,4).T
        i,j,n,m = labels
        a,b = ids[i,n],ids[j,m]
        dd = (delta[:,i,n,:]*delta[:,j,m,:]).transpose(0,2,1)
        joint[:,:,iq] = dd.sum(axis=2)/wave.nk
        folded = ws.fold(dv,q)
        if np.max(abs(q*ws.repeats-np.rint(q*ws.repeats))) < 1e-8:
            defect = max(defect,float(abs(folded-v22_dense.fold_supercell(dv,ws.repeats,q)).max()))
        fields = torch.as_tensor(folded.reshape(-1,ng),device="cuda")
        local = np.empty((len(i),nm),complex)
        aa = torch.as_tensor(a,device="cuda")
        bb = torch.as_tensor(b,device="cuda")
        for start_idx in range(0,len(i),96):
            sl = slice(start_idx,start_idx+96)
            pairs = states[bb[sl]].conj()*states[aa[sl]]
            local[sl] = (pairs @ fields.T).cpu().numpy()
        total = local + kb(iq,labels)
        np.savez(archive/f"{iq:03d}.npz",labels=labels,g=total,q=q)
        h.update(bytes.fromhex(digest(archive/f"{iq:03d}.npz")))
        # Use real GEMM on mode products to evaluate every filling without
        # forming a [33, n_transitions, n_modes] complex temporary.
        products = total.conj()[:,:,None]*total[:,None,:]
        weighted = dd.reshape(-1,len(i)) @ products.view(float).reshape(len(i),-1)
        grams[:,:,iq] = weighted.view(complex).reshape(len(fillings),3,nm,nm)/wave.nk
        valid = freqs[iq] > .1
        if iq == 0:
            valid[:3] = False
        f = freqs[iq,valid]
        e = modes["eigenvectors"][iq].reshape(nm,nm)[valid]/mass
        kernel = abs(total @ e.T)**2 * (pref/f**2)
        moments[:,a,b] = np.stack([np.ones_like(f),np.log(f),f**2]) @ kernel.T
        if iq % 12 == 0:
            print("q",iq,q,len(i),defect)
    assert np.isfinite(moments).all()
    np.savez_compressed(out/"moments.npz", moments=moments, use=use,
                        energies=wave.energies, kpoints=wave.kpoints, nelec=wave.nelec)
    np.savez_compressed(out/"grams.npz",gram=grams,joint=joint,dos=dos,levels=levels,
                        fillings=fillings,widths=WIDTHS,qpoints=qpoints)
    meta["vertex_hashes_sha256"] = h.hexdigest()
    meta["moments_sha256"] = digest(out/"moments.npz")
    meta["grams_sha256"] = digest(out/"grams.npz")
    meta["wave_norm_max_error"] = float(wave.norm_error)
    meta["fold_max_error_eV_A"] = defect
    meta["timings_s"]["vertices_grams_and_pair_moments"] = perf_counter()-start
    save(out/"integrals.json",meta)
    import rigid_analyze
    rigid_analyze.analyze(out,parent,ref,meta,modes)
