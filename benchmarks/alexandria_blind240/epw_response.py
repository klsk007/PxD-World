"""Geometry-only finite differences and fixed-cell internal relaxation."""
from pathlib import Path
import numpy as np
import spglib
import torch
import itertools, math, time
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.optimize import BFGS
from pxd_epc import PxDEPCModel
from pxd_epc.graph import build_crystal_graph
from pxd_epc import wannier_epw as epw

ROOT=Path("/path/to/hpc_home/running/PxD_EPC")
CKPT=ROOT/"runs/multisc_04c7ecc_beta/wannier_epw/PxD-ERC-Wannier-MultiDomain-beta.pt"
BACK=ROOT.parent/"eqv3_nep_v1/omat24_gradient.pt"
YAML=ROOT/"repo_04c7ecc/eden-readout.yaml"
STEP=0.015

def load_model():
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    model=PxDEPCModel.from_checkpoint(str(CKPT),eqv3_checkpoint=str(BACK),eden_yaml_path=str(YAML),device="cuda:0")
    model.eval()
    model.wannier_head.eval()
    print("model",CKPT,torch.cuda.get_device_name(0),model.config.cutoff,model.wannier_head.tb_cutoff)
    return model

def geometry(m):
    a=Atoms(m['symbols'],positions=m['positions'],cell=m['cell'],pbc=True)
    a.wrap()
    vacuum=None
    if m['dim']=='2D':
        s=np.sort(a.get_scaled_positions()%1.,axis=0)
        gaps=np.diff(s,axis=0,append=s[:1]+1).max(0)/np.linalg.norm(np.linalg.inv(a.cell.array),axis=0)
        vacuum=int(gaps.argmax())
        assert gaps[vacuum]>7.5
    return a,vacuum

def mesh_sc(a,vacuum):
    # Cover as many periodic directions as possible first, then minimize log length deficits.
    lens=a.cell.lengths()
    options=[]
    for s in itertools.product(*[[1] if i==vacuum else range(1,max(2,math.ceil(8.0/x))+1) for i,x in enumerate(lens)]):
        if math.prod(s)*len(a)>48: continue
        score=sum(max(0.,math.log(8./(x*k)))**2 for i,(x,k) in enumerate(zip(lens,s)) if i!=vacuum)
        options.append((-sum(k>1 for k in s),score,math.prod(s),s))
    return min(options)[-1]

@torch.no_grad()
def frame(model,a,r=None,plan=None):
    ref=next(model.bridge.parameters())
    g=build_crystal_graph(a,cutoff=model.config.cutoff,device=ref.device,dtype=ref.dtype)
    out=model.forward_graph(g,compute_forces=True,compute_stress=False)
    f=out["forces"].detach().double()
    if r is None:
        return float(out["energy"].detach()),f.cpu().numpy()
    h=model.wannier_head(out["h_1"].detach(),out["flow_info"]["s_1"].detach(),g.z,g.pos,g.cell,r,r_plan=plan)
    return f.flatten(),h.detach()

def symmetry(a):
    c=a.cell.array
    s=a.get_scaled_positions()
    ops=spglib.get_symmetry((c,s,a.numbers),symprec=1.e-4)
    pairs=[]
    for R,t in zip(ops['rotations'],ops['translations']):
        diff=(s@R.T+t)[:,None,:]-s[None,:,:]
        dist=np.linalg.norm((diff-np.rint(diff))@c,axis=2)
        p=dist.argmin(1)
        assert (a.numbers[p]==a.numbers).all() and len(set(p))==len(a) and dist.min(1).max()<2e-4
        pairs.append((np.argsort(p),np.linalg.inv(c)@R.T@c))
    def project(v):
        v=v-v.mean(0)
        return np.mean([v[p]@U for p,U in pairs],axis=0)
    return project,len(pairs)

def maxnorm(x):
    return float(np.linalg.norm(x,axis=1).max())

def relax(model,a):
    a=a.copy()
    start=a.positions.copy()
    project,ns=symmetry(a)
    opt=BFGS(a,maxstep=.045,logfile=None)
    trace=[]
    best=None
    reason='steps'
    for it in range(31):
        e,f=frame(model,a)
        pf=project(f)
        fm=maxnorm(f)
        if not np.isfinite(e+fm): raise ValueError('nonfinite PES')
        trace.append([e,fm,maxnorm(pf)])
        if best is None or fm<best[0]:
            best=(fm,a.positions.copy(),it)
        if fm<=.010:
            reason='converged'
            break
        if maxnorm(pf)<1.e-6:
            reason='symmetry_limit'
            break
        if it==30: break
        a.calc=SinglePointCalculator(a,energy=e,forces=pf)
        opt.step()
        d=project(a.positions-start)
        if maxnorm(d)>.25:
            reason='displacement_guard'
            break
        a.positions[:]=start+d
    a.positions[:]=best[1]
    a.calc=None
    return a,dict(fmax_before=trace[0][1],fmax_after=best[0],reason=reason,steps=len(trace)-1,
                  selected_step=best[2],max_shift_A=maxnorm(a.positions-start),symmetry_operations=ns,
                  positions=a.positions.tolist(),energy_fmax_projected_trace=trace)

@torch.no_grad()
def response(model,a,sc,step=STEP):
    b=a.repeat(sc)
    head=model.wannier_head
    ref=next(model.bridge.parameters())
    dev=ref.device
    r,deg=epw.enumerate_lattice_r_vectors(b.cell.array,head.tb_cutoff+step,b.positions)
    def tensor(x): return torch.as_tensor(x,dtype=ref.dtype,device=dev)
    plan=head.prepare_r_plan(r,tensor(b.positions),tensor(b.cell.array))
    f0,h=frame(model,b,r,plan)
    nw=head.basis_spec.layout_for_z(a.numbers)[1]
    nc=math.prod(sc)
    assert h.shape[-1]==nw*nc and np.all(deg==1.)
    # Pack only the nonzero primitive hopping support plus its displacement margin.
    cells=np.array(list(itertools.product(*map(range,sc))))
    Ls,_=epw.enumerate_lattice_r_vectors(a.cell.array,head.tb_cutoff+step+1.e-4,a.positions)
    dest=cells[:,None,:]+Ls[None,:,:]
    ri={tuple(x):i for i,x in enumerate(r)}
    R=np.array([[ri.get(tuple(x),-1) for x in y] for y in dest//sc])
    mask=R>=0
    i,l=np.where(mask)
    j=np.ravel_multi_index((dest[mask]%sc).T,sc)
    idx=tuple(torch.tensor(x,device=dev) for x in (R[mask],i,j))
    def pack(v):
        x=v.view(len(r),nc,nw,nc,nw).transpose(2,3)[idx]
        y=x.new_zeros((nc,len(Ls),nw,nw))
        y[i,l]=x
        return y
    hp=pack(h)
    hr=hp.double().mean(0)
    noise=float((hp-hr).abs().max())
    assert abs(float(h.double().square().sum()-hp.double().square().sum()))<1.e-5
    del h,hp
    nd=3*len(a)
    phi=torch.empty(nd,nc,nd,device=dev,dtype=torch.float64)
    dh=torch.empty(nd,nc,*hr.shape,device=dev,dtype=ref.dtype)
    for d in range(nd):
        plus,minus=b.copy(),b.copy()
        plus.positions[divmod(d,3)]+=step
        minus.positions[divmod(d,3)]-=step
        fp,hp=frame(model,plus,r,plan)
        fm,hm=frame(model,minus,r,plan)
        phi[d]=((fm-fp)/(2*step)).reshape(nc,nd)
        dh[d]=pack(hp.sub_(hm).div_(2*step))
        del fp,fm,hp,hm
    assert torch.isfinite(phi).all() and torch.isfinite(dh).all()
    return dict(phi=phi,dh=dh,hr=hr,L=Ls,cells=cells,sc=sc,
                h_translation_max_eV=noise,sc_fmax=maxnorm(f0.view(-1,3).cpu().numpy()))

