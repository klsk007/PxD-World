"""Primitive Bloch representation of the commensurate finite-displacement response.

All delta widths are VASP-style Gaussian sigmas in eV. No reference inputs.
Koretsune & Arita, Comput. Phys. Commun. 220, 239 (2017), Eqs. 5-8.
"""
import math
import numpy as np
import torch
from scipy.special import erfc

KB=8.617333262145e-5
HBAR=6.582119569e-16
AMU=1.036426965e-28
FREQ=1000*HBAR/math.sqrt(AMU)
WIDTHS=(.15,.20,.25)
MIN_HW=3.5

def ad(hw,lam,mu=.10):
    w=np.array(hw,dtype=float)
    x=np.array(lam,dtype=float)
    la=float(x.sum())
    assert np.isfinite(la) and np.all(x>=0) and np.all(w>0)
    wl=w2=mc=0.
    f1=f2=1.
    if la>0:
        wl=math.exp(float((x/la)@np.log(w)))
        w2=math.sqrt(float((x/la)@(w*w)))
        ratio=w2/wl
        f1=(1+(la/(2.46*(1+3.8*mu)))**1.5)**(1/3)
        f2=1+(ratio-1)*la**2/(la**2+(1.82*(1+6.3*mu)*ratio)**2)
        den=la-mu*(1+.62*la)
        if den>0: mc=wl*.001/(1.2*KB)*math.exp(-1.04*(1+la)/den)
    return dict(lambda_epc=la,wlog_meV=wl,wlog_K=wl*.001/KB,w2_meV=w2,
                f1=f1,f2=f2,Tc_AD_mu010_K=f1*f2*mc,Tc_McM_mu010_K=mc)

def qmode(a,cache,qi):
    # Force rows correspond to displacements at the origin, columns to response at t.
    qs=cache['cells'][qi]/np.array(cache['sc'])
    f=cache['phi']
    n=len(a)
    def ondev(x): return torch.as_tensor(x,device=f.device,dtype=torch.float64)
    phase=torch.exp(2j*math.pi*ondev(cache['cells']@qs))
    phi=torch.einsum('t,itj->ij',phase,f.cdouble())
    phi=(phi+phi.mH)/2
    # Bra in cell t, ket in t+L. Translation of the displaced atom to the
    # origin leaves the phase exp(-iq.t) exp(ik.L) for <k+q|dH|k>.
    dh=cache['dh']
    d=torch.einsum('t,dtlij->dlij',phase.conj(),dh.cdouble())
    eye=torch.eye(3,device=f.device,dtype=f.dtype).repeat(n,1)
    mass=ondev(a.get_masses()).sqrt().repeat_interleave(3)
    info={}
    def asr(prefix):
        info[prefix+'_phi']=float((phi@eye.cdouble()).abs().max())
        info[prefix+'_dh']=float(d.view(n,3,*d.shape[1:]).sum(0).abs().max())
    if qi==0:
        asr('before')
        P=(torch.eye(n*3,device=f.device,dtype=f.dtype)-eye@eye.T/n).cdouble()
        phi=P@phi@P
        d=(P@d.flatten(1)).reshape_as(d)
        asr('after')
        assert max(info['after_phi'],info['after_dh'])<1.e-8
        basis=torch.linalg.qr(mass[:,None]*eye,mode='complete').Q[:,3:].cdouble()
    else:
        basis=torch.eye(n*3,device=f.device,dtype=torch.complex128)
    basis=basis/mass[:,None]
    dyn=basis.mH@phi@basis
    values,modes=torch.linalg.eigh((dyn+dyn.mH)*.5)
    tol=torch.finfo(values.dtype).eps*len(phi)*values.abs().max()
    values=values.masked_fill(values.abs()<=tol,0.)
    hw=values.sign()*values.abs().sqrt()*FREQ
    active=hw>=MIN_HW
    z=(basis@modes[:,active])*(HBAR**2/(2*AMU*hw[active]*.001)).sqrt()
    vertex=(z.T@d.flatten(1)).view(z.shape[1],*d.shape[1:])
    return hw,vertex,info

def occupation(e,ne,s):
    # Bisection in double precision, insulating plateaus use the middle of the gap.
    nk,nb=e.shape
    assert 0<ne<2*nb
    a=e.detach().cpu().numpy()
    m=int(ne*nk/2)
    sorted_e=np.partition(a.ravel(),[max(0,m-1),m])
    shift=float((sorted_e[m-1]+sorted_e[m])*.5) if m and m==ne*nk/2 else float(sorted_e[m])
    lo,hi=shift-10*s,shift+10*s
    tail=a[(a>lo-7*s)&(a<hi+7*s)]
    frozen=int(np.sum(a<=lo-7*s))*2
    for _ in range(80):
        ef=(lo+hi)/2
        filling=(float(erfc((tail-ef)/s).sum())+frozen)/nk
        if abs(filling-ne)<1e-12: break
        if filling>ne: hi=ef
        else: lo=ef
    assert abs(filling-ne)<1e-9
    return ef,filling

def choose_k(a,vac,sc,dk=None):
    step=(.065 if vac is None else .040) if dk is None else dk
    b=2*np.pi*np.linalg.norm(np.linalg.inv(a.cell.array),axis=0)
    return tuple(1 if i==vac else s*math.ceil(max(16 if vac is None else 32,x/step)/s)
                 for i,(s,x) in enumerate(zip(sc,b)))

def bands(a,cache,mesh,ne,widths):
    h=cache['hr']
    dev=h.device
    nw=h.size(-1)
    grid=torch.cartesian_prod(*(torch.arange(n,device=dev,dtype=torch.float64)/n for n in mesh))
    l=torch.tensor(cache['L'],dtype=h.dtype,device=dev)
    phase=torch.exp(2j*math.pi*(grid@l.T))
    stride=max(1,1_200_000//nw**2)
    H=h.flatten(1).cdouble()
    eparts=[]
    uparts=[]
    for ph in phase.split(stride):
        hk=(ph@H).view(-1,nw,nw)
        eig,u=torch.linalg.eigh((hk+hk.mH)*.5)
        eparts.append(eig)
        uparts.append(u)
    e=torch.cat(eparts)
    u=torch.cat(uparts)
    del eparts,uparts
    fills=[occupation(e,ne,s) for s in widths]
    # Retain full numerical multiplets. Out-of-window weights are below exp(-36).
    keep=torch.stack([(e-ef).abs()<6*s for s,(ef,_) in zip(widths,fills)]).any(0)
    nr=max(1,int(keep.sum(1).max()))
    band=keep.to(torch.int32).argsort(dim=1,descending=True,stable=True)[:,:nr]
    e=e.gather(1,band)
    u=u.gather(2,band[:,None,:].expand(-1,nw,-1)).contiguous()
    same=(e[:,None,:]-e[:,:,None]).abs()<1.e-7
    e=(same*e[:,None,:]).sum(2)/same.sum(2)
    delta=torch.stack([torch.exp(-((e-ef)/s)**2)/(s*math.sqrt(math.pi))
                       for s,(ef,_) in zip(widths,fills)])
    v=[]
    for L in (l@torch.tensor(a.cell.array,dtype=h.dtype,device=dev)).T:
        vv=[]
        for ph,U in zip(phase.split(stride),u.split(stride)):
            op=((1j*ph*L)@H).reshape(-1,nw,nw)
            vv.append(U.mH@((op+op.mH)*.5)@U)
        v.append(torch.cat(vv)*same)
    # Common velocity scale cancels between numerator and denominator of lambda_tr.
    v=torch.stack(v,dim=1)
    return phase,u,v,delta,fills

@torch.no_grad()
def integrate_core(a,vac,cache,ne,dk=None,widths=WIDTHS,mesh=None):
    sc=cache['sc']
    mesh=choose_k(a,vac,sc,dk) if mesh is None else mesh
    assert all(k%s==0 for k,s in zip(mesh,sc))
    phase,u,v,delta,fills=bands(a,cache,mesh,ne,widths)
    dev=u.device
    nk,nw,nr=u.shape
    nq=math.prod(sc)
    dos=delta.sum((1,2))/nk
    speed=(delta*v.abs().square().sum((1,3))).sum((1,2))/nk
    normal=dos>1.e-12
    v2=torch.where(normal,speed/dos,0)
    joint=torch.zeros_like(dos)
    mode_l=[]
    mode_t=[]
    active_hw=[]
    qm=[]
    idx=torch.arange(nk,device=dev).reshape(mesh)
    audit={}
    for qi,iq in enumerate(cache['cells']):
        hw,V,info=qmode(a,cache,qi)
        audit.update(info)
        w=hw[hw>=MIN_HW]
        active_hw.extend(w.tolist())
        nm=len(w)
        to=torch.roll(idx,tuple(-int(j*k//s) for j,k,s in zip(iq,mesh,sc)),(0,1,2)).flatten()
        joint+=(delta.sum(2)*delta[:,to].sum(2)).sum(1)/(nk*nq)
        qm.append(dict(q=(iq/np.array(sc)).tolist(),frequencies_meV=hw.tolist(),active=nm))
        if not nm: continue
        # Restrict the pair contractions to nonnegligible tails. Accumulate in float64.
        use=torch.nonzero((delta.amax((0,2))>1e-16)&(delta[:,to].amax((0,2))>1e-16)).flatten()
        stride=max(1,5_000_000//(nm*nw*nw))
        c=dos.new_zeros((len(widths),nm))
        t=torch.zeros_like(c)
        W=V.transpose(0,1).reshape(len(cache['L']),-1).cfloat()
        for p in use.split(stride):
            if not p.numel(): continue
            j=to[p]
            pair=delta[:,j,:,None]*delta[:,p,None,:]
            g0=(phase[p].cfloat()@W).view(len(p),nm,nw,nw)
            g=(u[j,None].mH.cfloat()@g0)@u[p,None].cfloat()
            del g0
            c+=torch.einsum('skab,kmab->sm',pair,g.abs().square().double())
            for axis in range(3):
                dv=v[j,axis,None].cfloat()@g-g@v[p,axis,None].cfloat()
                t+=torch.einsum('skab,kmab->sm',pair,dv.abs().square().double())
        mode_l.append(2*c/(nk*nq*w*.001))
        mode_t.append(torch.where(v2[:,None]>0,t/(nk*nq*w*.001*v2[:,None]),0))
    def weights(terms):
        raw=torch.cat(terms,1) if terms else dos.new_zeros(len(dos),0)
        cond=normal&(joint>0)
        # Fermi-surface average divided by its own quadrature weight.
        ka=torch.where(cond[:,None],raw*dos[:,None]/joint[:,None],0.)
        usual=torch.where(normal[:,None],raw/dos[:,None],0.)
        return ka.cpu().numpy(),usual.cpu().numpy()
    lam,un=weights(mode_l)
    tr,untr=weights(mode_t)
    avg=lam.mean(0)
    avt=tr.mean(0)
    pred=ad(active_hw,avg)
    d=ad(active_hw,avt)
    offset=0
    for entry in qm:
        sl=slice(offset,offset+entry['active'])
        entry.update(lambda_modes=avg[sl].tolist(),lambda_tr_modes=avt[sl].tolist())
        offset=sl.stop
    hw=np.array([w for item in qm for w in item['frequencies_meV']])
    assert len(hw)==3*len(a)*nq-3 and offset==len(avg)
    views=[]
    for i,(s,(ef,fill)) in enumerate(zip(widths,fills)):
        views.append(dict(sigma_eV=s,fermi_eV=ef,filling=fill,dos_per_spin=float(dos[i]),
                          joint_dos=float(joint[i]),lambda_tr=float(tr[i].sum()),**ad(active_hw,lam[i]),
                          ordinary_double_delta=ad(active_hw,un[i])))
    pred.update(k_mesh=list(mesh),supercell=list(sc),q_count=nq,supercell_atoms=len(a)*nq,
                supercell_lengths_A=(a.cell.lengths()*sc).tolist(),n_wannier=nw,
                fermi_eV=fills[len(fills)//2][0],nelect=ne,smearings=views,asr=audit,q_modes=qm,
                N_EF_per_atom_states_eV=float(2*dos.mean()/len(a)),
                n_imag_optical=int((hw<0).sum()),n_soft_excluded=int(((hw>=0)&(hw<MIN_HW)).sum()),
                sc_fmax=cache['sc_fmax'],h_translation_max_eV=cache['h_translation_max_eV'],
                lambda_tr=d['lambda_epc'],Tc_tr_mu010_K=d['Tc_AD_mu010_K'],transport_moments=d,
                Tc_AD_mu013_K=ad(active_hw,avg,.13)['Tc_AD_mu010_K'],
                ordinary_double_delta=ad(active_hw,un.mean(0)),min_phonon_meV=MIN_HW)
    return pred

def integrate(model,a,vac,cache):
    ne,source=model.wannier_head.basis_spec.wannier_electrons_for_z(a.numbers)
    return dict(filling_source=source,**integrate_core(a,vac,cache,ne))
