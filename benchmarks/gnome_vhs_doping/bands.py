"""Near-EF band samples and DOS from equilibrium QE meshes only."""
from pathlib import Path
import json,re
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from scipy.constants import physical_constants

ink="#122c40"
blue="#195f94"
teal="#00877a"
red="#ba532e"
gray="#637987"
def formula(name):
    return r"$\mathrm{"+re.sub(r"(\d+)",r"_{\1}",name)+"}$"
def plot():
    manifest=json.loads(Path("manifest.json").read_text())
    paths=[Path("qe")/name for name in manifest if (Path("qe")/name/"result.json").is_file()]
    nrow=(len(paths)+1)//2
    mpl.rcParams.update({"font.size":10,"font.family":"DejaVu Sans","axes.spines.top":False,
                         "axes.spines.right":False,"axes.edgecolor":"#9babb8","text.color":ink,
                         "axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,"mathtext.fontset":"dejavusans"})
    fig=plt.figure(figsize=(17.78/2.54,2.69*nrow+.43),facecolor="white")
    h=fig.get_figheight()
    fig.text(.09,1-.22/h,"20 mRy   /   NM bands",weight="bold")
    for x,text,c in [(.46,"Total DOS",blue),(.64,"H 1s",red),(.76,"Zr + Nb d",teal)]:
        fig.text(x,1-.22/h,text,color=c,weight="bold")
    for i,p in enumerate(paths):
        x=.09+(i%2)*.48
        top=1-(.71+2.69*(i//2))/h
        a=fig.add_axes([x,top-1.79/h,.234,1.79/h])
        b=fig.add_axes([x+.254,top-1.79/h,.126,1.79/h])
        data=json.loads((p/"result.json").read_text())
        with np.load(p/"bands.npz") as f:
            bands=dict(f)
        E=bands["energies_rel_eV"]
        k=bands["kpoints"]
        fu=data["fu_per_cell"]
        fermi=data["qe_fermi_eV"]
        # A common fractional path, including the second-cell folding in D.
        points=np.array([[0,0,0],[0,3,3],[0,3,0],[0,0,0],[3*fu,3,3]])/6
        pos=np.vstack([np.linspace(start,end,3,endpoint=False) for start,end in zip(points[:-1],points[1:])]+[points[-1:]])
        d=k[:,None]-pos
        d=np.linalg.norm(d-np.rint(d),axis=2)
        assert d.min(0).max()<1e-6
        select=d.argmin(0)
        from ase.io import read
        cell=read(Path("gpu")/p.name/"relaxed.traj").cell.reciprocal()
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pos,axis=0)@cell,axis=1))]
        for xx in arc[3::3]:
            a.axvline(xx,color="#deE7ed",lw=.7,zorder=0)
        # Mark actual eigenvalues. Join adjacent band indices only as visual guides.
        a.plot(arc,E[select],lw=.65,color="#91afc8",zorder=1)
        hs=bands["weight_H_s"]
        a.scatter(np.broadcast_to(arc[:,None],E[select].shape),E[select],s=5+125*hs[select],
                  color=blue,ec="white",lw=.27,zorder=2,clip_on=True)
        a.set_xticks(arc[::3],["Γ","A","B","Γ","D"])
        a.set_xlim(-.03*arc[-1],1.03*arc[-1])
        a.set_ylabel(r"$E-E_{\mathrm{F}}$ (eV)")
        a.set_yticks([-1,0,1])
        for ax in [a,b]:
            ax.set_ylim(-1.35,1.35)
            ax.axhline(0,color=gray,lw=.65,ls="--",zorder=0)
            ax.tick_params(length=2.5,pad=3)
        b.set_yticks([])
        sigma=.020*physical_constants["Rydberg constant times hc in eV"][0]
        axis=np.linspace(-1.35,1.35,321)
        kernels=2*np.exp(-((axis[:,None,None]-E)/sigma)**2)/(len(k)*fu*sigma*np.sqrt(np.pi))
        d_weight=bands.get("weight_Zr_d",0.)+bands.get("weight_Nb_d",0.)
        for weight,c in [(1.,blue),(d_weight,teal),(hs,red)]:
            dos=(kernels*weight).sum(axis=(1,2))
            b.plot(dos,axis,color=c,lw=1.4)
            if c==blue:
                np.testing.assert_allclose(dos[160],data["N_EF_states_eV_fu"],rtol=1e-6)
                b.fill_betweenx(axis,dos,color=c,alpha=.08)
        b.set_xlim(left=0)
        b.xaxis.set_major_locator(mpl.ticker.MaxNLocator(2,integer=True,prune="upper"))
        b.set_xlabel("DOS",labelpad=0)
        fig.text(x-.046,top+.12/h,f"({chr(97+i)})   "+formula(p.name),weight="bold")
        fig.text(x+.374,top+.12/h," × ".join(map(str,data["input"]["k_mesh"])),ha="right",color=gray)
    fig.savefig("equilibrium_bands.png",dpi=600)
    fig.savefig("bands_preview.png",dpi=150)
    plt.close(fig)
if __name__=="__main__":
    plot()
