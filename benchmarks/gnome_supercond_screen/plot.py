"""Draw the figure from summary.json and the unbroadened spectra."""
from pathlib import Path
import json
import re
import hashlib
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.ticker import MaxNLocator
from scipy.ndimage import gaussian_filter1d

mpl.rcParams.update({"font.size":10, "axes.labelsize":10, "axes.titlesize":10,
                     "xtick.labelsize":10, "ytick.labelsize":10, "legend.fontsize":10,
                     "font.family":"DejaVu Sans", "mathtext.fontset":"dejavusans",
                     "axes.linewidth":.8, "xtick.major.width":.8, "ytick.major.width":.8,
                     "xtick.major.size":3, "ytick.major.size":3, "axes.spines.top":False,
                     "axes.spines.right":False, "text.color":"#142b42", "axes.edgecolor":"#7890a0",
                     "axes.labelcolor":"#142b42","xtick.color":"#29435a","ytick.color":"#29435a"})
navy,green,orange,purple="#1D466D","#00887A","#C85819","#79458B"
gray="#658296"
def chem(name):
    return "$\\mathrm{"+re.sub(r"(\d+)",r"_{\1}",name)+"}$"


def draw(data, *, preview=False):
    counts=data["counts"]
    dense=data["dense"]
    hits=sorted(dense,key=lambda i:-dense[i]["results"][1]["tc_allen_dynes_K"])
    names={i:chem(data["metadata"][i]["formula"]) for i in hits}
    colors=dict(zip(hits,[green,orange,purple]+[navy]*len(hits)))
    fig=plt.figure(figsize=(17.78/2.54,24/2.54))
    def header(x,y,t):
        fig.text(x,y,t,weight="bold",va="center")
    header(.025,.97,"(a)  Screening at 0 GPa")
    header(.545,.97,"(b)  Fast score and coupling")
    a=fig.add_axes([.027,.71,.43,.223])
    keys=[("Catalog","catalog"),("Energy","decomp_le_25_meV"),("Elements","whitelist"),
          ("Light atoms","light_fraction_ge_045"),("Small cell","sites_le_10"),
          ("Selected","verified_cifs"),("Stable","dynamically_stable"),("QE","equilibrium_scf"),
          ("Metallic","metallic"),("Dense q","dense_evaluated")]
    for j,(label,key) in enumerate(keys):
        y=len(keys)-1-j
        n=counts[key]
        col=navy if j<5 else green
        a.text(0,y,label,ha="left",va="center")
        a.barh(y,.38*np.log10(1+n)/np.log10(1+counts['catalog']),left=.355,height=.51,color=col)
        a.text(1,y,f"{n:,}",va="center",ha="right",color=col)
    a.set(xlim=(0,1),ylim=(-.55,len(keys)-.45))
    a.set_axis_off()
    b=fig.add_axes([.555,.75,.41,.175])
    xdata=data["correlations_by_mRy"]["20"]
    rho=xdata["spearman"]["fast_x_DOS"]["lambda_epc"]
    for pt in xdata["samples"]:
        b.scatter(pt["fast_x_DOS"],pt["lambda_epc"],s=46,color=colors[pt["id"]],edgecolors="white",linewidths=.75,zorder=2)
    b.yaxis.set_major_locator(MaxNLocator(5))
    b.xaxis.set_major_locator(MaxNLocator(4))
    b.set_xlabel(r"Fast score $\times\,N(E_\mathrm{F})$")
    b.set_ylabel(r"$\lambda$",labelpad=1)
    b.margins(.12,.13)
    b.set_axisbelow(True)
    b.grid(axis="y",color="#d7e2e9")
    b.text(0,1.04,rf"Spearman $\rho$ = {rho:.2f}     $n$ = {len(hits)}" if rho is not None else "Insufficient variation", transform=b.transAxes)
    header(.025,.65,"(c)  Eliashberg spectra")
    c=fig.add_axes([.107,.443,.852,.175])
    for uid in hits[:3]:
        p=Path(dense[uid]["spectra_file"])
        assert hashlib.sha256(p.read_bytes()).hexdigest()==dense[uid]["spectra_sha256"]
        spec=json.loads(p.read_text())
        f=np.asarray(spec["frequencies_meV"]).ravel()
        w=np.asarray(spec["results"][1]["alpha2F_weights_meV_qnu"]).ravel()
        dx=.1
        edges=np.arange(0,max(f)+15,dx)
        h,_=np.histogram(f,edges,weights=w)
        curve=gaussian_filter1d(h/dx,2.0/dx,mode="constant")
        c.plot(edges[:-1]+dx/2,curve,label=names[uid],color=colors[uid],lw=1.4)
    c.set(xlabel=r"Phonon energy $\hbar\omega$ (meV)", ylabel=r"$\alpha^2F(\omega)$")
    c.set_xlim(left=0)
    c.set_ylim(bottom=0)
    c.yaxis.set_major_locator(MaxNLocator(4))
    c.legend(loc="lower right",bbox_to_anchor=(1.01,1.093),ncol=3,frameon=False,handlelength=1.1,
             columnspacing=1,handletextpad=.35,borderaxespad=0)
    c.grid(axis="y",color="#d7e2e9")
    header(.025,.354,"(d)  Predicted transition temperatures")
    header(.025,.317,"Compound")
    header(.688,.317,r"$T_\mathrm{c}$ (K)")
    header(.81,.317,r"$\lambda$")
    header(.875,.317,r"$\omega_\mathrm{log}$ (K)")
    d=fig.add_axes([.24,.079,.418,.222])
    for j,uid in enumerate(hits):
        values=dense[uid]["results"]
        temp=[s["tc_allen_dynes_K"] for s in values]
        y=len(hits)-1-j
        d.barh(y,temp[1],height=.54,color=colors[uid])
        d.plot([min(temp),max(temp)],[y]*2,lw=1.2,color="#172B3F",marker="|",ms=6,
               path_effects=[patheffects.withStroke(linewidth=2.15,foreground="white")])
        for x,label,align in [(.025,names[uid],"left"),(.76,f"{temp[1]:.2f}","right"),
                              (.85,f"{values[1]['lambda_epc']:.2f}","right"),
                              (.968,f"{values[1]['omega_log_K']:.1f}","right")]:
            d.text((x-.24)/.418,y,label,transform=d.get_yaxis_transform(),va="center",ha=align,color=colors[uid])
    d.set(ylim=(-.5,len(hits)-.5),xlim=(0,None),yticks=[],xlabel=r"Allen–Dynes $T_\mathrm{c}$ (K)")
    d.spines["left"].set_visible(False)
    d.xaxis.set_major_locator(MaxNLocator(5))
    d.set_axisbelow(True)
    d.grid(axis="x",color="#d7e2e9")
    if not preview:
        fig.savefig("gnome_screening_summary.png",dpi=600)
    else:
        fig.savefig("preview.png",dpi=145)
    plt.close(fig)


if __name__=="__main__":
    import sys
    draw(json.loads(Path("summary.json").read_text()), preview="--preview" in sys.argv)
