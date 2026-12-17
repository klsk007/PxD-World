"""Rebuild the 17.78 cm figure and numerical source files from audited outputs."""
import json,csv
from pathlib import Path
import numpy as np
from scipy.special import erfc
from scipy.ndimage import gaussian_filter1d
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from bands import formula,ink,gray
from summarize import TC,get,digest
aqua="#007B70"
navy="#18588d"
colors=["#BC511B","#8A4399","#8C660B","#C53967"]
markers=["D","s","^","P"]
rule="#dae4e9"
source=Path("source_data/vhs_doping_summary")
def series(name,header,rows):
    with (source/name).open("w",newline="",encoding="utf8") as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def spectra(record):
    path=Path(record["spectra_file"])
    assert digest(path)==record["spectra_sha256"]
    data=get(path)
    e=np.asarray(data["frequencies_meV"]).ravel()
    w=np.asarray(data["results"][1]["alpha2F_weights_meV_qnu"]).ravel()
    mask=w>0
    np.testing.assert_allclose((2*w[mask]/e[mask]).sum(),record["results"][1]["lambda_epc"],rtol=1e-9)
    return e[mask],w[mask]

def draw(data,preview_only=False):
    source.mkdir(parents=True,exist_ok=True)
    refs=data["parents"]
    cases=data["ordered"]
    hits=[k for k,r in cases.items() if r["dense_epc"]]
    style=dict(zip(hits,zip(colors,markers)))
    mpl.rcParams.update({"font.size":10,"axes.labelsize":10,"axes.titlesize":10,
        "xtick.labelsize":10,"ytick.labelsize":10,"legend.fontsize":10,
        "font.family":"DejaVu Sans","mathtext.fontset":"dejavusans","axes.linewidth":.8,
        "xtick.major.width":.8,"ytick.major.width":.8,"xtick.major.size":3,"ytick.major.size":3,
        "axes.spines.top":False,"axes.spines.right":False,"text.color":ink,"axes.edgecolor":"#8097a7",
        "axes.labelcolor":ink,"xtick.color":ink,"ytick.color":ink,"svg.fonttype":"none"})
    fig=plt.figure(figsize=(17.78/2.54,24.7/2.54))
    def label(x,y,text):
        fig.text(x,y,text,weight="bold",va="center")
    label(.02,.976,"(a)   Predicted transition")
    label(.536,.976,"(b)   Charge to reach the peak")
    a=fig.add_axes([.093,.716,.372,.188])
    b=fig.add_axes([.596,.716,.38,.188])
    for ax in (a,b):
        ax.grid(axis="y",color=rule,linewidth=.7)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(5))
    sample=[]
    shift=[]
    for j,(name,row) in enumerate(refs.items()):
        tag=row["rigid"]["id"]
        c=[navy,aqua][j]
        curves=get(f"rigid/{tag}/curves.json")
        tc=np.array([[x[TC] for x in curves if x["sigma_mRy"]==s] for s in [15,20,25]])
        grid=[x["delta_ne"] for x in curves if x["sigma_mRy"]==20]
        a.fill_between(grid,tc.min(0),tc.max(0),color=c,alpha=.15,lw=0)
        a.plot(grid,tc[1],lw=1.65,color=c)
        a.scatter(grid[::10],tc[1,::10],s=10,c=c,edgecolors="white",lw=.35,zorder=3)
        sample.extend([[name,x,*v] for x,v in zip(grid,tc.T)])
        fig.text(.084+.192*j,.936,formula(name),color=c,ha="left")
        bands=np.load(f"parents/{tag}/bands.npz")["energies_eV"]
        reference=row["parent"]["results"][1]
        ef=reference["gaussian_fermi_eV"]
        lab=row["reference_DOS"]
        energy=np.linspace(0,.48,241)
        dose=np.array([erfc((bands-ef-e)/reference["sigma_eV"]).sum()/len(bands)-lab["nelec"] for e in energy])
        np.testing.assert_allclose(dose[-1],row["rigid"]["target_0p48"][1]["delta_ne"],atol=1e-10)
        shift.extend([[name,x,e] for x,e in zip(dose,energy)])
        b.plot(dose,energy,color=c,lw=1.65)
        b.scatter(dose[-1],.48,c=c,s=24,zorder=4,edgecolors="white",lw=.5)
        b.annotate(f"{dose[-1]:.2f}",(dose[-1],.48),xytext=[(-13,7),(5,-16)][j],ha="center",color=c,textcoords="offset points")
    series("rigid_Tc.csv",["parent","e_per_fu","15mRy_K","20mRy_K","25mRy_K"],sample)
    series("charge.csv",["parent","e_per_fu","shift_eV"],shift)
    b.axhline(.48,lw=1,color=gray,ls="--")
    b.text(.06,.51,"+0.48 eV",color=gray)
    b.axvspan(0,1,color="#e8eff4",zorder=-1)
    b.axvline(1,color="#92aabd",lw=.9,ls=":")
    b.set(xlim=(0,3.22),ylim=(0,.59),xticks=[0,1,2,3],yticks=np.arange(0,.6,.1),
          xlabel="Added electrons per f.u.",ylabel=r"$\Delta E_{\mathrm{F}}$ (eV)")
    fig.text(.593,.936,"EPC range shaded",color=gray)
    a.set(xlim=(-.015,1.048),xticks=[0,.25,.5,.75,1],xticklabels=["0","0.25","0.5","0.75","1"],
          ylabel=r"$T_\mathrm{c}$ (K)",xlabel="Added electrons per f.u.")
    for name in hits:
        c,marker=style[name]
        point=cases[name]
        values=[r[TC] for r in point["dense_epc"]["results"]]
        y=values[1]
        a.errorbar(point["nominal_e_per_fu"],y,yerr=[[y-min(values)],[max(values)-y]],
                   fmt=marker,ms=5.7,mec="white",mew=.6,color=c,lw=1.45,capsize=4,zorder=6)
    a.margins(y=.15)
    label(.02,.624,"(c)   Eliashberg spectra at 20 mRy")
    cax=fig.add_axes([.093,.391,.881,.162])
    curves={"LiZrH6Ru":spectra(refs["LiZrH6Ru"]["parent"])}
    curves.update({n:spectra(cases[n]["dense_epc"]) for n in hits})
    dx=.1
    edges=np.arange(0,max(max(pair[0]) for pair in curves.values())+12,dx)
    axis=(edges[:-1]+edges[1:])/2
    out=[axis]
    for j,(name,(e,w)) in enumerate(curves.items()):
        line=gaussian_filter1d(np.histogram(e,bins=edges,weights=w)[0]/dx,2/dx,mode="constant")
        out.append(line)
        c,m=style.get(name,(navy,None))
        cax.plot(axis,line,color=c,ls="--" if not j else "-",lw=1.15,alpha=.98)
        sx=.052+.231*j
        fig.text(sx,.582,formula(name),color=c)
        if m:
            cax.plot([sx-.014],[.588],marker=m,ms=6,color=c,transform=fig.transFigure,clip_on=False)
    series("alpha2F_display.csv",["phonon_energy_meV",*curves],zip(*out))
    cax.set_xlim(0,edges[-1])
    cax.set_ylim(bottom=0)
    cax.set_xlabel("Phonon energy (meV)")
    cax.set_ylabel(r"$\alpha^2 F(\omega)$")
    cax.set_axisbelow(True)
    cax.grid(axis="y",color=rule,linewidth=.65)
    cax.yaxis.set_major_locator(MaxNLocator(4))
    label(.02,.304,"(d)   Ordered cells at 0 GPa")
    d=fig.add_axes([.016,.01,.968,.274])
    d.set(xlim=(0,1),ylim=(-.57,9.2))
    d.set_axis_off()
    coord=[.027,.25,.355,.468,.566,.665,.77,.935]
    def put(y,texts,colors=None,bold=False):
        for i,(x,s) in enumerate(zip(coord,texts)):
            d.text(x,y,s,va="center",ha="left" if i==0 else "center",
                 color=colors[i] if colors else ink,weight="bold" if bold else "normal")
    put(8.65,["Crystal",r"$\Delta n_e$",r"$\omega_{\min}$",r"$N(E_F)$","H 1s",r"$M_{\rm abs}$",r"$\Delta E$","Result"],bold=True)
    put(7.93,["","e/f.u.","meV",r"eV$^{-1}$",r"eV$^{-1}$",r"$\mu_B$","meV",r"$T_{\rm c}$ (K)"],[gray]*8)
    d.axhline(7.46,color="#869bab",lw=.75)
    table=[]
    for i,(name,row) in enumerate(cases.items()):
        y=7-i
        dose=row["nominal_e_per_fu"]
        freq=row["limiting_mesh"]["min_nontranslation_meV"]
        stable=row["dynamically_stable"]
        if i%2==0:
            d.axhspan(y-.48,y+.48,color="#f0f5f7",lw=0)
        qe=row["qe"]
        vals=[qe["N_EF_states_eV_fu"],qe["H_PDOS_EF_states_eV_fu"],
              qe["spin"]["absolute_magnetization_muB_fu"],qe["spin"]["delta_E_meV_fu"]] if qe else [None]*4
        if row["dense_epc"]:
            outcome=row["dense_epc"]["results"][1][TC]
            color,m=style[name]
            d.plot(.012,y,marker=m,color=color,ms=5.5)
            txt=f"{outcome:.2f}"
        else:
            txt=("Soft, FM" if qe else "Soft") if not stable else "FM"
            outcome=txt
            color="#964227" if not stable else "#6A4384"
        ftext=["—" if v is None else f"{v:.{nd}f}".replace("-","−") for v,nd in zip(vals,[2,2,3,2])]
        if qe and vals[3]>0:
            ftext[3]="+"+ftext[3]
        put(y,[formula(name),f"{dose:.1f}",f"{freq:.2f}".replace("-","−"),*ftext,txt],
            [ink,gray,ink if stable else "#ab421f",ink,ink,ink,ink,color])
        table.append([name,dose,freq,*vals,outcome])
    series("screen.csv",["formula","dose","min_meV","N","H","M_abs","delta_E_meV","outcome_or_Tc_K"],table)
    d.axhline(-.5,color="#869bab",lw=.75)
    if not preview_only:
        fig.savefig("vhs_doping_summary.png",dpi=600)
        fig.savefig("vhs_doping_summary.svg")
    fig.savefig("preview.png",dpi=150)
    plt.close(fig)
if __name__=="__main__":
    draw(get("summary.json"))
