"""Draw the six-panel comparison solely from exported benchmark data."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

BLUE, GOLD, TEAL, GREY = "#214CA0", "#BD501A", "#007B70", "#596675"


def spectrum(grid, w, sticks, sd):
    w, sticks = np.asarray(w).ravel(), np.asarray(sticks).ravel()
    return (np.exp(-.5*((grid[:, None]-w)/sd)**2) @ sticks)/(np.sqrt(2*np.pi)*sd)


def plot(root):
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "legend.fontsize": 10,
                         "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.labelsize": 10,
                         "axes.spines.right": False, "axes.spines.top": False,
                         "axes.edgecolor": "#526070", "text.color": "#192638",
                         "axes.labelcolor": "#192638", "xtick.color": "#38465B",
                         "ytick.color": "#38465B", "axes.linewidth": .8,
                         "xtick.major.size": 3, "ytick.major.size": 3, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(3, 2, figsize=(7, 8.15))
    fig.subplots_adjust(left=.109, right=.97, top=.90, bottom=.076, wspace=.29, hspace=.57)
    meta = json.loads((root/"summary.json").read_text())
    index = meta["primary_sigma_index"]
    for col, (case, name) in enumerate([("mgb2", "MgB₂"), ("h3s", "H₃S")]):
        data = json.loads((root / f"{case}_epc.json").read_text())
        modes = np.load(root / f"phonons/{case}.npz")
        ax, parity, widths = axes[:, col]
        ax.set_title(name, weight="bold", pad=12)
        point = data["runs"][meta["primary_run"]]
        w = modes["energies_meV"]
        x = np.linspace(0, [110, 255][col], 1200)
        sd = [2., 5.][col]
        e = modes["dfpt_meV"]
        lam = modes["dfpt_lambda"][index].copy()
        lam[0, :3] = 0.
        for energy, weights, color, style in [
            (w, point["local"]["results"][index]["alpha2F_weights_meV_qnu"], TEAL, ":"),
            (w, point["results"][index]["alpha2F_weights_meV_qnu"], BLUE, "-"),
            (e, lam*e/(2*len(e)), GOLD, "--"),
        ]:
            ax.plot(x, spectrum(x, energy, weights, sd), color=color, lw=1.65, ls=style)
        ax.set_xlim(0, x[-1])
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Phonon energy (meV)")
        if not col:
            ax.set_ylabel(r"$\alpha^2 F(\omega)$")
        xyz = np.load(root / f"source_data/{case}_potential.npz")
        v = xyz["scf_locpot"]
        err = xyz["converged_python"]-v
        parity.axhline(0, color=GREY, lw=.8)
        parity.scatter(v, err, c=BLUE, s=4, alpha=.42, linewidths=0)
        parity.set_xlabel("SCF derivative (eV/Å)")
        if not col:
            parity.set_ylabel("PxD − SCF (eV/Å)")
        metric = data["summary"]["potential"]["converged"]["python_vs_scf"]["relative_l2"]*100
        parity.set_title(f"Relative L² error  {metric:.2f}%", pad=6)
        parity.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
        sig = modes["sigma_Ry"][:5]*1000
        for n, color, ls, marker in [(8, GREY, "-.", "x"), (meta["primary_k_mesh"][0], BLUE, "-", "o")]:
            run = data["runs"]["converged_converged" + (f"_k{n}" if n != 8 else "")]
            widths.plot(sig, [s["lambda_epc"] for s in run["results"]],
                        color=color, marker=marker, ms=4, lw=1.4, ls=ls, label=f"PxD {n}³")
        widths.plot(sig, [r["direct_222"]["lambda"] for r in data["phonons"]["references"][:5]],
                    color=GOLD, ls="--", lw=1.6, marker="s", ms=4, label="QE")
        widths.set_xticks(sig)
        widths.set_xlabel(r"Electronic width $\sigma$ (mRy)")
        if not col:
            widths.set_ylabel(r"Total $\lambda$")
        widths.set_ylim(bottom=0)
        widths.legend(loc="upper right", frameon=False, handlelength=1.5, borderaxespad=.2)
        for a in (ax, parity, widths):
            a.grid(axis="y", color="#DCE3EC", lw=.5)
            a.set_axisbelow(True)
            a.yaxis.set_major_locator(MaxNLocator(nbins=4))
    for ax, letter in zip(axes.ravel(), "abcdef"):
        ax.text(-.165, 1.04, f"({letter})", transform=ax.transAxes, weight="bold")
    handles = [Line2D([], [], color=c, lw=1.8, ls=s, label=title) for c,s,title in [
        (BLUE,"-","PxD with PAW"), (TEAL,":","Smooth only"), (GOLD,"--","QE DFPT, 2³ q points")]]
    fig.legend(handles=handles, loc="upper center", frameon=False, ncol=3, bbox_to_anchor=(.52, .995))
    fig.savefig(root / "supercond_epc_comparison.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("benchmarks/pxd_world_v21_supercond"))
    plot(parser.parse_args().root)
