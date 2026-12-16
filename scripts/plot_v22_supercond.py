"""Render the v2.2 comparison directly from the verified, archived arrays."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]/"benchmarks/pxd_world_v22_supercond"
INK = "#142c40"
STYLES = [
    dict(color="#038576", ls="-", lw=1.65, label="PxD + ML", marker="o"),
    dict(color="#435bc0", ls="-", lw=1.5, label="PxD + DFPT", marker="s"),
    dict(color="#ce5c1d", ls="--", lw=1.5, label="QE DFPT", marker="^"),
]


def plot(summary=None):
    plt.rcParams.update({
        "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "text.color": INK, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.linewidth": .8,
        "xtick.major.width": .8, "ytick.major.width": .8,
        "xtick.major.size": 3., "ytick.major.size": 3.,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    if summary is None:
        summary = json.loads((ROOT/"summary.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(3, 2, figsize=(17.78/2.54, 20.5/2.54),
                             gridspec_kw=dict(height_ratios=[1.1, 1, .8]))
    fig.subplots_adjust(left=.112, right=.974, top=.895, bottom=.088, wspace=.33, hspace=.63)
    for i, ax in enumerate(axes.flat):
        ax.text(-.17, 1.06, "("+chr(97+i)+")", transform=ax.transAxes, fontweight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbe2e9", lw=.65)
        ax.yaxis.set_major_locator(MaxNLocator(5, min_n_ticks=3))
    for j, (case, heading) in enumerate([("mgb2", "MgB₂   ·   6×6×4"), ("h3s", "H₃S   ·   6×6×6")]):
        data = summary[case]
        dense = json.loads((ROOT/f"{case}_dense_epc.json").read_text(encoding="utf-8"))
        with np.load(ROOT/f"phonons/{case}_reference.npz") as archive:
            ref = archive["lambda_qnu"][:5]
        pred = dense["converged"]
        ax = axes[0, j]
        ax.set_title(heading, fontweight="bold", pad=7)
        xmax = (100, 245)[j]
        for arm, style in zip(("ml", "dfpt", "ref"), STYLES):
            energy = np.array(pred["dfpt" if arm == "ref" else arm]["frequencies_meV"])
            couplings = ref if arm == "ref" else np.array([r["lambda_qnu"] for r in pred[arm]["results"]])
            contribution = couplings[3].ravel()[3:]/len(energy)
            freq = energy.ravel()[3:]
            order = np.argsort(freq)
            ax.step(np.r_[0, freq[order], xmax], np.r_[0, contribution[order].cumsum(), contribution.sum()],
                    where="post", **{k: v for k, v in style.items() if k != "marker"})
            axes[1, j].plot(dense["smearing_mRy"], couplings[:, :, :].reshape(5, -1)[:, 3:].sum(1)/len(energy),
                            **style, markersize=4, markeredgewidth=.7, markerfacecolor="white")
        ax.set(xlim=(0, xmax), xlabel="Phonon energy (meV)", ylabel="Cumulative λ", ylim=(0, None))
        ax.set_xticks([0, 25, 50, 75, 100] if not j else [0, 60, 120, 180, 240])
        axes[1, j].set(xlabel="Electronic smearing (mRy)", ylabel="λ", xticks=[5, 10, 15, 20, 25])
        axes[1, j].axvline(20, color="#8090a1", ls=":", lw=1, zorder=.5)
        ax = axes[2, j]
        for k, (version, mode, label, color) in enumerate([
                ("v22", "frozen_trial", "Frozen trial", "#97a4b4"),
                ("v21", "converged", "v2.1 SCF", "#517094"),
                ("v22", "converged", "v2.2 SCF", "#038576")]):
            row = data[version][mode]
            errors = [row["qe_valence_drho_relative_L2"]*100, abs(row["signed_gap_error_percent"])]
            ax.bar(np.array([0, 1])+.23*(k-1), errors, width=.209, color=color, label=label)
        ax.set_xticks([0, 1], [r"$\partial\rho/\partial u$", "Optical gap"])
        ax.set_ylabel("Relative error (%)")
        ax.set_ylim(bottom=0)
    for a, y in [(axes[1, 0], .963), (axes[2, 0], .029)]:
        fig.legend(*a.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.51, y),
                   ncol=3, frameon=False, columnspacing=1.6, handlelength=1.9, handletextpad=.6)
    fig.savefig(ROOT/"supercond_v22_dense_comparison.png", dpi=600, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()

