#!/usr/bin/env python3
"""Plot 5-structure deformed hydride VASP NSCF vs Wannier band structure benchmark."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DIR = Path(__file__).resolve().parent
NAVY = "#1A355B"
TEAL = "#156B75"
RUST = "#B54A28"
ORANGE = "#D9822B"
PLUM = "#5B3E8A"
SLATE = "#5B6C7A"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "axes.linewidth": 0.72,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
})


def k_distance(k_frac: np.ndarray, cell: np.ndarray) -> np.ndarray:
    recip = 2.0 * np.pi * np.linalg.inv(cell).T
    k_cart = k_frac @ recip
    dk = np.linalg.norm(np.diff(k_cart, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(dk)])


def main():
    res = json.loads((DIR / "nscf_band_bench5_results.json").read_text(encoding="utf-8"))
    npz = np.load(DIR / "nscf_band_bench5_curves.npz", allow_pickle=True)

    order = [
        ("H3S_175GPa_mode_03", r"$\mathrm{H_3S}$ 175 GPa (optical mode)"),
        ("H3S_175GPa_rattle_chg_03", r"$\mathrm{H_3S}$ 175 GPa (rattle)"),
        ("CaH6_185GPa_mode_03", r"$\mathrm{CaH_6}$ 185 GPa (optical mode)"),
        ("CaH6_185GPa_rattle_chg_03", r"$\mathrm{CaH_6}$ 185 GPa (rattle)"),
        ("LaH10_195GPa_mode_03", r"$\mathrm{LaH_{10}}$ 195 GPa (optical mode)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(7.09, 4.45))
    axes_flat = axes.ravel()
    letters = ["a", "b", "c", "d", "e", "f"]

    for idx, (cid, title) in enumerate(order):
        ax = axes_flat[idx]
        c = res["cases"][cid]
        k_path = npz[f"{cid}__k_path"]
        cell = npz[f"{cid}__cell"]
        s = k_distance(k_path, cell)
        e_dft = npz[f"{cid}__dft"]
        e_conv = npz[f"{cid}__conv"]
        e_froz = npz[f"{cid}__froz"]
        e_wann = npz[f"{cid}__wann"]

        ax.axhline(0.0, color="#666666", ls=":", lw=0.75, zorder=1)
        for ib in range(e_froz.shape[1]):
            ax.plot(s, e_froz[:, ib], color=ORANGE, ls=":", lw=1.05, alpha=0.90, zorder=3,
                    label="PxD-SCF (0-iter) NSCF" if ib == 0 else None)
        for ib in range(e_dft.shape[1]):
            ax.plot(s, e_dft[:, ib], color="#111111", lw=1.15, zorder=4,
                    label="VASP SCF DFT" if ib == 0 else None)
        for ib in range(e_conv.shape[1]):
            ax.plot(s, e_conv[:, ib], color=TEAL, ls="--", lw=1.08, zorder=5,
                    label="PxD-SCF (conv.) NSCF" if ib == 0 else None)

        if f"{cid}__tick_idx" in npz and f"{cid}__tick_labels" in npz:
            t_idx = [int(i) for i in npz[f"{cid}__tick_idx"]]
            t_lbl = [r"$\Gamma$" if str(l) == "Gamma" else str(l) for l in npz[f"{cid}__tick_labels"]]
            t_pos = [float(s[i]) for i in t_idx if i < len(s)]
            t_lbl = t_lbl[: len(t_pos)]
            ax.set_xticks(t_pos)
            ax.set_xticklabels(t_lbl, fontsize=7.2)
            for tp in t_pos[1:-1]:
                ax.axvline(tp, color="#CBD5E1", lw=0.55, zorder=0)
        else:
            ax.set_xticks([s[0], s[-1]])
            ax.set_xticklabels([r"$\Gamma$", "End"], fontsize=7.2)

        ax.set_xlim(s[0], s[-1])
        ax.set_ylim(-4.0, 2.25)
        if idx in (0, 3):
            ax.set_ylabel(r"$E - E_F^{\mathrm{DFT}}$ (eV)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        mae_c = c["nscf_pxd_scf_converged"]["near_EF"]["mae_meV"]
        mae_f = c["nscf_pxd_scf_frozen"]["near_EF"]["mae_meV"]
        ax.text(
            0.03, 0.96,
            f"SCF: {mae_c:.1f} meV\n0-iter: {mae_f:.1f} meV",
            transform=ax.transAxes, va="top", ha="left", fontsize=6.2, fontweight="bold", color=NAVY,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#CBD5E1", lw=0.6, alpha=0.92),
        )
        ax.set_title(f"$\\mathbf{{{letters[idx]}}}$  {title}", loc="left", fontsize=7.6, fontweight="bold", pad=4)

    # Panel f: Summary bar chart of near-EF band MAE (conv. vs 0-iter frozen trial)
    ax_f = axes_flat[5]
    short_names = [r"$\mathrm{H_3S}$" + "\nmode", r"$\mathrm{H_3S}$" + "\nrattle",
                   r"$\mathrm{CaH_6}$" + "\nmode", r"$\mathrm{CaH_6}$" + "\nrattle",
                   r"$\mathrm{LaH_{10}}$" + "\nmode"]
    x = np.arange(5)
    w = 0.34
    v_conv = [res["cases"][cid]["nscf_pxd_scf_converged"]["near_EF"]["mae_meV"] for cid, _ in order]
    v_froz = [res["cases"][cid]["nscf_pxd_scf_frozen"]["near_EF"]["mae_meV"] for cid, _ in order]

    ax_f.bar(x - w / 2, v_conv, w, color=TEAL, label="PxD-SCF (conv.) NSCF")
    ax_f.bar(x + w / 2, v_froz, w, color=ORANGE, label="PxD-SCF (0-iter) NSCF")
    for xi, vc in zip(x, v_conv):
        ax_f.text(xi - w / 2, vc + 1.5, f"{vc:.1f}", ha="center", va="bottom",
                  fontsize=5.9, fontweight="bold", color=TEAL)
    ax_f.set_ylim(0, 84)
    ax_f.set_xticks(x)
    ax_f.set_xticklabels(short_names, fontsize=6.6)
    ax_f.set_ylabel(r"Near-$E_F$ band MAE (meV)")
    ax_f.grid(True, axis="y", alpha=0.22, lw=0.55)
    ax_f.spines["top"].set_visible(False)
    ax_f.spines["right"].set_visible(False)
    ax_f.legend(frameon=False, loc="upper right", fontsize=6.2)
    ax_f.set_title(r"$\mathbf{f}$  Near-$E_F$ band MAE summary", loc="left", fontsize=7.6, fontweight="bold", pad=4)

    # Shared legend at top of figure
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=3, frameon=False, fontsize=7.6)

    fig.tight_layout(rect=[0, 0, 1, 0.96], w_pad=1.0, h_pad=1.2)
    fig.savefig(DIR / "nscf_band_bench5_comparison.pdf", bbox_inches="tight")
    fig.savefig(DIR / "nscf_band_bench5_comparison.png", bbox_inches="tight", dpi=240)
    paper_fig = DIR.parents[1] / "paper_v1" / "figures" / "fig5_nscf_bands.pdf"
    if paper_fig.parent.is_dir():
        fig.savefig(paper_fig, bbox_inches="tight")
        fig.savefig(paper_fig.with_suffix(".png"), bbox_inches="tight", dpi=240)
    plt.close(fig)
    print("OK: nscf_band_bench5_comparison.pdf/.png rendered.")


if __name__ == "__main__":
    main()
