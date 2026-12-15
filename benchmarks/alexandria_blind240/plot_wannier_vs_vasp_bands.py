#!/usr/bin/env python3
"""Render publication-quality 2x2 band-structure & phonon band-shift comparison
between self-consistent VASP 6.6.0 DFT, VASP zero-iter Wannier90, and Stage 2 Beta
predicted Wannier Hamiltonians within the predicted energy window (<= E_F + 2.25 eV)
for H3S (175 GPa) and MgB2.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def reciprocal_basis(cell: np.ndarray) -> np.ndarray:
    return 2.0 * np.pi * np.linalg.inv(cell).T


def build_kdist(k_frac: np.ndarray, cell: np.ndarray, tick_idx: list[int], raw_labels: list[str]):
    b = reciprocal_basis(cell)
    k_cart = k_frac @ b
    dk = np.linalg.norm(np.diff(k_cart, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(dk)])
    labels = [r"$\Gamma$" if lbl == "Gamma" else lbl for lbl in raw_labels]
    return s, [float(s[i]) for i in tick_idx], labels


def main():
    bench_dir = Path(r"G:\antigravity\PxD Bridge\hpc-cluster_bench_20261214")
    art_dir = Path(r"C:\Users\DELL\.gemini\antigravity\brain\cd2f89af-5b6e-40c4-b812-47eb8391f1af")

    data = np.load(bench_dir / "wannier_vs_vasp_bands_data.npz")
    rep = json.loads((bench_dir / "wannier_vs_vasp_bands_report.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 10.5,
        "axes.labelsize": 11.5,
        "axes.titlesize": 11.8,
        "legend.fontsize": 8.9,
        "figure.dpi": 220,
    })
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.8), gridspec_kw={"height_ratios": [1.18, 1.0]})

    # -------------------------------------------------------------------------
    # Panel (a): H3S (175 GPa) High-Symmetry Band Structure
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    s_h3s, ts_h3s, tl_h3s = build_kdist(
        data["k_h3s"], data["h3s_cell"],
        [0, 30, 60, 90, 120, 150],
        ["Gamma", "H", "N", "Gamma", "P", "H"],
    )
    e_dft = data["e_h3s_dft"]
    e_w90 = data["e_h3s_w90"]
    e_beta = data["e_h3s_beta_auto"]
    e_hyd = data["e_h3s_hyd81_auto"]

    ax.axhspan(-4.0, 2.25, color="#e8f4f8", alpha=0.68, zorder=0, label="EPC window [-4.0, +2.25] eV")
    ax.axhspan(2.25, 3.5, color="#f2f2f2", alpha=0.88, hatch="//", edgecolor="#cccccc", zorder=0)
    ax.axhline(0.0, color="#222222", lw=1.0, ls=":", zorder=2)
    ax.axhline(2.25, color="#aa3333", lw=1.0, ls="--", alpha=0.8, zorder=2)
    for tx in ts_h3s[1:-1]:
        ax.axvline(tx, color="#cccccc", lw=0.8, zorder=1)

    first = True
    for ib in range(e_dft.shape[1]):
        if np.any((e_dft[:, ib] >= -9.5) & (e_dft[:, ib] <= 3.1)):
            ax.plot(s_h3s, e_dft[:, ib], color="#1f2937", lw=1.8, alpha=0.92,
                    label="VASP 6.6.0 DFT" if first else None, zorder=3)
            first = False
    first = True
    for ib in range(e_w90.shape[1]):
        if np.any((e_w90[:, ib] >= -9.5) & (e_w90[:, ib] <= 2.35)):
            ax.plot(s_h3s, np.where(e_w90[:, ib] <= 2.30, e_w90[:, ib], np.nan),
                    color="#10b981", lw=1.25, ls=":", alpha=0.95,
                    label="VASP W90 (iter=0)" if first else None, zorder=4)
            first = False
    first = True
    for ib in range(e_hyd.shape[1]):
        if np.any((e_hyd[:, ib] >= -9.5) & (e_hyd[:, ib] <= 2.30)):
            ax.plot(s_h3s, np.where(e_hyd[:, ib] <= 2.28, e_hyd[:, ib], np.nan),
                    color="#d97706", lw=1.15, ls="-.", alpha=0.78,
                    label="Legacy Hyd81" if first else None, zorder=4)
            first = False
    first = True
    for ib in range(e_beta.shape[1]):
        if np.any((e_beta[:, ib] >= -9.5) & (e_beta[:, ib] <= 2.30)):
            ax.plot(s_h3s, np.where(e_beta[:, ib] <= 2.28, e_beta[:, ib], np.nan),
                    color="#dc2626", lw=1.55, ls="--", alpha=0.95,
                    label="Stage 2 Beta" if first else None, zorder=5)
            first = False

    m_h3s_b = rep["H3S_175GPa_path151"]["stage2_beta_auto_ef_vs_dft"]["near_EF_dp"]
    m_h3s_h = rep["H3S_175GPa_path151"]["hyd81_v020_auto_ef_vs_dft"]["near_EF_dp"]
    ax.set_title(
        f"(a) $Im\\bar{{3}}m$-H$_3$S (175 GPa) Band Structure\n"
        f"Near-$E_F$ MedAE: Beta {m_h3s_b['medae_meV']:.0f} meV (MAE {m_h3s_b['mae_meV']:.0f}) | "
        f"Hyd81 {m_h3s_h['medae_meV']:.0f} meV"
    )
    ax.set_xlim(s_h3s[0], s_h3s[-1])
    ax.set_ylim(-9.0, 2.75)
    ax.set_xticks(ts_h3s)
    ax.set_xticklabels(tl_h3s)
    ax.set_ylabel("$E - E_F$ (eV)")
    ax.legend(loc="lower left", framealpha=0.93, ncol=2)

    # -------------------------------------------------------------------------
    # Panel (b): MgB2 Self-Consistent VASP 6.6.0 High-Symmetry Band Structure
    # -------------------------------------------------------------------------
    ax = axes[0, 1]
    s_m, ts_m, tl_m = build_kdist(
        data["k_mgb2"], data["mgb2_cell"],
        [int(x) for x in data["mgb2_tick_idx"]],
        [str(x) for x in data["mgb2_tick_labels"]],
    )
    em_dft = data["e_mgb2_dft"]
    em_w90 = data["e_mgb2_w90"]
    em_beta = data["e_mgb2_beta_auto"]

    ax.axhspan(-4.0, 2.25, color="#e8f4f8", alpha=0.68, zorder=0, label="EPC window [-4.0, +2.25] eV")
    ax.axhspan(2.25, 3.5, color="#f2f2f2", alpha=0.88, hatch="//", edgecolor="#cccccc", zorder=0,
               label="Outside target (> +2.25 eV)")
    ax.axhline(0.0, color="#222222", lw=1.0, ls=":", zorder=2)
    ax.axhline(2.25, color="#aa3333", lw=1.0, ls="--", alpha=0.8, zorder=2)
    for tx in ts_m[1:-1]:
        ax.axvline(tx, color="#cccccc", lw=0.8, zorder=1)

    first = True
    for ib in range(em_dft.shape[1]):
        if np.any((em_dft[:, ib] >= -13.0) & (em_dft[:, ib] <= 3.1)):
            ax.plot(s_m, em_dft[:, ib], color="#1f2937", lw=1.8, alpha=0.92,
                    label="VASP 6.6.0 DFT" if first else None, zorder=3)
            first = False
    first = True
    for ib in range(em_w90.shape[1]):
        if np.any((em_w90[:, ib] >= -13.0) & (em_w90[:, ib] <= 2.35)):
            ax.plot(s_m, np.where(em_w90[:, ib] <= 2.30, em_w90[:, ib], np.nan),
                    color="#10b981", lw=1.25, ls=":", alpha=0.95,
                    label="VASP W90 (iter=0)" if first else None, zorder=4)
            first = False
    first = True
    for ib in range(em_beta.shape[1]):
        if np.any((em_beta[:, ib] >= -13.0) & (em_beta[:, ib] <= 2.30)):
            ax.plot(s_m, np.where(em_beta[:, ib] <= 2.28, em_beta[:, ib], np.nan),
                    color="#dc2626", lw=1.55, ls="--", alpha=0.95,
                    label="Stage 2 Beta" if first else None, zorder=5)
            first = False

    m_mgb2 = rep["MgB2_prim_path211_vasp660"]["stage2_beta_auto_ef_vs_dft"]["near_EF_direct"]
    m_mgb2_full = rep["MgB2_prim_path211_vasp660"]["stage2_beta_auto_ef_vs_dft"]["full_active_direct"]
    ax.set_title(
        f"(b) $P6/mmm$-MgB$_2$ Band Structure ($\\sigma$ + $\\pi$ Active Manifold)\n"
        f"Near-$E_F$ MAE = {m_mgb2['mae_meV']:.1f} meV (MedAE {m_mgb2['medae_meV']:.1f}) | "
        f"Full-Window MAE = {m_mgb2_full['mae_meV']:.1f} meV"
    )
    ax.set_xlim(s_m[0], s_m[-1])
    ax.set_ylim(-12.6, 2.75)
    ax.set_xticks(ts_m)
    ax.set_xticklabels(tl_m)
    ax.set_ylabel("$E - E_F$ (eV)")
    ax.legend(loc="lower left", framealpha=0.93, ncol=2)

    # -------------------------------------------------------------------------
    # Panel (c): H3S (175 GPa) Phonon-Displaced Band-Shift Parity
    # -------------------------------------------------------------------------
    ax = axes[1, 0]
    de_h_dft = data["de_h3s_sc_dft"]
    de_h_beta = data["de_h3s_sc_beta"]
    de_h_hyd = data["de_h3s_sc_hyd81"]
    sh_b = rep["H3S_175GPa_path151"]["displaced_band_shift_dE_disp_a02_x_p"]["stage2_beta"]
    sh_h = rep["H3S_175GPa_path151"]["displaced_band_shift_dE_disp_a02_x_p"]["hyd81_v020"]

    lim_h = max(float(np.max(np.abs(de_h_dft))), float(np.max(np.abs(de_h_beta))), float(np.max(np.abs(de_h_hyd)))) * 1.08
    ax.plot([-lim_h, lim_h], [-lim_h, lim_h], color="#111827", lw=1.2, ls="--", zorder=2, label="Ideal $y = x$")
    ax.scatter(de_h_dft, de_h_hyd, s=15, alpha=0.40, color="#d97706", edgecolors="none", zorder=3,
               label=f"Legacy Hyd81 (MAE {sh_h['dE_mae_meV']:.2f} meV, $R={sh_h['pearson_r_shift']:.3f}$)")
    ax.scatter(de_h_dft, de_h_beta, s=17, alpha=0.60, color="#dc2626", edgecolors="none", zorder=4,
               label=f"Stage 2 Beta (MAE {sh_b['dE_mae_meV']:.2f} meV, $R={sh_b['pearson_r_shift']:.3f}$)")
    ax.set_xlim(-lim_h, lim_h)
    ax.set_ylim(-lim_h, lim_h)
    ax.grid(True, alpha=0.25)
    ax.set_xlabel(r"VASP 6.6.0 $\Delta\varepsilon_{n\mathbf{k}}$ (meV)")
    ax.set_ylabel(r"Predicted Wannier $\Delta\varepsilon_{n\mathbf{k}}$ (meV)")
    ax.set_title(
        f"(c) H$_3$S (175 GPa) H-$x$ Phonon Band-Shift ($\\delta=0.015$ Å)\n"
        f"Near-$E_F$ states ($n={sh_b['n_states_near_EF']}$), DFT RMS shift = {sh_b['rms_dft_shift_meV']:.1f} meV"
    )
    ax.legend(loc="upper left", framealpha=0.93)

    # -------------------------------------------------------------------------
    # Panel (d): Unseen MgB2 2x2x1 Supercell Phonon-Displaced Band-Shift Parity
    # -------------------------------------------------------------------------
    ax = axes[1, 1]
    de_m_dft = data["de_mgb2_sc_dft"]
    de_m_ml = data["de_mgb2_sc_ml"]
    sc_rep = rep["MgB2_2x2x1_unseen_supercell_96k"]["displaced_band_shift_dE_disp_a00_x_p"]

    lim_m = max(float(np.max(np.abs(de_m_dft))), float(np.max(np.abs(de_m_ml)))) * 1.08
    ax.plot([-lim_m, lim_m], [-lim_m, lim_m], color="#111827", lw=1.2, ls="--", zorder=2, label="Ideal $y = x$")
    ax.scatter(de_m_dft, de_m_ml, s=17, alpha=0.58, color="#2563eb", edgecolors="none", zorder=3,
               label=f"Stage 2 Beta (MAE {sc_rep['dE_mae_meV']:.2f} meV, $R={sc_rep['pearson_r_shift']:.3f}$)")
    ax.set_xlim(-lim_m, lim_m)
    ax.set_ylim(-lim_m, lim_m)
    ax.grid(True, alpha=0.25)
    ax.set_xlabel(r"VASP 6.6.0 $\Delta\varepsilon_{n\mathbf{k}}$ (meV)")
    ax.set_ylabel(r"Predicted Wannier $\Delta\varepsilon_{n\mathbf{k}}$ (meV)")
    ax.set_title(
        f"(d) Unseen MgB$_2$ $2\\times2\\times1$ B-$x$ ($E_{{2g}}$) Band-Shift ($\\delta=0.015$ Å)\n"
        f"Near-$E_F$ states ($n={sc_rep['n_states_near_EF']}$), DFT RMS shift = {sc_rep['rms_dft_shift_meV']:.1f} meV"
    )
    ax.legend(loc="upper left", framealpha=0.93)

    fig.tight_layout()
    for out_p in [
        bench_dir / "wannier_vs_vasp_bands_H3S_MgB2.png",
        bench_dir / "wannier_vs_vasp_bands_H3S_MgB2.pdf",
        art_dir / "wannier_vs_vasp_bands_H3S_MgB2.png",
    ]:
        fig.savefig(out_p, bbox_inches="tight")
        print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
