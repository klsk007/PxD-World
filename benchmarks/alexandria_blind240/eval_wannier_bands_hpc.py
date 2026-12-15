#!/usr/bin/env python3
"""Evaluate Stage 2 Beta (and Legacy Hyd81 on H3S) predicted Wannier band structures
against self-consistent VASP 6.6.0 DFT and VASP zero-iteration Wannier90 along
high-symmetry k-paths and on phonon-displaced cells within the predicted Wannier
energy windows (full active [-14.0, +2.25] eV, EPC [-4.0, +2.25] eV, FS [-1.5, +1.5] eV).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import numpy as np
import torch
from ase import Atoms
from ase.io import read as ase_read

REPO = Path(os.environ.get("PXD_REPO", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO / "src"))

from pxd_epc import PxDEPCModel
from pxd_epc.graph import build_crystal_graph
from pxd_epc.wannier_epw import (
    WannierBasisSpec,
    bloch_eigvalsh_fast,
    canonicalize_vasp_hr_to_poscar,
    enumerate_lattice_r_vectors,
    read_wannier90_hr,
    solve_fermi_level,
)

EQV3_CKPT = os.environ.get("EQV3_CKPT", "omat24_gradient.pt")
EDEN_YAML = str(REPO / "eden-readout.yaml")
BETA_CKPT = os.environ.get("PXD_BETA_CKPT", str(REPO / "checkpoints" / "PxD-ERC-Wannier-MultiDomain-beta.pt"))
HYD81_CKPT = str(REPO / "checkpoints" / "PxD-ERC-Wannier-Hyd81.pt")


def injective_dp_window_metrics(dft_rel: np.ndarray, ml_rel: np.ndarray, emin: float, emax: float) -> dict:
    """Order-preserving injective DP band matching inside [emin, emax] eV relative to E_F."""
    errs = []
    for ik in range(len(dft_rel)):
        d_sub = dft_rel[ik][(dft_rel[ik] >= emin) & (dft_rel[ik] <= emax)]
        if len(d_sub) == 0:
            continue
        w_row = ml_rel[ik]
        m, n = len(d_sub), len(w_row)
        if n < m:
            continue
        dp = np.full((m + 1, n + 1), 1e18, dtype=np.float64)
        dp[0, :] = 0.0
        for i in range(1, m + 1):
            for j in range(i, n - (m - i) + 1):
                cost = abs(d_sub[i - 1] - w_row[j - 1])
                dp[i, j] = min(dp[i, j - 1], dp[i - 1, j - 1] + cost)
        i, j = m, m + int(np.argmin(dp[m, m:]))
        while i > 0:
            cost = abs(d_sub[i - 1] - w_row[j - 1])
            if j > i and abs(dp[i, j] - dp[i, j - 1]) < 1e-12:
                j -= 1
            else:
                errs.append(1000.0 * cost)
                i -= 1
                j -= 1
    arr = np.array(errs, dtype=np.float64)
    return {
        "n_states": int(len(arr)),
        "mae_meV": round(float(np.mean(arr)), 2),
        "medae_meV": round(float(np.median(arr)), 2),
        "rmse_meV": round(float(np.sqrt(np.mean(arr ** 2))), 2),
        "p95_meV": round(float(np.percentile(arr, 95)), 2),
    }


def direct_index_window_metrics(dft_rel: np.ndarray, ml_rel: np.ndarray, emin: float, emax: float) -> dict:
    """Direct 1-to-1 band-index comparison n=0..min(N_dft, N_ml)-1 where DFT band lies in [emin, emax]."""
    nb = min(dft_rel.shape[1], ml_rel.shape[1])
    d = dft_rel[:, :nb]
    m = ml_rel[:, :nb]
    mask = (d >= emin) & (d <= emax)
    arr = np.abs(m[mask] - d[mask]) * 1000.0
    return {
        "n_states": int(arr.size),
        "mae_meV": round(float(np.mean(arr)), 2),
        "medae_meV": round(float(np.median(arr)), 2),
        "rmse_meV": round(float(np.sqrt(np.mean(arr ** 2))), 2),
        "p95_meV": round(float(np.percentile(arr, 95)), 2),
    }


def predict_hr_and_auto_ef(model: PxDEPCModel, atoms: Atoms, kmesh_ef: tuple[int, int, int]):
    dev = next(model.bridge.parameters()).device
    dtype = next(model.bridge.parameters()).dtype
    head = model.wannier_head
    graph = build_crystal_graph(atoms, cutoff=model.config.cutoff, device=dev, dtype=dtype)
    res = model.forward_graph(graph, compute_forces=False, compute_stress=False)
    r_vec, deg = enumerate_lattice_r_vectors(atoms.cell.array, head.tb_cutoff, atoms.positions)
    with torch.no_grad():
        hr_t = head(
            res["h_1"].detach(), res["flow_info"]["s_1"].detach(),
            graph.z, graph.pos, graph.cell, r_vec
        )
    ne_w, _ = head.basis_spec.wannier_electrons_for_z(atoms.numbers)
    grid = torch.cartesian_prod(*(torch.arange(n, dtype=torch.float64, device=dev) / n for n in kmesh_ef))
    eigs_grid = bloch_eigvalsh_fast(hr_t, r_vec, deg, grid)
    ef_auto = float(solve_fermi_level(eigs_grid, ne_w, 0.20)["fermi_eV"])
    return hr_t, r_vec, deg, ef_auto


def parse_vasp_eigenval(eigenval_path: Path) -> tuple[np.ndarray, np.ndarray]:
    lines = eigenval_path.read_text().splitlines()
    parts5 = lines[5].split()
    nk, nb = int(parts5[1]), int(parts5[2])
    kpts = np.zeros((nk, 3), dtype=np.float64)
    eigs = np.zeros((nk, nb), dtype=np.float64)
    idx = 7
    for ik in range(nk):
        while idx < len(lines) and not lines[idx].strip():
            idx += 1
        kp = lines[idx].split()
        kpts[ik] = [float(kp[0]), float(kp[1]), float(kp[2])]
        idx += 1
        for ib in range(nb):
            ep = lines[idx].split()
            eigs[ik, ib] = float(ep[1])
            idx += 1
    return kpts, eigs


def parse_outcar_ef(outcar: Path) -> float:
    m = re.findall(r"E-fermi\s*:\s*(\S+)", outcar.read_text(errors="replace"))
    return float(m[-1].replace("D", "E"))


def eval_displaced_shift(
    model: PxDEPCModel,
    frames_dir: Path,
    disp_name: str,
    exclude_first_n: int,
    kmesh_ef: tuple[int, int, int],
    dev: str,
):
    atoms_ref = ase_read(frames_dir / "ref" / "POSCAR", format="vasp")
    k_sc, eig_ref = parse_vasp_eigenval(frames_dir / "ref" / "EIGENVAL")
    ef_ref = parse_outcar_ef(frames_dir / "ref" / "OUTCAR")
    e_dft_ref = eig_ref[:, exclude_first_n:] - ef_ref

    hr_ref, r_ref, d_ref, ef_ml_ref = predict_hr_and_auto_ef(model, atoms_ref, kmesh_ef)
    e_ml_ref = bloch_eigvalsh_fast(hr_ref, r_ref, d_ref, torch.tensor(k_sc, dtype=torch.float64, device=dev)).cpu().numpy() - ef_ml_ref

    atoms_disp = ase_read(frames_dir / disp_name / "POSCAR", format="vasp")
    _, eig_disp = parse_vasp_eigenval(frames_dir / disp_name / "EIGENVAL")
    ef_disp = parse_outcar_ef(frames_dir / disp_name / "OUTCAR")
    e_dft_disp = eig_disp[:, exclude_first_n:] - ef_disp

    hr_disp, r_disp, d_disp, ef_ml_disp = predict_hr_and_auto_ef(model, atoms_disp, kmesh_ef)
    e_ml_disp = bloch_eigvalsh_fast(hr_disp, r_disp, d_disp, torch.tensor(k_sc, dtype=torch.float64, device=dev)).cpu().numpy() - ef_ml_disp

    nb_common = min(e_dft_ref.shape[1], e_ml_ref.shape[1])
    de_dft = (e_dft_disp[:, :nb_common] - e_dft_ref[:, :nb_common]) * 1000.0
    de_ml = (e_ml_disp[:, :nb_common] - e_ml_ref[:, :nb_common]) * 1000.0
    mask_epc = (e_dft_ref[:, :nb_common] >= -4.0) & (e_dft_ref[:, :nb_common] <= 2.25)

    arr_dft = de_dft[mask_epc]
    arr_ml = de_ml[mask_epc]
    metrics = {
        "n_states_near_EF": int(mask_epc.sum()),
        "dE_mae_meV": round(float(np.mean(np.abs(arr_ml - arr_dft))), 3),
        "dE_medae_meV": round(float(np.median(np.abs(arr_ml - arr_dft))), 3),
        "rms_dft_shift_meV": round(float(np.sqrt(np.mean(arr_dft ** 2))), 3),
        "pearson_r_shift": round(float(np.corrcoef(arr_dft.ravel(), arr_ml.ravel())[0, 1]), 4),
    }
    return e_dft_ref, e_ml_ref, arr_dft, arr_ml, metrics


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(os.environ.get("PXD_BAND_OUT_DIR", "bench_routeB/band_comparison"))
    out_dir.mkdir(parents=True, exist_ok=True)

    beta = PxDEPCModel.from_checkpoint(BETA_CKPT, eqv3_checkpoint=EQV3_CKPT, eden_yaml_path=EDEN_YAML, device=dev)
    hyd81 = PxDEPCModel.from_checkpoint(HYD81_CKPT, eqv3_checkpoint=EQV3_CKPT, eden_yaml_path=EDEN_YAML, device=dev)

    report = {"windows_eV": {"full_active": [-14.0, 2.25], "near_EF_epc": [-4.0, 2.25], "tight_FS": [-1.5, 1.5]}}

    # =========================================================================
    # 1. H3S (175 GPa, 8-atom cell): 151-point VASP 6.6.0 high-symmetry path
    # =========================================================================
    h3s_frames = Path(os.environ.get("PXD_H3S_FRAMES", "bench_routeB/H3S_175GPa_conv8/frames"))
    h3s_ref_dir = h3s_frames / "ref"
    h3s_atoms = ase_read(h3s_ref_dir / "POSCAR", format="vasp")
    h3s_path_npz = np.load(os.environ.get("PXD_H3S_PATH_NPZ", "hydride_wannier_v1/groups/H3S_175GPa/ref_dft_path.npz"))
    k_h3s = h3s_path_npz["k_path"]  # (151, 3)
    e_h3s_dft_rel = h3s_path_npz["dft_path_eigs"] - float(h3s_path_npz["fermi_eV"])  # (151, 48)

    vasp_basis_h3s = WannierBasisSpec.from_projections(["S: s;p;d", "H: s"])
    rw, dw, hw = read_wannier90_hr(h3s_ref_dir / "fit_iter0" / "wannier90_hr.dat")
    rw, dw, hw = canonicalize_vasp_hr_to_poscar(h3s_atoms, vasp_basis_h3s, rw, dw, hw, projections=["S: s;p;d", "H: s"])
    ef_h3s_vasp = parse_outcar_ef(h3s_ref_dir / "OUTCAR")
    e_h3s_w90_rel = bloch_eigvalsh_fast(
        torch.tensor(hw, dtype=torch.complex128, device=dev), rw, dw,
        torch.tensor(k_h3s, dtype=torch.float64, device=dev)
    ).cpu().numpy() - ef_h3s_vasp

    hr_b_h3s, rb_h3s, db_h3s, ef_b_h3s = predict_hr_and_auto_ef(beta, h3s_atoms, (18, 18, 18))
    e_h3s_beta_auto = bloch_eigvalsh_fast(hr_b_h3s, rb_h3s, db_h3s, torch.tensor(k_h3s, dtype=torch.float64, device=dev)).cpu().numpy() - ef_b_h3s
    e_h3s_beta_native = e_h3s_beta_auto + ef_b_h3s

    hr_h_h3s, rh_h3s, dh_h3s, ef_h_h3s = predict_hr_and_auto_ef(hyd81, h3s_atoms, (18, 18, 18))
    e_h3s_hyd81_auto = bloch_eigvalsh_fast(hr_h_h3s, rh_h3s, dh_h3s, torch.tensor(k_h3s, dtype=torch.float64, device=dev)).cpu().numpy() - ef_h_h3s

    _, _, de_h3s_dft, de_h3s_beta, h3s_shift_beta = eval_displaced_shift(
        beta, h3s_frames, "disp_a02_x_p", exclude_first_n=0, kmesh_ef=(18, 18, 18), dev=dev
    )
    _, _, _, de_h3s_hyd81, h3s_shift_hyd81 = eval_displaced_shift(
        hyd81, h3s_frames, "disp_a02_x_p", exclude_first_n=0, kmesh_ef=(18, 18, 18), dev=dev
    )

    report["H3S_175GPa_path151"] = {
        "ef_auto_beta_eV": round(ef_b_h3s, 4),
        "ef_auto_hyd81_eV": round(ef_h_h3s, 4),
        "gamma_near_EF_eV": {
            "vasp_dft": [round(float(x), 4) for x in e_h3s_dft_rel[0] if -4.0 <= x <= 2.25],
            "vasp_w90_iter0": [round(float(x), 4) for x in e_h3s_w90_rel[0] if -4.0 <= x <= 2.25],
            "stage2_beta": [round(float(x), 4) for x in e_h3s_beta_auto[0] if -4.0 <= x <= 2.25],
            "hyd81_v020": [round(float(x), 4) for x in e_h3s_hyd81_auto[0] if -4.0 <= x <= 2.25],
        },
        "vasp_w90_iter0_vs_dft": {
            "full_active_direct": direct_index_window_metrics(e_h3s_dft_rel, e_h3s_w90_rel, -14.0, 2.25),
            "near_EF_direct": direct_index_window_metrics(e_h3s_dft_rel, e_h3s_w90_rel, -4.0, 2.25),
            "near_EF_dp": injective_dp_window_metrics(e_h3s_dft_rel, e_h3s_w90_rel, -4.0, 2.25),
            "tight_FS_direct": direct_index_window_metrics(e_h3s_dft_rel, e_h3s_w90_rel, -1.5, 1.5),
        },
        "stage2_beta_auto_ef_vs_dft": {
            "full_active_direct": direct_index_window_metrics(e_h3s_dft_rel, e_h3s_beta_auto, -14.0, 2.25),
            "near_EF_direct": direct_index_window_metrics(e_h3s_dft_rel, e_h3s_beta_auto, -4.0, 2.25),
            "near_EF_dp": injective_dp_window_metrics(e_h3s_dft_rel, e_h3s_beta_auto, -4.0, 2.25),
            "tight_FS_direct": direct_index_window_metrics(e_h3s_dft_rel, e_h3s_beta_auto, -1.5, 1.5),
            "tight_FS_dp": injective_dp_window_metrics(e_h3s_dft_rel, e_h3s_beta_auto, -1.5, 1.5),
        },
        "stage2_beta_native_ef_vs_dft": {
            "full_active_direct": direct_index_window_metrics(e_h3s_dft_rel, e_h3s_beta_native, -14.0, 2.25),
            "near_EF_direct": direct_index_window_metrics(e_h3s_dft_rel, e_h3s_beta_native, -4.0, 2.25),
            "near_EF_dp": injective_dp_window_metrics(e_h3s_dft_rel, e_h3s_beta_native, -4.0, 2.25),
            "tight_FS_direct": direct_index_window_metrics(e_h3s_dft_rel, e_h3s_beta_native, -1.5, 1.5),
        },
        "hyd81_v020_auto_ef_vs_dft": {
            "full_active_direct": direct_index_window_metrics(e_h3s_dft_rel, e_h3s_hyd81_auto, -14.0, 2.25),
            "near_EF_direct": direct_index_window_metrics(e_h3s_dft_rel, e_h3s_hyd81_auto, -4.0, 2.25),
            "near_EF_dp": injective_dp_window_metrics(e_h3s_dft_rel, e_h3s_hyd81_auto, -4.0, 2.25),
            "tight_FS_direct": direct_index_window_metrics(e_h3s_dft_rel, e_h3s_hyd81_auto, -1.5, 1.5),
            "tight_FS_dp": injective_dp_window_metrics(e_h3s_dft_rel, e_h3s_hyd81_auto, -1.5, 1.5),
        },
        "displaced_band_shift_dE_disp_a02_x_p": {
            "stage2_beta": h3s_shift_beta,
            "hyd81_v020": h3s_shift_hyd81,
        },
    }

    # =========================================================================
    # 2. MgB2 (3-atom P6/mmm primitive cell): 211-point self-consistent VASP 6.6.0 path
    # =========================================================================
    mgb2_vasp_dir = out_dir / "mgb2_prim_vasp"
    mgb2_meta = json.loads((mgb2_vasp_dir / "mgb2_prim_meta.json").read_text())
    mgb2_prim = ase_read(mgb2_vasp_dir / "scf" / "POSCAR", format="vasp")
    ef_mgb2_scf = float(mgb2_meta["ef_scf_eV"])

    k_mgb2, eig_mgb2_nscf = parse_vasp_eigenval(mgb2_vasp_dir / "nscf_path" / "EIGENVAL")
    # Exclude 3 deep Mg 2p semicore bands (indices 0..2) -> active valence + conduction bands
    e_mgb2_dft_rel = eig_mgb2_nscf[:, 3:] - ef_mgb2_scf

    vasp_basis_mgb2 = WannierBasisSpec.from_projections(["B: s;p", "Mg: s;p;d"])
    rw_m, dw_m, hw_m = read_wannier90_hr(mgb2_vasp_dir / "scf" / "fit_iter0" / "wannier90_hr.dat")
    rw_m, dw_m, hw_m = canonicalize_vasp_hr_to_poscar(
        mgb2_prim, vasp_basis_mgb2, rw_m, dw_m, hw_m, projections=["B: s;p", "Mg: s;p;d"]
    )
    e_mgb2_w90_rel = bloch_eigvalsh_fast(
        torch.tensor(hw_m, dtype=torch.complex128, device=dev), rw_m, dw_m,
        torch.tensor(k_mgb2, dtype=torch.float64, device=dev)
    ).cpu().numpy() - ef_mgb2_scf

    hr_b_mgb2, rb_mgb2, db_mgb2, ef_b_mgb2 = predict_hr_and_auto_ef(beta, mgb2_prim, (24, 24, 18))
    e_mgb2_beta_auto = bloch_eigvalsh_fast(hr_b_mgb2, rb_mgb2, db_mgb2, torch.tensor(k_mgb2, dtype=torch.float64, device=dev)).cpu().numpy() - ef_b_mgb2
    e_mgb2_beta_native = e_mgb2_beta_auto + ef_b_mgb2

    report["MgB2_prim_path211_vasp660"] = {
        "ef_vasp_scf_eV": round(ef_mgb2_scf, 4),
        "ef_auto_beta_eV": round(ef_b_mgb2, 4),
        "gamma_near_EF_eV": {
            "vasp_dft": [round(float(x), 4) for x in e_mgb2_dft_rel[0] if -4.0 <= x <= 2.25],
            "vasp_w90_iter0": [round(float(x), 4) for x in e_mgb2_w90_rel[0] if -4.0 <= x <= 2.25],
            "stage2_beta_auto_ef": [round(float(x), 4) for x in e_mgb2_beta_auto[0] if -4.0 <= x <= 2.25],
            "stage2_beta_native_ef": [round(float(x), 4) for x in e_mgb2_beta_native[0] if -4.0 <= x <= 2.25],
        },
        "vasp_w90_iter0_vs_dft": {
            "full_active_direct": direct_index_window_metrics(e_mgb2_dft_rel, e_mgb2_w90_rel, -14.0, 2.25),
            "near_EF_direct": direct_index_window_metrics(e_mgb2_dft_rel, e_mgb2_w90_rel, -4.0, 2.25),
            "near_EF_dp": injective_dp_window_metrics(e_mgb2_dft_rel, e_mgb2_w90_rel, -4.0, 2.25),
            "tight_FS_direct": direct_index_window_metrics(e_mgb2_dft_rel, e_mgb2_w90_rel, -1.5, 1.5),
        },
        "stage2_beta_auto_ef_vs_dft": {
            "full_active_direct": direct_index_window_metrics(e_mgb2_dft_rel, e_mgb2_beta_auto, -14.0, 2.25),
            "near_EF_direct": direct_index_window_metrics(e_mgb2_dft_rel, e_mgb2_beta_auto, -4.0, 2.25),
            "near_EF_dp": injective_dp_window_metrics(e_mgb2_dft_rel, e_mgb2_beta_auto, -4.0, 2.25),
            "tight_FS_direct": direct_index_window_metrics(e_mgb2_dft_rel, e_mgb2_beta_auto, -1.5, 1.5),
            "tight_FS_dp": injective_dp_window_metrics(e_mgb2_dft_rel, e_mgb2_beta_auto, -1.5, 1.5),
        },
        "stage2_beta_native_ef_vs_dft": {
            "full_active_direct": direct_index_window_metrics(e_mgb2_dft_rel, e_mgb2_beta_native, -14.0, 2.25),
            "near_EF_direct": direct_index_window_metrics(e_mgb2_dft_rel, e_mgb2_beta_native, -4.0, 2.25),
            "near_EF_dp": injective_dp_window_metrics(e_mgb2_dft_rel, e_mgb2_beta_native, -4.0, 2.25),
            "tight_FS_direct": direct_index_window_metrics(e_mgb2_dft_rel, e_mgb2_beta_native, -1.5, 1.5),
        },
    }

    # =========================================================================
    # 3. Unseen 12-atom MgB2 2x2x1 Supercell (ref + displaced EIGENVAL vs Stage 2 Beta)
    # =========================================================================
    sc_frames = Path(os.environ.get("PXD_MGB2_FRAMES", "bench_routeB/MgB2_2x2x1_sc12/frames"))
    e_sc_dft_ref, e_sc_ml_ref, de_mgb2_dft, de_mgb2_ml, mgb2_shift_metrics = eval_displaced_shift(
        beta, sc_frames, "disp_a00_x_p", exclude_first_n=12, kmesh_ef=(12, 12, 18), dev=dev
    )

    report["MgB2_2x2x1_unseen_supercell_96k"] = {
        "ref_vs_vasp_eigenval": {
            "full_active_direct": direct_index_window_metrics(e_sc_dft_ref, e_sc_ml_ref, -14.0, 2.25),
            "near_EF_direct": direct_index_window_metrics(e_sc_dft_ref, e_sc_ml_ref, -4.0, 2.25),
            "tight_FS_direct": direct_index_window_metrics(e_sc_dft_ref, e_sc_ml_ref, -1.5, 1.5),
        },
        "displaced_band_shift_dE_disp_a00_x_p": mgb2_shift_metrics,
    }

    np.savez_compressed(
        out_dir / "wannier_vs_vasp_bands_data.npz",
        k_h3s=k_h3s,
        h3s_cell=h3s_atoms.cell.array,
        e_h3s_dft=e_h3s_dft_rel,
        e_h3s_w90=e_h3s_w90_rel,
        e_h3s_beta_auto=e_h3s_beta_auto,
        e_h3s_beta_native=e_h3s_beta_native,
        e_h3s_hyd81_auto=e_h3s_hyd81_auto,
        de_h3s_sc_dft=de_h3s_dft,
        de_h3s_sc_beta=de_h3s_beta,
        de_h3s_sc_hyd81=de_h3s_hyd81,
        k_mgb2=k_mgb2,
        mgb2_cell=mgb2_prim.cell.array,
        mgb2_tick_idx=np.array(mgb2_meta["tick_idx"], dtype=np.int64),
        mgb2_tick_labels=np.array(mgb2_meta["tick_labels"]),
        e_mgb2_dft=e_mgb2_dft_rel,
        e_mgb2_w90=e_mgb2_w90_rel,
        e_mgb2_beta_auto=e_mgb2_beta_auto,
        e_mgb2_beta_native=e_mgb2_beta_native,
        de_mgb2_sc_dft=de_mgb2_dft,
        de_mgb2_sc_ml=de_mgb2_ml,
    )
    (out_dir / "wannier_vs_vasp_bands_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
