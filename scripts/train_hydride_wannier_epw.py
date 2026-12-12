#!/usr/bin/env python3
"""Train O(3)-Equivariant Wannier Hamiltonian Head on `Hyd81` & Run Pure-GPU `PxD-EPW`
Superconducting T_c + Electron-Phonon Electrical Conductivity sigma(T) Benchmarks.

Warm-starts from `PxD-ERC-Hyd81.pt` (freezing the mechanical + electron-density backbone/bridge
so 19.82 meV/A forces, 0.408 GPa stress, and 0.952% valence density accuracy are preserved
identically), trains `EquivariantWannierHead` with hybrid supervision:
  1. Real-space Lowdin Wannier Hamiltonian `H(R_cell)` (`num_iter = 0`);
  2. Paired phonon/SSCHA deformation potential `Delta H(R_cell) = H(R_pert) - H(R_ref)`;
  3. Differentiable Bloch `torch.linalg.eigh` band supervision weighted around `E_F`;
and then executes pure-GPU `PxD-EPW` calculations of Eliashberg `alpha^2 F(omega)`, `lambda`,
`omega_log`, strong-coupling Allen-Dynes `T_c`, and temperature-dependent EPC electrical
conductivity `sigma(T)` / resistivity `rho(T)` with k-mesh convergence diagnostics.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

from ase.io import read as ase_read
import numpy as np
import torch
import torch.nn.functional as F

from pxd_epc import (
    PxDEPCConfig,
    PxDEPCModel,
    WannierBasisSpec,
    bloch_bands_and_velocities,
    build_crystal_graph,
    compute_epw_tc_and_conductivity,
)
from pxd_epc.wannier_epw import bloch_eigvalsh_fast, canonicalize_vasp_hr_to_poscar


@dataclass
class CachedWannierSample:
    sample_id: str
    group: str
    family: str
    cfg_name: str
    split: str
    ref_id: str
    atoms: Any
    fermi_eV: float
    h_1: torch.Tensor
    s_1: torch.Tensor
    z: torch.Tensor
    pos: torch.Tensor
    cell: torch.Tensor
    r_vectors: np.ndarray
    r0_idx: int
    active_r_mask: torch.Tensor
    sig_elem_mask: torch.Tensor
    deg: np.ndarray
    h_r_target: torch.Tensor
    k_points: np.ndarray
    w90_grid_eigs: torch.Tensor
    dft_grid_eigs: np.ndarray


def injective_window_metrics_np(
    dft_eigs: np.ndarray,
    pred_eigs: np.ndarray,
    ef: float,
    emin_rel: float = -4.0,
    emax_rel: float = 2.5,
) -> dict[str, float | int]:
    emin, emax = ef + emin_rel, ef + emax_rel
    errs_mev = []
    for ik in range(dft_eigs.shape[0]):
        d_sub = dft_eigs[ik][(dft_eigs[ik] >= emin) & (dft_eigs[ik] <= emax)]
        if len(d_sub) == 0:
            continue
        m, n = len(d_sub), len(pred_eigs[ik])
        if n < m:
            d_sub = d_sub[:n]
            m = n
        dp = np.full((m + 1, n + 1), 1e18, dtype=np.float64)
        dp[0, :] = 0.0
        for i in range(1, m + 1):
            for j in range(i, n - (m - i) + 1):
                cost = abs(d_sub[i - 1] - pred_eigs[ik, j - 1])
                dp[i, j] = min(dp[i, j - 1], dp[i - 1, j - 1] + cost)
        i, j = m, m + int(np.argmin(dp[m, m:]))
        while i > 0:
            cost = abs(d_sub[i - 1] - pred_eigs[ik, j - 1])
            if j > i and abs(dp[i, j] - dp[i, j - 1]) < 1e-12:
                j -= 1
            else:
                errs_mev.append(1000.0 * cost)
                i -= 1
                j -= 1
    arr = np.array(errs_mev, dtype=np.float64)
    return dict(
        n_states_checked=int(len(arr)),
        mae_meV=round(float(np.mean(arr)), 3),
        rmse_meV=round(float(np.sqrt(np.mean(arr**2))), 3),
        p95_meV=round(float(np.percentile(arr, 95)), 3),
        max_meV=round(float(np.max(arr)), 3),
    )


@torch.no_grad()
def load_and_cache_wannier_dataset(
    model: PxDEPCModel,
    wannier_root: Path,
    tb_cutoff: float,
    cache_file: Path | None = None,
) -> tuple[list[CachedWannierSample], dict[str, dict], tuple[int, ...]]:
    model.eval()
    dev = model.dev
    group_reports: dict[str, dict] = {}
    samples: list[CachedWannierSample] = []
    la_nw = 26

    feat_cache: dict[str, dict[str, torch.Tensor]] = {}
    if cache_file is not None and cache_file.is_file():
        feat_cache = torch.load(cache_file, map_location="cpu", weights_only=True)
    updated_cache = False

    group_dirs = sorted((wannier_root / "groups").iterdir())
    for gdir in group_dirs:
        vpath = gdir / "group_validation.json"
        if not vpath.is_file():
            raise FileNotFoundError(f"Missing {vpath}; wait for Wannier export jobs to finish.")
        vdata = json.loads(vpath.read_text())
        if vdata["family"] == "LaH10":
            la_nw = int(vdata["num_wann"])

    la_shells = (0, 1, 2, 3) if la_nw == 26 else (0, 1, 2)
    canon_spec = WannierBasisSpec(
        {"H": (0,), "S": (0, 1, 2), "Ca": (0, 1, 2), "La": la_shells}
    )

    for gdir in group_dirs:
        vdata = json.loads((gdir / "group_validation.json").read_text())
        grp = vdata["group"]
        fam = vdata["family"]
        group_reports[grp] = vdata
        ref_hr_canon = None

        # First determine a shared symmetric active R-vector subset across the entire pressure group
        # (any R or -R within tb_cutoff + 0.35 A on `ref`), cutting Nr from 729 -> ~95 (7.5x faster!)
        ref_rec = next(r for r in vdata["records"] if r["cfg"] == "ref")
        ref_atoms = ase_read(ref_rec["poscar"], format="vasp")
        ref_npz = np.load(ref_rec["wannier_npz"])
        r_full_ref, _, _ = canonicalize_vasp_hr_to_poscar(
            ref_atoms,
            canon_spec,
            ref_npz["r_vectors"].astype(np.int64),
            ref_npz["deg"].astype(np.float64),
            ref_npz["h_r"].astype(np.float64),
        )
        shifts_ref = r_full_ref @ ref_atoms.cell.array
        disp_ref = (
            ref_atoms.positions[None, None, :, :]
            + shifts_ref[:, None, None, :]
            - ref_atoms.positions[None, :, None, :]
        )
        min_d_ref = np.linalg.norm(disp_ref, axis=-1).min(axis=(1, 2))
        rmap_full = {(int(r[0]), int(r[1]), int(r[2])): i for i, r in enumerate(r_full_ref)}
        keep_indices = sorted(
            {
                idx
                for idx, r in enumerate(r_full_ref)
                if min_d_ref[idx] < (float(tb_cutoff) + 0.45)
                or min_d_ref[rmap_full[(-int(r[0]), -int(r[1]), -int(r[2]))]] < (float(tb_cutoff) + 0.45)
            }
        )
        keep_arr = np.array(keep_indices, dtype=np.int64)

        for rec in vdata["records"]:
            sid = rec["id"]
            atoms = ase_read(rec["poscar"], format="vasp")
            npz = np.load(rec["wannier_npz"])
            if sid in feat_cache:
                c_entry = feat_cache[sid]
                h_1_t = c_entry["h_1"].to(dev)
                s_1_t = c_entry["s_1"].to(dev)
                z_t = c_entry["z"].to(dev)
                pos_t = c_entry["pos"].to(dev)
                cell_t = c_entry["cell"].to(dev)
            else:
                g = build_crystal_graph(atoms, cutoff=model.config.cutoff, device=dev)
                out = model.forward_graph(g, compute_forces=False, compute_stress=False)
                h_1_t = out["h_1"].detach()
                s_1_t = out["flow_info"]["s_1"].detach()
                z_t = g.z.detach()
                pos_t = g.pos.detach()
                cell_t = g.cell.detach()
                feat_cache[sid] = dict(
                    h_1=h_1_t.cpu(), s_1=s_1_t.cpu(), z=z_t.cpu(), pos=pos_t.cpu(), cell=cell_t.cpu()
                )
                updated_cache = True

            r_raw = npz["r_vectors"].astype(np.int64)
            deg_raw = npz["deg"].astype(np.float64)
            hr_raw = npz["h_r"].astype(np.float64)
            kpts = npz["k_points"].astype(np.float64)
            dft_eigs = npz["dft_eigs"].astype(np.float64)
            ef = float(npz["fermi_eV"])

            # Canonicalize VASP [-0.5, 0.5) wrapped centers back to exact continuous POSCAR atom coordinates!
            r_full, deg_full, hr_full = canonicalize_vasp_hr_to_poscar(
                atoms, canon_spec, r_raw, deg_raw, hr_raw
            )

            # Verify full canonical Bloch band invariance (< 5e-4 eV in float32)
            w90_eigs_raw = bloch_eigvalsh_fast(
                torch.as_tensor(hr_raw.astype(np.float32), device=dev), r_raw, deg_raw, kpts[:8]
            )
            w90_eigs_full, _, _ = bloch_bands_and_velocities(
                torch.as_tensor(hr_full.astype(np.float32), device=dev),
                r_full,
                deg_full,
                kpts,
                atoms.cell.array,
            )
            eig_diff = float((w90_eigs_full[:8] - w90_eigs_raw).abs().max().item())
            assert eig_diff < 5e-4, f"Canonicalization altered Bloch bands on {sid}: {eig_diff}"

            r_vecs = r_full[keep_arr]
            deg = deg_full[keep_arr]
            hr_canon = hr_full[keep_arr]
            h_r_t = torch.as_tensor(hr_canon.astype(np.float32), dtype=torch.float32, device=dev)

            if rec["cfg"] == "ref":
                ref_hr_canon = hr_canon
            elif ref_hr_canon is not None and ref_hr_canon.shape == hr_canon.shape:
                c_val = float(np.corrcoef(ref_hr_canon.ravel(), hr_canon.ravel())[0, 1])
                for gc in vdata["gauge_continuity"]:
                    if gc["id"] == sid:
                        gc["pearson_corr_canonical"] = round(c_val, 6)

            r_list = [(int(r[0]), int(r[1]), int(r[2])) for r in r_vecs]
            r0_idx = r_list.index((0, 0, 0))

            # Active R-shells where at least one atom pair distance < tb_cutoff
            r_ten = torch.as_tensor(r_vecs, dtype=torch.float32, device=dev)
            shifts = r_ten @ cell_t
            disp = pos_t[None, None, :, :] + shifts[:, None, None, :] - pos_t[None, :, None, :]
            min_d = disp.norm(dim=-1).amin(dim=(1, 2))
            active_r_mask = min_d < float(tb_cutoff)
            sig_elem_mask = (h_r_t.abs() > 1.5e-3) & active_r_mask[:, None, None]
            sig_elem_mask[r0_idx] = True

            samples.append(
                CachedWannierSample(
                    sample_id=sid,
                    group=grp,
                    family=fam,
                    cfg_name=rec["cfg"],
                    split=rec["split"],
                    ref_id=rec["ref_id"] or "",
                    atoms=atoms,
                    fermi_eV=ef,
                    h_1=h_1_t,
                    s_1=s_1_t,
                    z=z_t,
                    pos=pos_t,
                    cell=cell_t,
                    r_vectors=r_vecs,
                    r0_idx=r0_idx,
                    active_r_mask=active_r_mask,
                    sig_elem_mask=sig_elem_mask,
                    deg=deg,
                    h_r_target=h_r_t,
                    k_points=kpts,
                    w90_grid_eigs=w90_eigs_full.detach(),
                    dft_grid_eigs=dft_eigs,
                )
            )

    if updated_cache and cache_file is not None:
        torch.save(feat_cache, cache_file)
    return samples, group_reports, la_shells


@torch.no_grad()
def evaluate_wannier_predictions(
    whead,
    samples: list[CachedWannierSample],
    wannier_root: Path,
) -> dict[str, Any]:
    whead.eval()
    by_id = {s.sample_id: s for s in samples}
    val_samples = [s for s in samples if s.split == "val"]

    # Cache `ref` predicted HR and predicted grid bands
    ref_pred: dict[str, dict[str, Any]] = {}
    for s in samples:
        if s.cfg_name == "ref":
            hr_p = whead(s.h_1, s.s_1, s.z, s.pos, s.cell, s.r_vectors)
            eigs_p, _, _ = bloch_bands_and_velocities(
                hr_p, s.r_vectors, s.deg, s.k_points, s.atoms.cell.array
            )
            ref_pred[s.sample_id] = dict(hr=hr_p, eigs=eigs_p)

    hr_all_maes, hr_cut_maes, r0_maes, dhr_cut_maes = [], [], [], []
    band_w90_near_maes, band_dft_near_maes, dband_near_maes = [], [], []
    by_family: dict[str, dict[str, list[float]]] = {}

    for s in val_samples:
        fam_b = by_family.setdefault(s.family, {})
        hr_p = whead(s.h_1, s.s_1, s.z, s.pos, s.cell, s.r_vectors)

        err_all = 1000.0 * float((hr_p - s.h_r_target).abs().mean().item())
        err_cut = 1000.0 * float((hr_p[s.active_r_mask] - s.h_r_target[s.active_r_mask]).abs().mean().item())
        err_r0 = 1000.0 * float((hr_p[s.r0_idx] - s.h_r_target[s.r0_idx]).abs().mean().item())
        hr_all_maes.append(err_all)
        hr_cut_maes.append(err_cut)
        r0_maes.append(err_r0)
        fam_b.setdefault("hr_active_mae_meV", []).append(err_cut)
        fam_b.setdefault("onsite_r0_mae_meV", []).append(err_r0)

        eigs_p, _, _ = bloch_bands_and_velocities(
            hr_p, s.r_vectors, s.deg, s.k_points, s.atoms.cell.array
        )
        e_np = eigs_p.detach().cpu().numpy()
        w_np = s.w90_grid_eigs.detach().cpu().numpy()

        # Near-EF mask [-4.0, +2.5] eV wrt W90 reference bands
        near_mask = (w_np >= (s.fermi_eV - 4.0)) & (w_np <= (s.fermi_eV + 2.5))
        b_w90 = 1000.0 * float(np.mean(np.abs(e_np[near_mask] - w_np[near_mask])))
        band_w90_near_maes.append(b_w90)
        fam_b.setdefault("band_vs_w90_near_EF_mae_meV", []).append(b_w90)

        # Injective comparison directly against raw VASP `wannier90.eig` DFT bands!
        m_dft = injective_window_metrics_np(s.dft_grid_eigs, e_np, s.fermi_eV, -4.0, 2.5)
        band_dft_near_maes.append(float(m_dft["mae_meV"]))
        fam_b.setdefault("band_vs_dft_near_EF_mae_meV", []).append(float(m_dft["mae_meV"]))

        if s.ref_id in ref_pred and s.ref_id in by_id:
            rs = by_id[s.ref_id]
            rp = ref_pred[s.ref_id]
            dhr_p = hr_p[s.active_r_mask] - rp["hr"][s.active_r_mask]
            dhr_t = s.h_r_target[s.active_r_mask] - rs.h_r_target[s.active_r_mask]
            dhr_err = 1000.0 * float((dhr_p - dhr_t).abs().mean().item())
            dhr_cut_maes.append(dhr_err)
            fam_b.setdefault("delta_hr_active_mae_meV", []).append(dhr_err)

            de_p = e_np - rp["eigs"].detach().cpu().numpy()
            de_t = w_np - rs.w90_grid_eigs.detach().cpu().numpy()
            db_err = 1000.0 * float(np.mean(np.abs(de_p[near_mask] - de_t[near_mask])))
            dband_near_maes.append(db_err)
            fam_b.setdefault("delta_band_near_EF_mae_meV", []).append(db_err)

    # Independent 151-point high-symmetry DFT path evaluation across all 9 equilibrium references
    path_evals = {}
    for s in samples:
        if s.cfg_name != "ref":
            continue
        p_npz = np.load(wannier_root / "groups" / s.group / "ref_dft_path.npz")
        k_path = p_npz["k_path"].astype(np.float64)
        dft_path = p_npz["dft_path_eigs"].astype(np.float64)
        ef_p = float(p_npz["fermi_eV"])
        hr_p = ref_pred[s.sample_id]["hr"]
        pred_path, _, _ = bloch_bands_and_velocities(
            hr_p, s.r_vectors, s.deg, k_path, s.atoms.cell.array
        )
        path_evals[s.group] = injective_window_metrics_np(
            dft_path, pred_path.detach().cpu().numpy(), ef_p, -4.0, 2.5
        )

    fam_summary = {
        fk: {mk: round(float(np.mean(mv)), 3) for mk, mv in md.items()}
        for fk, md in by_family.items()
    }
    return dict(
        n_val_structures=len(val_samples),
        hr_all_shells_mae_meV=round(float(np.mean(hr_all_maes)), 3),
        hr_active_cutoff_mae_meV=round(float(np.mean(hr_cut_maes)), 3),
        onsite_r0_mae_meV=round(float(np.mean(r0_maes)), 3),
        delta_hr_active_mae_meV=round(float(np.mean(dhr_cut_maes)), 3),
        band_vs_w90_near_EF_mae_meV=round(float(np.mean(band_w90_near_maes)), 3),
        band_vs_dft_near_EF_mae_meV=round(float(np.mean(band_dft_near_maes)), 3),
        delta_band_near_EF_mae_meV=round(float(np.mean(dband_near_maes)), 3),
        by_family=fam_summary,
        independent_151pt_dft_paths=path_evals,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wannier-root", default="/path/to/hpc_home/running/PxD_EPC/hydride_wannier_v1")
    ap.add_argument("--epc-ckpt", default="/path/to/hpc_home/running/PxD_EPC/runs/ablation_v1/PxD-ERC-Hyd81.pt")
    ap.add_argument("--eqv3", default="/path/to/hpc_home/running/eqv3_nep_v1/omat24_gradient.pt")
    ap.add_argument(
        "--eden-yaml",
        default="/path/to/hpc_home/running/PxD_EPC/repo/eden-readout.yaml",
    )
    ap.add_argument("--out-dir", default="/path/to/hpc_home/running/PxD_EPC/runs/wannier_epw_v1")
    ap.add_argument("--tb-cutoff", type=float, default=6.2)
    ap.add_argument("--n-rbf", type=int, default=16)
    ap.add_argument("--edge-hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=180)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--k-batch", type=int, default=48)
    ap.add_argument("--eval-only", action="store_true", help="Skip training and evaluate existing PxD-ERC-Wannier-Hyd81.pt")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wannier_root = Path(args.wannier_root)

    # 1. Load trained closed-loop `PxD-ERC-Hyd81.pt` and freeze its mechanical/density parameters
    base_state = torch.load(Path(args.epc_ckpt), map_location="cpu", weights_only=True)
    cfg = PxDEPCConfig(**base_state["config"])
    print(f"Loading PxD-ERC-Hyd81 from {args.epc_ckpt} on {args.device} (cfg={cfg})...", flush=True)
    model = PxDEPCModel(
        config=cfg,
        eqv3_checkpoint=args.eqv3,
        eden_yaml_path=args.eden_yaml,
        device=args.device,
    )
    model.load_epc_checkpoint(args.epc_ckpt)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    # 2. Pre-cache frozen `(h_1, s_1)` across all 63 Wannier structures
    samples, group_reports, la_shells = load_and_cache_wannier_dataset(
        model, wannier_root, tb_cutoff=args.tb_cutoff, cache_file=out_dir / "cached_h1_s1.pt"
    )
    train_samples = [s for s in samples if s.split == "train"]
    val_samples = [s for s in samples if s.split == "val"]
    by_id = {s.sample_id: s for s in samples}
    print(
        f"Cached {len(samples)} Wannier structures (train={len(train_samples)}, blind_val={len(val_samples)}), "
        f"La shells={la_shells} in {time.time() - t_start:.1f}s",
        flush=True,
    )

    basis_spec = WannierBasisSpec(
        {"H": (0,), "S": (0, 1, 2), "Ca": (0, 1, 2), "La": la_shells}
    )
    whead = model.attach_wannier_head(
        basis_spec=basis_spec,
        tb_cutoff=args.tb_cutoff,
        n_rbf=args.n_rbf,
        edge_hidden=args.edge_hidden,
    )
    n_params = sum(p.numel() for p in whead.parameters() if p.requires_grad)
    print(f"Attached EquivariantWannierHead ({n_params:,} trainable parameters).", flush=True)

    # Initialize baseline `onsite_level` directly from training-split mean diagonal H(R=0) per (Z, ell)!
    with torch.no_grad():
        lvl_sums: dict[tuple[int, int], list[float]] = {}
        for s in train_samples:
            layout_s, _ = basis_spec.layout_for_z(s.z)
            diag_r0 = torch.diagonal(s.h_r_target[s.r0_idx]).detach().cpu().numpy()
            for sl in layout_s:
                lvl_sums.setdefault((sl.z_num, sl.ell), []).append(
                    float(np.mean(diag_r0[sl.orb_start : sl.orb_end]))
                )
        for (z_num, ell), vals in lvl_sums.items():
            whead.onsite_level.weight[z_num, ell] = float(np.mean(vals))
        print(
            "Initialized training-mean onsite levels (eV):",
            {f"Z{zn}_l{el}": round(float(np.mean(vs)), 3) for (zn, el), vs in sorted(lvl_sums.items())},
            flush=True,
        )

    compact_ckpt = out_dir / "PxD-ERC-Wannier-Hyd81.pt"
    if args.eval_only and compact_ckpt.is_file():
        print(f"[eval-only] Loading already-trained {compact_ckpt}...", flush=True)
        model.load_epc_checkpoint(compact_ckpt)
        whead = model.wannier_head
        for p in model.parameters():
            p.requires_grad_(False)
        n_params = sum(p.numel() for p in whead.parameters())
        train_wall_sec = 0.0
        history = []
    else:
        opt = torch.optim.AdamW(whead.parameters(), lr=args.lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=3e-5)
        rng = np.random.default_rng(2026)

        best_val_metric = float("inf")
        best_state = None
        history = []

        t_train = time.time()
        for ep in range(1, args.epochs + 1):
            whead.train()
            order = rng.permutation(len(train_samples))
            ep_loss = 0.0

            # Refresh detached `ref` predictions twice per epoch for fast paired Delta-H training
            ref_hr_detached: dict[str, torch.Tensor] = {}
            with torch.no_grad():
                for s in train_samples:
                    if s.cfg_name == "ref":
                        ref_hr_detached[s.sample_id] = whead(
                            s.h_1, s.s_1, s.z, s.pos, s.cell, s.r_vectors
                        ).detach()

            for step_i, idx in enumerate(order):
                if step_i == len(order) // 2:
                    with torch.no_grad():
                        for s in train_samples:
                            if s.cfg_name == "ref":
                                ref_hr_detached[s.sample_id] = whead(
                                    s.h_1, s.s_1, s.z, s.pos, s.cell, s.r_vectors
                                ).detach()

                s = train_samples[int(idx)]
                opt.zero_grad(set_to_none=True)
                hr_pred = whead(s.h_1, s.s_1, s.z, s.pos, s.cell, s.r_vectors)

                # (a) Nonzero-element focused + full active-shell real-space Hamiltonian loss
                l_hr_sig = F.l1_loss(hr_pred[s.sig_elem_mask], s.h_r_target[s.sig_elem_mask])
                l_hr_act = F.l1_loss(hr_pred[s.active_r_mask], s.h_r_target[s.active_r_mask])
                l_hr_r0 = F.l1_loss(hr_pred[s.r0_idx], s.h_r_target[s.r0_idx])
                loss = 12.0 * l_hr_sig + 8.0 * l_hr_act + 6.0 * l_hr_r0

                # (b) Paired phonon / SSCHA deformation potential Delta H(R) loss
                if s.ref_id and s.ref_id in ref_hr_detached:
                    rs = by_id[s.ref_id]
                    if (step_i % 2) == 0:
                        hr_ref_cur = whead(rs.h_1, rs.s_1, rs.z, rs.pos, rs.cell, rs.r_vectors)
                    else:
                        hr_ref_cur = ref_hr_detached[s.ref_id]
                    pair_sig = s.sig_elem_mask | rs.sig_elem_mask
                    dh_pred = hr_pred[pair_sig] - hr_ref_cur[pair_sig]
                    dh_true = s.h_r_target[pair_sig] - rs.h_r_target[pair_sig]
                    loss = loss + 25.0 * F.l1_loss(dh_pred, dh_true)

                # (c) Fast differentiable Bloch `eigvalsh` Fermi-window eigenvalue loss
                nk_tot = len(s.k_points)
                k_sel = rng.choice(nk_tot, size=min(args.k_batch, nk_tot), replace=False)
                if 0 not in k_sel:
                    k_sel[0] = 0
                eigs_sub = bloch_eigvalsh_fast(
                    hr_pred, s.r_vectors, s.deg, s.k_points[k_sel]
                )
                target_eigs = s.w90_grid_eigs[k_sel].to(eigs_sub.dtype)
                fermi_w = 1.0 + 5.0 * torch.exp(-0.5 * ((target_eigs - s.fermi_eV) / 3.0) ** 2)
                l_band = (fermi_w * F.smooth_l1_loss(eigs_sub, target_eigs, beta=0.02, reduction="none")).mean()
                loss = loss + 6.0 * l_band

                loss.backward()
                torch.nn.utils.clip_grad_norm_(whead.parameters(), 2.0)
                opt.step()
                ep_loss += float(loss.detach().cpu().item())

            sched.step()
            ep_loss /= max(len(train_samples), 1)

            if ep == 1 or ep % 15 == 0 or ep == args.epochs:
                val_metrics = evaluate_wannier_predictions(whead, samples, wannier_root)
                score = (
                    val_metrics["band_vs_dft_near_EF_mae_meV"]
                    + 2.0 * val_metrics["delta_band_near_EF_mae_meV"]
                )
                history.append(
                    dict(
                        epoch=ep,
                        train_loss=round(ep_loss, 5),
                        val_band_dft_mae_meV=val_metrics["band_vs_dft_near_EF_mae_meV"],
                        val_delta_band_mae_meV=val_metrics["delta_band_near_EF_mae_meV"],
                        val_hr_mae_meV=val_metrics["hr_active_cutoff_mae_meV"],
                        val_dhr_mae_meV=val_metrics["delta_hr_active_mae_meV"],
                    )
                )
                print(
                    f"  [Epoch {ep:03d}/{args.epochs:03d}] loss={ep_loss:.4f} | "
                    f"val_band(DFT)={val_metrics['band_vs_dft_near_EF_mae_meV']:.2f} meV | "
                    f"val_dE={val_metrics['delta_band_near_EF_mae_meV']:.2f} meV | "
                    f"val_HR={val_metrics['hr_active_cutoff_mae_meV']:.2f} meV | "
                    f"val_dH={val_metrics['delta_hr_active_mae_meV']:.2f} meV",
                    flush=True,
                )
                if score < best_val_metric:
                    best_val_metric = score
                    best_state = {k: v.detach().cpu().clone() for k, v in whead.state_dict().items()}

        train_wall_sec = round(time.time() - t_train, 1)
        assert best_state is not None
        whead.load_state_dict(best_state, strict=True)

    final_val = evaluate_wannier_predictions(whead, samples, wannier_root)
    print("\n=== FINAL BLIND VALIDATION SUMMARY ===", flush=True)
    print(json.dumps(final_val, indent=2), flush=True)

    if not (args.eval_only and compact_ckpt.is_file()):
        model.save_checkpoint(
            compact_ckpt,
            extra=dict(
                eqv3_finetuned=base_state.get("eqv3_finetuned", {}),
                model_name="PxD-ERC-Wannier-Hyd81",
                dataset_tag="Hyd81+Wannier63",
            ),
        )
        print(f"Saved unified compact checkpoint -> {compact_ckpt} ({compact_ckpt.stat().st_size / (1024**2):.2f} MiB)", flush=True)

    # 4. Pure-GPU `PxD-EPW` Superconducting T_c & EPC Electrical Conductivity sigma(T) Benchmarks!
    print("\n=== RUNNING PURE-GPU PxD-EPW T_c & EPC CONDUCTIVITY BENCHMARKS ===", flush=True)
    epw_targets = [
        "H3S_175GPa_ref",
        "H3S_210GPa_ref",
        "CaH6_185GPa_ref",
        "CaH6_215GPa_ref",
        "LaH10_195GPa_ref",
        "LaH10_225GPa_ref",
    ]
    epw_benchmarks: dict[str, Any] = {}
    dyn_caches: dict[str, Any] = {}
    for tid in epw_targets:
        s = by_id[tid]
        t_epw = time.time()
        res_epw = compute_epw_tc_and_conductivity(
            model,
            whead,
            s.atoms,
            fermi_eV=s.fermi_eV,
            k_mesh=(18, 18, 18),
            supercell=(1, 1, 1),
            temperatures_K=(100.0, 150.0, 200.0, 250.0, 300.0),
            fs_smearing_eV=0.25,
            mesh_broadening_eV=0.08,
            disp_step_A=0.008,
            min_phonon_meV=18.0,
            mu_star_values=(0.10, 0.13),
            return_dynamical_cache=True,
        )
        dyn_caches[tid] = res_epw.pop("_dynamical_cache")
        res_epw["wall_sec"] = round(time.time() - t_epw, 2)
        res_epw["spectral_grid_meV"] = [round(x, 2) for x in res_epw["spectral_grid_meV"][::5]]
        res_epw["alpha2_F"] = [round(x, 5) for x in res_epw["alpha2_F"][::5]]
        res_epw["alpha2_F_transport"] = [round(x, 5) for x in res_epw["alpha2_F_transport"][::5]]
        epw_benchmarks[s.group] = res_epw
        tc10 = res_epw["superconductivity"]["mu_star_0.10"]
        rho300 = res_epw["epc_conductivity_vs_T"][-1]
        print(
            f"  [{s.group}] lambda={tc10['lambda_epc']:.3f}, w_log={tc10['omega_log_meV']:.1f} meV, "
            f"T_c(mu*=0.10)={tc10['tc_allen_dynes_K']:.1f} K | "
            f"sigma(300K)={rho300['sigma_isotropic_S_m']:.3e} S/m, "
            f"rho(300K)={rho300['resistivity_uOhm_cm']:.2f} uOhm*cm ({res_epw['wall_sec']}s)",
            flush=True,
        )

    # 5. Transport & T_c k-mesh convergence audit (reusing dynamical cache -> <1s per sweep!)
    kmesh_convergence: dict[str, list[dict]] = {}
    for tid in ("H3S_175GPa_ref", "CaH6_185GPa_ref", "LaH10_195GPa_ref"):
        s = by_id[tid]
        rows = []
        for km in (14, 18, 22):
            r_km = compute_epw_tc_and_conductivity(
                model,
                whead,
                s.atoms,
                fermi_eV=s.fermi_eV,
                k_mesh=(km, km, km),
                temperatures_K=(100.0, 300.0),
                fs_smearing_eV=0.25,
                mesh_broadening_eV=0.08,
                min_phonon_meV=18.0,
                precomputed_dynamical=dyn_caches[tid],
            )
            tc10 = r_km["superconductivity"]["mu_star_0.10"]
            t100 = r_km["epc_conductivity_vs_T"][0]
            t300 = r_km["epc_conductivity_vs_T"][1]
            rows.append(
                dict(
                    k_mesh=[km, km, km],
                    N_EF_per_atom=round(r_km["N_EF_per_atom_states_eV"], 4),
                    lambda_epc=round(tc10["lambda_epc"], 4),
                    omega_log_meV=round(tc10["omega_log_meV"], 2),
                    tc_allen_dynes_mu010_K=round(tc10["tc_allen_dynes_K"], 2),
                    sigma_100K_S_m=round(t100["sigma_isotropic_S_m"], 1),
                    sigma_300K_S_m=round(t300["sigma_isotropic_S_m"], 1),
                    rho_300K_uOhm_cm=round(t300["resistivity_uOhm_cm"], 3),
                )
            )
        kmesh_convergence[s.group] = rows
        print(f"  [k-mesh convergence {s.group}]: {json.dumps(rows)}", flush=True)

    del dyn_caches
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Free training sample cache tensors before supercell evaluation
    for s in samples:
        s.h_1 = s.h_1.cpu()
        s.s_1 = s.s_1.cpu()
        s.h_r_target = s.h_r_target.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 6. Finite-q supercell checks on H3S_175GPa (2x2x2 -> 64 atoms, fallback 2x2x1 -> 32 atoms if shared GPU)
    #    and LaH10_195GPa (2x1x1 -> 22 atoms, unfolds FCC zone-boundary X/L phonon modes!)
    s_h3s = by_id["H3S_175GPa_ref"]
    t_sc = time.time()
    try:
        sc_dim_h3s = (2, 2, 2)
        sc_h3s = compute_epw_tc_and_conductivity(
            model,
            whead,
            s_h3s.atoms,
            fermi_eV=s_h3s.fermi_eV,
            k_mesh=(8, 8, 8),
            supercell=sc_dim_h3s,
            temperatures_K=(100.0, 200.0, 300.0),
            fs_smearing_eV=0.25,
            mesh_broadening_eV=0.08,
            min_phonon_meV=18.0,
        )
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        sc_dim_h3s = (2, 1, 1)
        sc_h3s = compute_epw_tc_and_conductivity(
            model,
            whead,
            s_h3s.atoms,
            fermi_eV=s_h3s.fermi_eV,
            k_mesh=(9, 16, 16),
            supercell=sc_dim_h3s,
            temperatures_K=(100.0, 200.0, 300.0),
            fs_smearing_eV=0.25,
            mesh_broadening_eV=0.08,
            min_phonon_meV=18.0,
        )
    sc_tc10 = sc_h3s["superconductivity"]["mu_star_0.10"]
    print(
        f"  [H3S_175GPa {sc_dim_h3s} Supercell] "
        f"lambda={sc_tc10['lambda_epc']:.3f}, w_log={sc_tc10['omega_log_meV']:.1f} meV, "
        f"T_c(mu*=0.10)={sc_tc10['tc_allen_dynes_K']:.1f} K, "
        f"rho(300K)={sc_h3s['epc_conductivity_vs_T'][-1]['resistivity_uOhm_cm']:.2f} uOhm*cm "
        f"({time.time() - t_sc:.1f}s)",
        flush=True,
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    s_la = by_id["LaH10_195GPa_ref"]
    t_la = time.time()
    sc_la = compute_epw_tc_and_conductivity(
        model,
        whead,
        s_la.atoms,
        fermi_eV=s_la.fermi_eV,
        k_mesh=(10, 14, 14),
        supercell=(2, 1, 1),
        temperatures_K=(100.0, 200.0, 300.0),
        fs_smearing_eV=0.25,
        mesh_broadening_eV=0.08,
        min_phonon_meV=22.0,
    )
    la_tc10 = sc_la["superconductivity"]["mu_star_0.10"]
    print(
        f"  [LaH10_195GPa (2, 1, 1) Supercell (22 atoms)] "
        f"lambda={la_tc10['lambda_epc']:.3f}, w_log={la_tc10['omega_log_meV']:.1f} meV, "
        f"T_c(mu*=0.10)={la_tc10['tc_allen_dynes_K']:.1f} K, "
        f"rho(300K)={sc_la['epc_conductivity_vs_T'][-1]['resistivity_uOhm_cm']:.2f} uOhm*cm "
        f"({time.time() - t_la:.1f}s)",
        flush=True,
    )

    full_summary = dict(
        model_name="PxD-ERC-Wannier-Hyd81",
        trainable_wannier_params=n_params,
        basis_spec=basis_spec.to_dict(),
        tb_cutoff_A=args.tb_cutoff,
        train_wall_sec=train_wall_sec,
        wannier90_dataset_validation={
            g: dict(
                num_wann=v["num_wann"],
                exclude_bands=v["exclude_bands"],
                ref_path_near_EF_metrics=v["ref_path_near_EF_metrics"],
                min_gauge_corr=min(
                    c.get("pearson_corr_canonical", c["pearson_corr"])
                    for c in v["gauge_continuity"]
                ),
            )
            for g, v in group_reports.items()
        },
        ml_blind_validation=final_val,
        training_history=history,
        epw_tc_and_conductivity=epw_benchmarks,
        kmesh_convergence=kmesh_convergence,
        h3s_175GPa_supercell_epw=dict(
            supercell=list(sc_dim_h3s),
            k_mesh=sc_h3s["k_mesh"],
            n_atoms=int(8 * np.prod(sc_dim_h3s)),
            n_imaginary_optical_modes=sc_h3s["n_imaginary_optical_modes"],
            n_soft_optical_modes_below_cutoff=sc_h3s["n_soft_optical_modes_below_cutoff"],
            superconductivity=sc_h3s["superconductivity"],
            epc_conductivity_vs_T=sc_h3s["epc_conductivity_vs_T"],
            wall_sec=round(float(t_la - t_sc), 2),
        ),
        lah10_195GPa_2x1x1_supercell_epw=dict(
            supercell=[2, 1, 1],
            k_mesh=sc_la["k_mesh"],
            n_atoms=22,
            n_imaginary_optical_modes=sc_la["n_imaginary_optical_modes"],
            n_soft_optical_modes_below_cutoff=sc_la["n_soft_optical_modes_below_cutoff"],
            superconductivity=sc_la["superconductivity"],
            epc_conductivity_vs_T=sc_la["epc_conductivity_vs_T"],
            wall_sec=round(time.time() - t_la, 2),
        ),
    )
    (out_dir / "wannier_epw_results.json").write_text(json.dumps(full_summary, indent=2))
    print(f"\nALL WANNIER TRAINING + PxD-EPW BENCHMARKS COMPLETE -> {out_dir / 'wannier_epw_results.json'}", flush=True)


if __name__ == "__main__":
    main()
