"""3-Model Closed-Loop Electron-Phonon Coupling Ablation Benchmark on Hydride Superconductors.

Evaluates on held-out megabar VASP DFT test structures across H3S, CaH6, and LaH10:
  0. `zero_shot`       : Pretrained EqV3 OMat-G + FlowGemini/DFT-1616 before hydride fine-tuning
  1. `eqv3_only`       : Traditional MLIP baseline (unfreezes top EqV3 blocks on E/F/stress; EPC & screening frozen at 0)
  2. `epc_no_chgcar`   : Matched-capacity control (full PxD-EPC architecture trained without CHGCAR density supervision)
  3. `pxd_epc_full`    : Full closed-loop PxD-EPC jointly supervised on (E, F, stress) + paired CHGCAR (rho, Delta_rho) + N(E_F)
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch

from pxd_epc import (
    PxDEPCConfig,
    PxDEPCModel,
    build_crystal_graph,
    minimum_image_displacement,
)
from pxd_epc.model import EV_A3_TO_GPA
from pxd_epc.trainer import (
    AsymmetricEPCTrainer,
    EPCTrainConfig,
    HydrideSample,
    load_samples_from_manifest,
    validate_samples_dataset,
)


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sample_group_name(sample_id: str) -> str:
    parts = sample_id.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else sample_id


def apply_group_holdout(
    samples: list[HydrideSample],
    val_groups: set[str] | None = None,
    test_groups: set[str] | None = None,
    repartition_all: bool = False,
) -> list[HydrideSample]:
    """Assign whole `(material_pressure)` groups to `val` / `test` safely.

    Safety guarantees:
      1. At least one non-empty group must be requested across `val_groups` / `test_groups`.
      2. Every requested group name in `val_groups` and `test_groups` MUST exist in `samples`.
      3. `val_groups` and `test_groups` must be disjoint.
      4. Existing `test` groups in the manifest can never be implicitly downgraded to `train` or `val`
         unless `repartition_all=True` is explicitly requested with a non-empty `test_groups`.
      5. When `repartition_all=False` (the default), unspecified groups keep their manifest split
         instead of collapsing existing `val` or `test` splits into `train`.
    """
    val_groups = set(val_groups or set())
    test_groups = set(test_groups or set())
    if not val_groups and not test_groups:
        raise ValueError(
            "apply_group_holdout requires at least one group name in `val_groups` or `test_groups`."
        )
    if any(not str(g).strip() for g in (val_groups | test_groups)):
        raise ValueError("Group names in `val_groups` / `test_groups` must be non-empty strings.")
    overlap = val_groups & test_groups
    if overlap:
        raise ValueError(f"val_groups and test_groups overlap: {sorted(overlap)}")

    available_groups = {_sample_group_name(s.sample_id) for s in samples}
    unknown = (val_groups | test_groups) - available_groups
    if unknown:
        raise ValueError(
            f"Unknown group name(s) {sorted(unknown)} not present in dataset; "
            f"available groups: {sorted(available_groups)}"
        )

    existing_test_groups = {
        _sample_group_name(s.sample_id) for s in samples if s.split == "test"
    }
    downgraded_to_val = existing_test_groups & val_groups
    if downgraded_to_val and not repartition_all:
        raise ValueError(
            f"Refusing to downgrade existing 'test' group(s) {sorted(downgraded_to_val)} to 'val' "
            "without --repartition-all."
        )
    if repartition_all and existing_test_groups and not test_groups:
        raise ValueError(
            f"Manifest contains existing 'test' group(s) {sorted(existing_test_groups)}; "
            "specify --test-groups explicitly when using --repartition-all."
        )

    out = []
    for s in samples:
        sc = copy.copy(s)
        grp = _sample_group_name(sc.sample_id)
        if grp in test_groups:
            sc.split = "test"
        elif grp in val_groups:
            sc.split = "val"
        elif repartition_all:
            sc.split = "train"
        out.append(sc)

    validate_samples_dataset(out)
    return out


@torch.no_grad()
def evaluate_full_benchmark(
    model: PxDEPCModel,
    all_samples: list[HydrideSample],
    eval_split: str = "val",
) -> dict[str, object]:
    """Evaluate mechanical, full-grid density, secant mode stiffness, and exact VJP force attribution."""
    validate_samples_dataset(all_samples)
    model.eval()
    by_id = {s.sample_id: s for s in all_samples}
    val_samples = [s for s in all_samples if s.split == eval_split]

    f_maes, df_maes, k_mode_maes, s_maes_gpa, e_maes_mev, dos_maes = [], [], [], [], [], []
    skipped_zero_disp_stiffness = 0
    rho_pcts, drho_ne_pcts, drho_rel_pcts = [], [], []
    by_sys: dict[str, dict[str, list[float]]] = {}
    epc_decomp_modes = []

    # Cache equilibrium reference predictions for paired Delta_F and full-grid Delta_rho
    ref_cache: dict[str, dict[str, object]] = {}
    for s in val_samples:
        if s.ref_id and s.ref_id in by_id and s.ref_id not in ref_cache:
            rs = by_id[s.ref_id]
            rg = build_crystal_graph(rs.atoms, cutoff=model.config.cutoff, device=model.dev)
            rout = model.forward_graph(
                rg, compute_forces=True, compute_stress=True, decompose_forces=True
            )
            r_grid = (
                model.predict_grid_density(
                    rs.atoms,
                    tuple(rs.deform_density.shape),
                    coeff=rout["coeff"].detach(),
                )
                if rs.deform_density is not None
                else None
            )
            ref_cache[s.ref_id] = dict(
                atoms=rs.atoms,
                forces=rout["forces"].detach().cpu().numpy(),
                forces_coeff=rout["forces_coeff_feedback"].detach().cpu().numpy(),
                forces_screen=rout["forces_screen_feedback"].detach().cpu().numpy(),
                forces_latent=rout["forces_latent_electronic"].detach().cpu().numpy(),
                forces_joint=rout["forces_electronic_joint"].detach().cpu().numpy(),
                forces_direct=rout["forces_epc_direct"].detach().cpu().numpy(),
                grid=r_grid,
                volume=rs.volume,
                dft_forces=rs.forces,
                dft_grid=rs.deform_density,
            )

    for s in val_samples:
        sys_tag = s.sample_id.split("_")[0]  # H3S, CaH6, LaH10
        bucket = by_sys.setdefault(sys_tag, {})
        n_atoms = len(s.atoms)

        is_opt_mode = "_mode_" in s.sample_id
        g = build_crystal_graph(s.atoms, cutoff=model.config.cutoff, device=model.dev)
        out = model.forward_graph(
            g,
            compute_forces=True,
            compute_stress=True,
            decompose_forces=is_opt_mode,
        )

        pred_e = float(out["energy"].detach().cpu().item())
        pred_f = out["forces"].detach().cpu().numpy()
        pred_s = out["stress"].detach().cpu().numpy()

        if s.energy is not None:
            e_err = 1000.0 * abs(pred_e - s.energy) / n_atoms
            e_maes_mev.append(e_err)
            bucket.setdefault("energy_mae_meV_atom", []).append(e_err)

        if s.forces is not None:
            f_err = 1000.0 * float(np.mean(np.abs(pred_f - s.forces)))
            f_maes.append(f_err)
            bucket.setdefault("force_mae_meV_A", []).append(f_err)

        if s.stress is not None:
            s_err_gpa = float(np.mean(np.abs(pred_s - s.stress))) * EV_A3_TO_GPA
            s_maes_gpa.append(s_err_gpa)
            bucket.setdefault("stress_mae_GPa", []).append(s_err_gpa)

        if s.dos_ef is not None and "dos_ef" in out:
            d_err = abs(float(out["dos_ef"].detach().cpu().item()) - s.dos_ef) / n_atoms
            dos_maes.append(d_err)

        if s.ref_id in ref_cache:
            rc = ref_cache[s.ref_id]
            if s.forces is not None and rc["dft_forces"] is not None:
                df_pred = pred_f - rc["forces"]
                df_dft = s.forces - rc["dft_forces"]
                df_err = 1000.0 * float(np.mean(np.abs(df_pred - df_dft)))
                df_maes.append(df_err)
                bucket.setdefault("delta_force_mae_meV_A", []).append(df_err)

                if is_opt_mode:
                    f_coeff = out["forces_coeff_feedback"].detach().cpu().numpy()
                    f_scr = out["forces_screen_feedback"].detach().cpu().numpy()
                    f_lat = out["forces_latent_electronic"].detach().cpu().numpy()
                    f_jnt = out["forces_electronic_joint"].detach().cpu().numpy()
                    f_dir = out["forces_epc_direct"].detach().cpu().numpy()

                    # Exact Voronoi Wigner-Seitz minimum-image displacement vector u = MIC(R - R_ref)
                    # for finite-amplitude secant mode stiffness in arbitrary skewed triclinic cells.
                    ref_at = rc["atoms"]
                    u_vec = minimum_image_displacement(
                        s.atoms.positions, ref_at.positions, s.atoms.cell.array
                    )
                    u_norm = float(np.linalg.norm(u_vec))
                    if u_norm > 1e-6:
                        u_hat = u_vec / u_norm
                        k_dft = -float(np.sum(df_dft * u_hat)) / u_norm
                        k_pred = -float(np.sum(df_pred * u_hat)) / u_norm
                        k_mode_maes.append(abs(k_pred - k_dft))
                        df_coeff_proj = -float(np.sum((f_coeff - rc["forces_coeff"]) * u_hat)) / u_norm
                        df_scr_proj = -float(np.sum((f_scr - rc["forces_screen"]) * u_hat)) / u_norm
                        df_lat_proj = -float(np.sum((f_lat - rc["forces_latent"]) * u_hat)) / u_norm
                        df_dir_proj = -float(np.sum((f_dir - rc["forces_direct"]) * u_hat)) / u_norm
                    else:
                        skipped_zero_disp_stiffness += 1
                        k_dft = None
                        k_pred = None
                        df_coeff_proj = None
                        df_scr_proj = None
                        df_lat_proj = None
                        df_dir_proj = None

                    epc_decomp_modes.append(
                        dict(
                            id=s.sample_id,
                            disp_norm_A=u_norm,
                            k_mode_dft_eV_A2=k_dft,
                            k_mode_pred_eV_A2=k_pred,
                            k_mode_coeff_eV_A2=df_coeff_proj,
                            k_mode_screen_eV_A2=df_scr_proj,
                            k_mode_latent_eV_A2=df_lat_proj,
                            k_mode_direct_eV_A2=df_dir_proj,
                            dft_delta_f_rms_eV_A=float(np.sqrt(np.mean(df_dft**2))),
                            coeff_feedback_f_rms_eV_A=float(np.sqrt(np.mean(f_coeff**2))),
                            density_feedback_f_rms_eV_A=float(np.sqrt(np.mean(f_coeff**2))),
                            screen_feedback_f_rms_eV_A=float(np.sqrt(np.mean(f_scr**2))),
                            latent_electronic_f_rms_eV_A=float(np.sqrt(np.mean(f_lat**2))),
                            electronic_joint_f_rms_eV_A=float(np.sqrt(np.mean(f_jnt**2))),
                            epc_direct_f_rms_eV_A=float(np.sqrt(np.mean(f_dir**2))),
                            k_tf_invA=float(out["k_tf"].detach().cpu().item()),
                            energy_epc_eV=float(out["energy_epc"].detach().cpu().item()),
                            energy_screen_eV=float(out["energy_screen"].detach().cpu().item()),
                        )
                    )

        if s.deform_density is not None:
            ne = max(float(s.nelect or n_atoms), 1.0)
            pred_grid = model.predict_grid_density(
                s.atoms,
                tuple(s.deform_density.shape),
                coeff=out["coeff"].detach(),
            )
            e_rho = 100.0 * s.volume * float(np.mean(np.abs(pred_grid - s.deform_density))) / ne
            rho_pcts.append(e_rho)
            bucket.setdefault("E_rho_pct", []).append(e_rho)

            if s.ref_id in ref_cache and ref_cache[s.ref_id]["grid"] is not None:
                rc = ref_cache[s.ref_id]
                dq_pred = s.volume * pred_grid - rc["volume"] * rc["grid"]
                dq_dft = s.volume * s.deform_density - rc["volume"] * rc["dft_grid"]
                mean_err = float(np.mean(np.abs(dq_pred - dq_dft)))
                mean_dft = max(float(np.mean(np.abs(dq_dft))), 1e-8)
                ed_ne = 100.0 * mean_err / ne
                ed_rel = 100.0 * mean_err / mean_dft
                drho_ne_pcts.append(ed_ne)
                drho_rel_pcts.append(ed_rel)
                bucket.setdefault("E_delta_Ne_pct", []).append(ed_ne)
                bucket.setdefault("E_delta_rel_pct", []).append(ed_rel)

    sys_summary = {
        sys_k: {m_k: float(np.mean(vals)) for m_k, vals in m_dict.items()}
        for sys_k, m_dict in by_sys.items()
    }
    return dict(
        eval_split=eval_split,
        n_evaluated_samples=len(val_samples),
        force_mae_meV_A=float(np.mean(f_maes)) if f_maes else None,
        delta_force_mae_meV_A=float(np.mean(df_maes)) if df_maes else None,
        mode_stiffness_mae_eV_A2=float(np.mean(k_mode_maes)) if k_mode_maes else None,
        secant_mode_stiffness_mae_eV_A2=float(np.mean(k_mode_maes)) if k_mode_maes else None,
        skipped_zero_disp_stiffness_count=skipped_zero_disp_stiffness,
        stress_mae_GPa=float(np.mean(s_maes_gpa)) if s_maes_gpa else None,
        energy_mae_meV_atom=float(np.mean(e_maes_mev)) if e_maes_mev else None,
        dos_ef_mae_per_atom=float(np.mean(dos_maes)) if dos_maes else None,
        E_rho_pct=float(np.mean(rho_pcts)) if rho_pcts else None,
        E_delta_Ne_pct=float(np.mean(drho_ne_pcts)) if drho_ne_pcts else None,
        E_delta_rel_pct=float(np.mean(drho_rel_pcts)) if drho_rel_pcts else None,
        by_system=sys_summary,
        optical_mode_decomposition=epc_decomp_modes,
    )


def build_fresh_model(args) -> PxDEPCModel:
    torch.manual_seed(args.seed)
    cfg = PxDEPCConfig(
        flow_steps=args.flow_steps,
        epc_use_latent=not getattr(args, "pure_coeff", False),
        backbone_type="eqv3" if args.eqv3 else "standalone",
        eqv3_train_mode=args.eqv3_mode,
        eqv3_unfreeze_top_k=args.unfreeze_top_k,
        decoder_type="edengnn" if args.eden_yaml else "native",
    )
    model = PxDEPCModel(
        config=cfg,
        eqv3_checkpoint=args.eqv3,
        eden_yaml_path=args.eden_yaml,
        device=args.device,
    )
    if args.pxd_weights:
        info = model.load_pxd_bridge_checkpoint(args.pxd_weights)
        print(f"Loaded base PxD weights ({args.pxd_weights}): loaded_decoder={info['loaded_decoder']}", flush=True)
    return model


def strip_chgcar_targets(
    samples: list[HydrideSample],
    keep_dos: bool = True,
    drop_unsupervised_train: bool = False,
) -> list[HydrideSample]:
    """Remove only CHGCAR deformation density targets from training split for single-variable CHGCAR ablation.

    When `drop_unsupervised_train=True`, any training frame left without supervised labels after stripping
    density (and optional DOS) is excluded from optimizer updates, and any `ref_id` pointing to such an
    excluded density-only reference frame is cleared within the stripped training list (since neither
    `Delta_F` nor `Delta_rho` paired supervision exists against a mechanical-label-free reference).
    """
    stripped: list[HydrideSample] = []
    dropped_train_ids: set[str] = set()
    for s in samples:
        sc = copy.copy(s)
        if sc.split == "train":
            sc.deform_density = None
            if not keep_dos:
                sc.dos_ef = None
            if drop_unsupervised_train and (
                sc.energy is None
                and sc.forces is None
                and sc.stress is None
                and sc.dos_ef is None
            ):
                dropped_train_ids.add(sc.sample_id)
                continue
        stripped.append(sc)

    if dropped_train_ids:
        for sc in stripped:
            if sc.ref_id in dropped_train_ids:
                sc.ref_id = None
    return stripped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--eqv3", default=None)
    ap.add_argument("--pxd-weights", default=None)
    ap.add_argument("--eden-yaml", default=None)
    ap.add_argument("--eqv3-mode", default="top_blocks", choices=["frozen", "top_blocks", "full"])
    ap.add_argument("--unfreeze-top-k", type=int, default=2)
    ap.add_argument("--flow-steps", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--probes", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--select-metric", default="force", choices=["force", "joint", "loss"], help="Uniform primary checkpoint selection metric across arms")
    ap.add_argument("--pure-coeff", action="store_true", help="Disable latent s_1/dh shortcut in EPCFunctionalHead")
    ap.add_argument("--val-groups", nargs="+", default=None, help="Optional whole-group validation holdout (requires >=1 group, e.g. H3S_210GPa)")
    ap.add_argument("--test-groups", nargs="+", default=None, help="Optional whole-group blind test holdout (requires >=1 group, e.g. LaH10_225GPa)")
    ap.add_argument("--repartition-all", action="store_true", help="Reassign all unspecified groups to 'train' when applying --val-groups/--test-groups")
    ap.add_argument(
        "--arms",
        default="0,1,2,3",
        help="Comma-separated arm indices to run in this process (e.g. '1' or '0,1,2,3')",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    selected_arms = {int(x.strip()) for x in args.arms.split(",") if x.strip()}
    valid_arms = {0, 1, 2, 3}
    if not selected_arms or not selected_arms.issubset(valid_arms):
        raise ValueError(
            f"Invalid --arms={args.arms!r}; specify a non-empty subset of {sorted(valid_arms)}."
        )

    val_grp_set: set[str] | None = None
    if args.val_groups is not None:
        if not args.val_groups or any(not str(g).strip() for g in args.val_groups):
            raise ValueError("--val-groups requires at least one non-empty group name.")
        val_grp_set = {str(g).strip() for g in args.val_groups}

    test_grp_set: set[str] | None = None
    if args.test_groups is not None:
        if not args.test_groups or any(not str(g).strip() for g in args.test_groups):
            raise ValueError("--test-groups requires at least one non-empty group name.")
        test_grp_set = {str(g).strip() for g in args.test_groups}

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading hydride superconductor dataset from {args.manifest}...", flush=True)
    samples = load_samples_from_manifest(args.manifest)
    if val_grp_set is not None or test_grp_set is not None:
        samples = apply_group_holdout(
            samples,
            val_groups=val_grp_set,
            test_groups=test_grp_set,
            repartition_all=args.repartition_all,
        )
    validate_samples_dataset(samples)
    train_ids = [s.sample_id for s in samples if s.split == "train"]
    val_ids = [s.sample_id for s in samples if s.split == "val"]
    test_ids = [s.sample_id for s in samples if s.split == "test"]
    if not train_ids:
        raise ValueError("Partition contains zero 'train' structures.")
    if test_grp_set is not None and not test_ids:
        raise ValueError("--test-groups was requested, but zero 'test' structures were selected.")
    if val_grp_set is not None and not val_ids:
        raise ValueError("--val-groups was requested, but zero 'val' structures were selected.")
    eval_target_split = "test" if test_ids else ("val" if val_ids else "train")
    print(
        f"Loaded {len(samples)} VASP structures "
        f"(train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)})",
        flush=True,
    )

    partition_summary = dict(
        eval_target_split=eval_target_split,
        counts=dict(train=len(train_ids), val=len(val_ids), test=len(test_ids)),
        train_ids=train_ids,
        val_ids=val_ids,
        test_ids=test_ids,
    )
    results: dict[str, object] = dict(partition_summary=partition_summary)

    # Arm 0: Pretrained Zero-Shot (or uninitialized standalone baseline if no --eqv3 / --pxd-weights supplied)
    if 0 in selected_arms:
        print("\n=== [Arm 0/3] Evaluating Zero-Shot Baseline ===", flush=True)
        m0 = build_fresh_model(args)
        arm0_res = evaluate_full_benchmark(m0, samples, eval_split=eval_target_split)
        arm0_res["is_pretrained_zero_shot"] = bool(args.eqv3 or args.pxd_weights)
        results["0_zero_shot"] = arm0_res
        (out_dir / "res_arm0.json").write_text(
            json.dumps(results["0_zero_shot"], indent=2, allow_nan=False), encoding="utf-8"
        )
        print("Zero-shot summary:", json.dumps(results["0_zero_shot"], indent=2, allow_nan=False), flush=True)
        del m0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _finalize_arm(arm_model, ckpt_path: Path, hist: list[dict], t_start: float) -> dict:
        final_eval = evaluate_full_benchmark(arm_model, samples, eval_split=eval_target_split)
        saved_meta = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        arm_model.load_epc_checkpoint(ckpt_path)
        sel_eval = evaluate_full_benchmark(arm_model, samples, eval_split=eval_target_split)
        sel_eval["selected_epoch"] = int(saved_meta.get("epoch", len(hist)))
        sel_eval["checkpoint_sha256"] = _sha256(ckpt_path)
        sel_eval["wall_sec"] = round(time.perf_counter() - t_start, 1)
        sel_eval["final_train_loss"] = hist[-1]["loss"]
        sel_eval["final_epoch_eval"] = final_eval
        sel_eval["epoch_history"] = hist
        return sel_eval

    # Arm 1: Pure MLIP fine-tuning (EPC & ScreenedHartree frozen at 0, flow regularizers off)
    if 1 in selected_arms:
        print("\n=== [Arm 1/3] Training Pure MLIP Baseline (`eqv3_only`, EPC/Screening disabled) ===", flush=True)
        t1 = time.perf_counter()
        m1 = build_fresh_model(args)
        m1.bridge.requires_grad_(False)
        m1.decoder.requires_grad_(False)
        m1.epc_head.requires_grad_(False)
        if m1.dos_head is not None:
            m1.dos_head.requires_grad_(False)
        cfg1 = EPCTrainConfig(
            epochs=args.epochs,
            probes_per_step=args.probes,
            backbone_lr=2e-5,
            density_weight=0.0,
            delta_density_weight=0.0,
            dos_weight=0.0,
            anchor_weight=0.0,
            flow_straight_weight=0.0,
            flow_ke_weight=0.0,
            seed=args.seed,
            select_metric=args.select_metric,
        )
        ckpt1 = out_dir / "arm1_eqv3_only.pt"
        samples_arm1 = strip_chgcar_targets(
            samples, keep_dos=False, drop_unsupervised_train=True
        )
        tr1 = AsymmetricEPCTrainer(model=m1, samples=samples_arm1, config=cfg1)
        hist1 = tr1.fit(save_path=ckpt1)
        res1 = _finalize_arm(m1, ckpt1, hist1, t1)
        res1["active_train_ids"] = list(tr1.train_ids)
        results["1_eqv3_only"] = res1
        (out_dir / "res_arm1.json").write_text(
            json.dumps(res1, indent=2, allow_nan=False), encoding="utf-8"
        )
        print(
            "Arm 1 (`eqv3_only`) summary:",
            json.dumps({k: v for k, v in res1.items() if k != "epoch_history"}, indent=2, allow_nan=False),
            flush=True,
        )
        del m1, tr1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Arm 2: Single-variable CHGCAR ablation (identical DOS supervision, seed, shuffle & selection metric; ONLY CHGCAR removed)
    if 2 in selected_arms:
        print("\n=== [Arm 2/3] Training Single-Variable Control (`epc_no_chgcar`, DOS kept identical) ===", flush=True)
        t2 = time.perf_counter()
        m2 = build_fresh_model(args)
        cfg2 = EPCTrainConfig(
            epochs=args.epochs,
            probes_per_step=args.probes,
            bridge_lr=1e-4,
            decoder_lr=1.5e-5,
            epc_lr=2e-4,
            backbone_lr=2e-5,
            density_weight=0.0,
            delta_density_weight=0.0,
            dos_weight=0.2,
            seed=args.seed,
            select_metric=args.select_metric,
        )
        ckpt2 = out_dir / "arm2_epc_no_chgcar.pt"
        samples_arm2 = strip_chgcar_targets(
            samples, keep_dos=True, drop_unsupervised_train=True
        )
        tr2 = AsymmetricEPCTrainer(model=m2, samples=samples_arm2, config=cfg2)
        hist2 = tr2.fit(save_path=ckpt2)
        res2 = _finalize_arm(m2, ckpt2, hist2, t2)
        res2["active_train_ids"] = list(tr2.train_ids)
        results["2_epc_no_chgcar"] = res2
        (out_dir / "res_arm2.json").write_text(
            json.dumps(res2, indent=2, allow_nan=False), encoding="utf-8"
        )
        print(
            "Arm 2 (`epc_no_chgcar`) summary:",
            json.dumps({k: v for k, v in res2.items() if k != "epoch_history"}, indent=2, allow_nan=False),
            flush=True,
        )
        del m2, tr2
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Arm 3: Full Closed-Loop PxD-EPC (Joint E/F/stress + CHGCAR rho & Delta_rho + N(E_F))
    if 3 in selected_arms:
        print("\n=== [Arm 3/3] Training Full Closed-Loop `PxD-EPC` (`pxd_epc_full`) ===", flush=True)
        t3 = time.perf_counter()
        m3 = build_fresh_model(args)
        cfg3 = EPCTrainConfig(
            epochs=args.epochs,
            probes_per_step=args.probes,
            bridge_lr=1e-4,
            decoder_lr=1.5e-5,
            epc_lr=2e-4,
            backbone_lr=2e-5,
            density_weight=5.0,
            delta_density_weight=12.0,
            dos_weight=0.2,
            seed=args.seed,
            select_metric=args.select_metric,
        )
        ckpt3 = out_dir / "arm3_pxd_epc_full.pt"
        tr3 = AsymmetricEPCTrainer(model=m3, samples=samples, config=cfg3)
        hist3 = tr3.fit(save_path=ckpt3)
        res3 = _finalize_arm(m3, ckpt3, hist3, t3)
        res3["active_train_ids"] = list(tr3.train_ids)
        results["3_pxd_epc_full"] = res3
        (out_dir / "res_arm3.json").write_text(
            json.dumps(res3, indent=2, allow_nan=False), encoding="utf-8"
        )
        print(
            "Arm 3 (`pxd_epc_full`) summary:",
            json.dumps({k: v for k, v in res3.items() if k != "epoch_history"}, indent=2, allow_nan=False),
            flush=True,
        )

    out_json = (
        out_dir / "ablation_results.json"
        if len(selected_arms) > 1
        else out_dir / f"ablation_arm_{'_'.join(map(str, sorted(selected_arms)))}.json"
    )
    out_json.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSELECTED ARMS {sorted(selected_arms)} COMPLETE in {time.perf_counter() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
