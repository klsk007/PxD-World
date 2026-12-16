"""Plan A: Asymmetric Mixed Supervision (Arm 3: E/F/stress + sparse paired CHGCAR + DOS) + PxD-SADL.

Trains and evaluates full closed-loop PxD-EPC on the 117-frame megabar hydride VASP dataset
(45 CHGCAR+OUTCAR+DOSCAR train frames + 36 force/stress-only rattle frames; 36 held-out val frames)
comparing:
  - `arm3_ctrl`     : Full Arm 3 baseline (`sadl_weight = 0.0`)
  - `arm3_sadl0025` : Full Arm 3 + adaptive PxD-SADL (`sadl_weight = 0.0025`, ~3% task-loss ratio)
  - `arm3_sadl002_cal`: Full Arm 3 + step-0 calibrated PxD-SADL (`sadl_weight = 0.02 --calibrate-step0`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_hydride_ablation import (  # noqa: E402
    build_fresh_model,
    evaluate_full_benchmark,
)
from pxd_epc.trainer import (  # noqa: E402
    AsymmetricEPCTrainer,
    EPCTrainConfig,
    load_samples_from_manifest,
    validate_samples_dataset,
)


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _calibrate_trainer_step0(trainer: AsymmetricEPCTrainer) -> dict[str, float]:
    """Calibrate SADL demand caps to initial pretrained supply on the train split."""
    assert trainer.sadl is not None
    train_diag = trainer.diagnose_supply_demand("train")
    caps: dict[str, float] = {}
    if train_diag["invariant"]:
        cap_inv = min(train_diag["invariant"]["k_exc"], train_diag["invariant"]["k_tr"])
        trainer.sadl._caps[True] = float(cap_inv)
        caps["invariant_cap"] = float(cap_inv)
    if train_diag["polar"]:
        cap_pol = min(train_diag["polar"]["k_exc"], train_diag["polar"]["k_tr"])
        trainer.sadl._caps[False] = float(cap_pol)
        caps["polar_cap"] = float(cap_pol)
    return caps


def main() -> None:
    ap = argparse.ArgumentParser(description="Arm 3 (Asymmetric Full EPC) + PxD-SADL Training & Benchmark")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--eqv3", default=None)
    ap.add_argument("--pxd-weights", default=None)
    ap.add_argument("--eden-yaml", default=None)
    ap.add_argument("--eqv3-mode", choices=["frozen", "top_blocks", "full"], default="top_blocks")
    ap.add_argument("--unfreeze-top-k", type=int, default=1)
    ap.add_argument("--flow-steps", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--probes", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--density-weight", type=float, default=5.0)
    ap.add_argument("--delta-density-weight", type=float, default=12.0)
    ap.add_argument("--dos-weight", type=float, default=0.2)
    ap.add_argument("--sadl-weight", type=float, default=0.0)
    ap.add_argument("--sadl-gamma", type=float, default=9.0)
    ap.add_argument("--sadl-ridge", type=float, default=1e-3)
    ap.add_argument("--sadl-demand", type=float, default=None)
    ap.add_argument("--sadl-buffer-frames", type=int, default=8)
    ap.add_argument("--calibrate-step0", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"=== Plan A (Arm 3 Full Asymmetric EPC + PxD-SADL): {args.arm_name} | "
        f"sadl_weight={args.sadl_weight} | calibrate_step0={args.calibrate_step0} | "
        f"rho_w={args.density_weight} | drho_w={args.delta_density_weight} | "
        f"epochs={args.epochs} | seed={args.seed} ===",
        flush=True,
    )

    samples = load_samples_from_manifest(args.manifest)
    validate_samples_dataset(samples)

    model = build_fresh_model(args)
    cfg = EPCTrainConfig(
        epochs=args.epochs,
        probes_per_step=args.probes,
        bridge_lr=1e-4,
        decoder_lr=1.5e-5,
        epc_lr=2e-4,
        backbone_lr=2e-5,
        density_weight=args.density_weight,
        delta_density_weight=args.delta_density_weight,
        dos_weight=args.dos_weight,
        sadl_weight=args.sadl_weight,
        sadl_gamma=args.sadl_gamma,
        sadl_ridge=args.sadl_ridge,
        sadl_demand=args.sadl_demand,
        sadl_buffer_frames=args.sadl_buffer_frames,
        seed=args.seed,
        select_metric="joint",
    )
    trainer = AsymmetricEPCTrainer(model=model, samples=samples, config=cfg)

    calibration_caps: dict[str, float] = {}
    if args.calibrate_step0 and args.sadl_weight > 0.0:
        calibration_caps = _calibrate_trainer_step0(trainer)
        print(f"Step-0 SADL calibration caps: {calibration_caps}", flush=True)

    ep0_val = trainer.evaluate_validation()
    ep0_diag = trainer.diagnose_supply_demand("val")
    print(
        f"  [Epoch 00/{args.epochs:02d}] val_F={1000.0 * ep0_val.get('val_force_mae', 0.0):.2f} meV/A | "
        f"val_rho={ep0_val.get('val_density_pct', 0.0):.3f}% | "
        f"pol_k_exc={ep0_diag['polar'].get('k_exc', 0.0):.4f} | "
        f"pol_k_tr={ep0_diag['polar'].get('k_tr', 0.0):.4f} | "
        f"pol_erank={ep0_diag['polar'].get('erank', 0.0):.3f} | "
        f"inv_erank={ep0_diag['invariant'].get('erank', 0.0):.3f}",
        flush=True,
    )

    best_force_ckpt = out_dir / f"{args.arm_name}_best_force.pt"
    best_joint_ckpt = out_dir / f"{args.arm_name}_best_joint.pt"
    final_ckpt = out_dir / f"{args.arm_name}_final.pt"

    history: list[dict[str, object]] = [
        dict(epoch=0, val_metrics=ep0_val, sadl_val_diag=ep0_diag)
    ]
    best_force_score = float("inf")
    best_joint_score = float("inf")
    best_force_ep = 0
    best_joint_ep = 0

    for ep in range(1, cfg.epochs + 1):
        trainer.refresh_reference_cache()
        order = trainer.shuffle_rng.permutation(len(trainer.train_ids)).tolist()
        ep_stats: dict[str, list[float]] = {}
        half = max(1, len(order) // 2)
        for step_i, idx in enumerate(order):
            if step_i == half:
                trainer.refresh_reference_cache()
            m = trainer.step_sample(trainer.train_ids[idx])
            for k, v in m.items():
                ep_stats.setdefault(k, []).append(v)

        summary = {k: float(np.mean(v)) for k, v in ep_stats.items()}
        val_metrics = trainer.evaluate_validation()
        val_diag = trainer.diagnose_supply_demand("val")

        vf_mev = 1000.0 * val_metrics.get("val_force_mae", 0.0)
        vr_pct = val_metrics.get("val_density_pct", 0.0)
        joint_score = vf_mev + 4.0 * vr_pct

        print(
            f"  [Epoch {ep:02d}/{cfg.epochs:02d}] loss={summary['loss']:.4f} | "
            f"sadl={summary.get('sadl_loss', 0.0):.4f} | "
            f"val_F={vf_mev:.2f} meV/A | val_rho={vr_pct:.3f}% | joint={joint_score:.2f} | "
            f"pol_k_exc={val_diag['polar'].get('k_exc', 0.0):.4f} | "
            f"pol_k_tr={val_diag['polar'].get('k_tr', 0.0):.4f} | "
            f"pol_erank={val_diag['polar'].get('erank', 0.0):.3f} | "
            f"inv_erank={val_diag['invariant'].get('erank', 0.0):.3f}",
            flush=True,
        )

        history.append(
            dict(
                epoch=ep,
                train_metrics=summary,
                val_metrics=val_metrics,
                sadl_val_diag=val_diag,
            )
        )

        if vf_mev <= best_force_score:
            best_force_score = vf_mev
            best_force_ep = ep
            model.save_checkpoint(best_force_ckpt, extra=dict(epoch=ep, metrics=val_metrics))

        if joint_score <= best_joint_score:
            best_joint_score = joint_score
            best_joint_ep = ep
            model.save_checkpoint(best_joint_ckpt, extra=dict(epoch=ep, metrics=val_metrics))

    model.save_checkpoint(final_ckpt, extra=dict(epoch=cfg.epochs, metrics=history[-1]["val_metrics"]))

    eval_cache: dict[int, dict[str, object]] = {}

    print(f"\nEvaluating final epoch ({cfg.epochs}) full benchmark...", flush=True)
    eval_cache[cfg.epochs] = evaluate_full_benchmark(model, samples, eval_split="val")
    final_eval = eval_cache[cfg.epochs]

    if best_joint_ep in eval_cache:
        best_joint_eval = eval_cache[best_joint_ep]
    else:
        print(f"Evaluating best-joint checkpoint (epoch {best_joint_ep}) full benchmark...", flush=True)
        model.load_epc_checkpoint(best_joint_ckpt)
        eval_cache[best_joint_ep] = evaluate_full_benchmark(model, samples, eval_split="val")
        best_joint_eval = eval_cache[best_joint_ep]

    if best_force_ep in eval_cache:
        best_force_eval = eval_cache[best_force_ep]
    else:
        print(f"Evaluating best-force checkpoint (epoch {best_force_ep}) full benchmark...", flush=True)
        model.load_epc_checkpoint(best_force_ckpt)
        eval_cache[best_force_ep] = evaluate_full_benchmark(model, samples, eval_split="val")
        best_force_eval = eval_cache[best_force_ep]

    result = dict(
        arm_name=args.arm_name,
        config=dict(
            sadl_weight=args.sadl_weight,
            sadl_gamma=args.sadl_gamma,
            sadl_ridge=args.sadl_ridge,
            sadl_demand=args.sadl_demand,
            sadl_buffer_frames=args.sadl_buffer_frames,
            calibrate_step0=args.calibrate_step0,
            calibration_caps=calibration_caps,
            density_weight=args.density_weight,
            delta_density_weight=args.delta_density_weight,
            dos_weight=args.dos_weight,
            epochs=args.epochs,
            seed=args.seed,
        ),
        best_force_epoch=best_force_ep,
        best_joint_epoch=best_joint_ep,
        best_force_checkpoint_sha256=_sha256(best_force_ckpt),
        best_joint_checkpoint_sha256=_sha256(best_joint_ckpt),
        final_checkpoint_sha256=_sha256(final_ckpt),
        wall_sec=round(time.perf_counter() - t0, 1),
        best_force_eval=best_force_eval,
        best_joint_eval=best_joint_eval,
        final_epoch_eval=final_eval,
        epoch_history=history,
    )
    out_json = out_dir / f"res_{args.arm_name}.json"
    out_json.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nDONE {args.arm_name} in {result['wall_sec']}s -> {out_json}", flush=True)
    print(
        f"SUMMARY [{args.arm_name}] "
        f"best_joint(ep {best_joint_ep}): F={best_joint_eval['force_mae_meV_A']:.2f} meV/A, "
        f"dF={best_joint_eval['delta_force_mae_meV_A']:.2f} meV/A, "
        f"S={best_joint_eval['stress_mae_GPa']:.3f} GPa, "
        f"E={best_joint_eval['energy_mae_meV_atom']:.2f} meV/at, "
        f"E_rho={best_joint_eval['E_rho_pct']:.3f}%, E_dNe={best_joint_eval['E_delta_Ne_pct']:.3f}% | "
        f"best_force(ep {best_force_ep}): F={best_force_eval['force_mae_meV_A']:.2f} meV/A, "
        f"E_rho={best_force_eval['E_rho_pct']:.3f}% | "
        f"final(ep {args.epochs}): F={final_eval['force_mae_meV_A']:.2f} meV/A, "
        f"E_rho={final_eval['E_rho_pct']:.3f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
