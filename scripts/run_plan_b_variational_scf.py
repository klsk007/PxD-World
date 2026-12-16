"""Train PxD-SCF-v1 on the 117-frame Arm 3 hydride manifest.

Example
    python scripts/run_plan_b_variational_scf.py --manifest hydrides.json --out-dir runs/plan_b

Validation uses the trainer's fixed probe sample for selection. Each distinct
selected checkpoint is then evaluated twice on the complete validation grids,
changing only the number of allowed electronic relaxation steps.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from run_hydride_ablation import _sha256, build_fresh_model, evaluate_full_benchmark
from pxd_epc import PxDSCFModel, VariationalSCFConfig
from pxd_epc.trainer import AsymmetricEPCTrainer, EPCTrainConfig, HydrideSample, load_samples_from_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out-dir", required=True, help="Use a separate directory for each training run")
    parser.add_argument("--arm-name", default="plan_b")
    parser.add_argument("--eqv3")
    parser.add_argument("--pxd-weights")
    parser.add_argument("--eden-yaml")
    parser.add_argument("--eqv3-mode", choices=["frozen", "top_blocks", "full"], default="top_blocks")
    parser.add_argument("--unfreeze-top-k", type=int, default=1)
    parser.add_argument("--flow-steps", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=8, help="Use zero to benchmark initialization")
    parser.add_argument("--probes", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--density-weight", type=float, default=5.0)
    parser.add_argument("--delta-density-weight", type=float, default=12.0)
    parser.add_argument("--dos-weight", type=float, default=0.2)
    parser.add_argument("--sadl-weight", type=float, default=0.0025)
    parser.add_argument("--sadl-gamma", type=float, default=9.0)
    parser.add_argument("--sadl-ridge", type=float, default=1e-3)
    parser.add_argument("--sadl-demand", type=float)
    parser.add_argument("--sadl-buffer-frames", type=int, default=8)
    parser.add_argument("--calibrate-step0", action="store_true")
    defaults = VariationalSCFConfig()
    parser.add_argument("--eta-min", type=float, default=defaults.eta_min)
    parser.add_argument("--drive-init-scale", type=float, default=defaults.drive_init_scale)
    parser.add_argument("--scf-hidden-dim", type=int, default=defaults.hidden_dim)
    parser.add_argument(
        "--scf-max-iters",
        "--max-scf-iters",
        type=int,
        default=defaults.max_scf_iters,
        help="SCF iteration cap for training. The frozen comparison always uses zero.",
    )
    parser.add_argument("--scf-tol", type=float, help="SCF gradient RMS tolerance (default 1e-7 in FP32)")
    parser.add_argument("--pcg-max-iters", type=int, default=defaults.max_pcg_iters)
    parser.add_argument("--pcg-tol", type=float, help="Sternheimer PCG relative residual tolerance")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 0 or args.probes < 1 or args.scf_max_iters < 1:
        parser.error("Use nonnegative epochs, positive probes and a positive SCF iteration cap.")
    return args


def _calibrate(trainer: AsymmetricEPCTrainer) -> dict[str, float]:
    """Follow Arm 3's initial train-split calibration, keeping validation out of the caps."""
    caps = {}
    if trainer.sadl is not None:
        for branch, stats in trainer.diagnose_supply_demand("train").items():
            if stats:
                caps[branch] = min(stats["k_exc"], stats["k_tr"])
                trainer.sadl._caps[branch == "invariant"] = caps[branch]
    return caps


def _train_epoch(trainer: AsymmetricEPCTrainer) -> dict[str, float]:
    trainer.refresh_reference_cache()
    metrics = {}
    for index in trainer.shuffle_rng.permutation(len(trainer.train_ids)):
        for key, value in trainer.step_sample(trainer.train_ids[index]).items():
            metrics.setdefault(key, []).append(value)
    return {k: float(np.mean(values)) for k, values in metrics.items()}


def _benchmark_pair(model: PxDSCFModel, samples: list[HydrideSample]) -> dict:
    """Run both arms with identical learned parameters and identical paired references."""
    cfg = model.scf_layer.config
    cap = cfg.max_scf_iters
    converged = evaluate_full_benchmark(model, samples, eval_split="val")
    try:
        cfg.max_scf_iters = 0
        frozen = evaluate_full_benchmark(model, samples, eval_split="val")
    finally:
        cfg.max_scf_iters = cap
    changes = {
        key: value - frozen[key]
        for key, value in converged.items()
        if isinstance(value, float) and frozen[key] is not None
    }
    return dict(
        converged=dict(scf_max_iters=cap, **converged),
        frozen_trial=dict(scf_max_iters=0, **frozen),
        converged_minus_frozen=changes,
    )


def _format(value: float | None, unit: str = "") -> str:
    return "n/a" if value is None else f"{value:.5f}{unit}"


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    samples = load_samples_from_manifest(args.manifest)
    scf = VariationalSCFConfig(
        eta_min=args.eta_min,
        drive_init_scale=args.drive_init_scale,
        max_scf_iters=args.scf_max_iters,
        scf_tol=args.scf_tol,
        hidden_dim=args.scf_hidden_dim,
        max_pcg_iters=args.pcg_max_iters,
        pcg_tol=args.pcg_tol,
        # Also enforce convergence for reference structures used by paired metrics.
        require_convergence=True,
    )
    model = PxDSCFModel(build_fresh_model(args), scf_config=scf)
    cfg = EPCTrainConfig(
        epochs=args.epochs,
        probes_per_step=args.probes,
        seed=args.seed,
        select_metric="joint",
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
    )
    trainer = AsymmetricEPCTrainer(model, samples, cfg)
    if not any(s.split == "val" and s.forces is not None for s in samples):
        raise ValueError("Selecting best_force.pt requires validation force labels.")
    print(
        f"PxD-SCF-v1 {args.arm_name} | train={len(trainer.train_ids)} val={len(trainer.val_ids)} "
        f"SADL={cfg.sadl_weight} SCF cap={scf.max_scf_iters}",
        flush=True,
    )
    history, selected, benchmarks = [], {}, {}
    report = dict(
        arguments=vars(args),
        manifest_sha256=_sha256(Path(args.manifest)),
        train_config=asdict(cfg),
        scf_config=asdict(scf),
        calibration_caps=_calibrate(trainer) if args.calibrate_step0 else {},
        epoch_history=history,
        selected_epochs=selected,
        benchmarks=benchmarks,
    )
    report_path = out / "results.json"

    def write_report():
        report["wall_sec"] = round(time.perf_counter() - start, 1)
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    best = {"best_force": math.inf, "best_joint": math.inf}
    for epoch in range(cfg.epochs + 1):
        train = _train_epoch(trainer) if epoch else {}
        val = trainer.evaluate_validation()
        diag = trainer.diagnose_supply_demand("val")
        polar = diag["polar"]
        force = 1000 * val["val_force_mae"]
        rho = val.get("val_density_pct")
        joint = force + 4 * rho if rho is not None else force
        history.append(
            dict(epoch=epoch, train_metrics=train, val_metrics=val, sadl_val_diag=diag, joint_score=joint)
        )
        print(
            f"[Epoch {epoch:02d}/{cfg.epochs:02d}] loss={_format(train.get('loss'))} "
            f"val_F={force:.3f} meV/A val_rho={_format(rho, '%')} "
            f"scf_iters={val['val_scf_iters']:.2f} scf_residual={val['val_scf_res']:.3e} "
            f"scf_eV={val['val_scf_eV']:.3e} scf_converged={val['val_scf_converged']:.3f} "
            f"pol_erank={_format(polar.get('erank'))} pol_k_exc={_format(polar.get('k_exc'))} "
            f"pol_k_tr={_format(polar.get('k_tr'))}",
            flush=True,
        )
        if not all(math.isfinite(v) for v in (*train.values(), *val.values(), joint)):
            raise RuntimeError(f"Nonfinite training or validation metric at epoch {epoch}.")
        if epoch or cfg.epochs == 0:
            extra = dict(epoch=epoch, metrics=val)
            for name, score in (("best_force", force), ("best_joint", joint)):
                if score <= best[name]:
                    best[name] = score
                    selected[name] = epoch
                    model.save_checkpoint(out / f"{name}.pt", extra=extra)
            if epoch == cfg.epochs:
                selected["final"] = epoch
                model.save_checkpoint(out / "final.pt", extra=extra)
        write_report()
    report["checkpoint_sha256"] = {name: _sha256(out / f"{name}.pt") for name in selected}
    write_report()

    # Release AdamW optimizer states (~6-8 GiB) before decompose_forces=True full-grid benchmark
    del trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    by_epoch = {}
    for name in ("final", "best_joint", "best_force"):
        epoch = selected[name]
        if epoch not in by_epoch:
            print(f"Full-grid validation for {name} (epoch {epoch})", flush=True)
            if name != "final":
                model.load_epc_checkpoint(out / f"{name}.pt")
            by_epoch[epoch] = _benchmark_pair(model, samples)
        benchmarks[name] = by_epoch[epoch]
        for arm in ("converged", "frozen_trial"):
            metrics = benchmarks[name][arm]
            print(
                f"{name} {arm} | F={metrics['force_mae_meV_A']:.3f} meV/A "
                f"E_rho={_format(metrics['E_rho_pct'], '%')} "
                f"E_delta_Ne={_format(metrics['E_delta_Ne_pct'], '%')}",
                flush=True,
            )
        write_report()
    print(f"Full results in {report_path}", flush=True)


if __name__ == "__main__":
    main()
