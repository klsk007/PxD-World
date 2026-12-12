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
import json
from pathlib import Path
import time
import numpy as np
import torch

from pxd_epc import PxDEPCConfig, PxDEPCModel, build_crystal_graph
from pxd_epc.model import EV_A3_TO_GPA
from pxd_epc.trainer import (
    AsymmetricEPCTrainer,
    EPCTrainConfig,
    HydrideSample,
    load_samples_from_manifest,
)


@torch.no_grad()
def evaluate_full_benchmark(
    model: PxDEPCModel,
    all_samples: list[HydrideSample],
) -> dict[str, object]:
    """Evaluate mechanical, electronic density (full FFT grid!), and EPC force-feedback metrics."""
    model.eval()
    by_id = {s.sample_id: s for s in all_samples}
    val_samples = [s for s in all_samples if s.split == "val"]

    f_maes, df_maes, s_maes_gpa, e_maes_mev, dos_maes = [], [], [], [], []
    rho_pcts, drho_ne_pcts, drho_rel_pcts = [], [], []
    by_sys: dict[str, dict[str, list[float]]] = {}
    epc_decomp_modes = []

    # Cache equilibrium reference predictions for paired Delta_F and full-grid Delta_rho
    ref_cache: dict[str, dict[str, object]] = {}
    for s in val_samples:
        if s.ref_id and s.ref_id in by_id and s.ref_id not in ref_cache:
            rs = by_id[s.ref_id]
            rg = build_crystal_graph(rs.atoms, cutoff=model.config.cutoff, device=model.dev)
            rout = model.forward_graph(rg, compute_forces=True, compute_stress=True)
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
                forces=rout["forces"].detach().cpu().numpy(),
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
                    f_fb = out["forces_density_feedback"].detach().cpu().numpy()
                    f_dir = out["forces_epc_direct"].detach().cpu().numpy()
                    epc_decomp_modes.append(
                        dict(
                            id=s.sample_id,
                            dft_delta_f_rms_eV_A=float(np.sqrt(np.mean(df_dft**2))),
                            density_feedback_f_rms_eV_A=float(np.sqrt(np.mean(f_fb**2))),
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
        force_mae_meV_A=float(np.mean(f_maes)) if f_maes else None,
        delta_force_mae_meV_A=float(np.mean(df_maes)) if df_maes else None,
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
    cfg = PxDEPCConfig(
        flow_steps=args.flow_steps,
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


def strip_chgcar_targets(samples: list[HydrideSample]) -> list[HydrideSample]:
    stripped = []
    for s in samples:
        sc = copy.copy(s)
        if sc.split == "train":
            sc.deform_density = None
            sc.dos_ef = None
        stripped.append(sc)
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
    ap.add_argument(
        "--arms",
        default="0,1,2,3",
        help="Comma-separated arm indices to run in this process (e.g. '1' or '0,1,2,3')",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    selected_arms = {int(x.strip()) for x in args.arms.split(",") if x.strip()}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading hydride superconductor dataset from {args.manifest}...", flush=True)
    samples = load_samples_from_manifest(args.manifest)
    print(
        f"Loaded {len(samples)} VASP structures "
        f"(train={sum(1 for s in samples if s.split=='train')}, "
        f"val={sum(1 for s in samples if s.split=='val')})",
        flush=True,
    )

    results: dict[str, object] = {}

    # Arm 0: Pretrained Zero-Shot
    t0 = time.time()
    if 0 in selected_arms:
        print("\n=== [Arm 0/3] Evaluating Zero-Shot Pretrained Model ===", flush=True)
        m0 = build_fresh_model(args)
        results["0_zero_shot"] = evaluate_full_benchmark(m0, samples)
        (out_dir / "res_arm0.json").write_text(json.dumps(results["0_zero_shot"], indent=2), encoding="utf-8")
        print("Zero-shot summary:", json.dumps(results["0_zero_shot"], indent=2), flush=True)
        del m0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Arm 1: Pure MLIP fine-tuning (EPC & ScreenedHartree frozen at 0)
    if 1 in selected_arms:
        print("\n=== [Arm 1/3] Training Pure MLIP Baseline (`eqv3_only`, EPC/Screening disabled) ===", flush=True)
        t1 = time.time()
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
        )
        tr1 = AsymmetricEPCTrainer(model=m1, samples=strip_chgcar_targets(samples), config=cfg1)
        hist1 = tr1.fit(save_path=out_dir / "arm1_eqv3_only.pt")
        m1.load_epc_checkpoint(out_dir / "arm1_eqv3_only.pt")
        res1 = evaluate_full_benchmark(m1, samples)
        res1["wall_sec"] = round(time.time() - t1, 1)
        res1["final_train_loss"] = hist1[-1]["loss"]
        results["1_eqv3_only"] = res1
        (out_dir / "res_arm1.json").write_text(json.dumps(res1, indent=2), encoding="utf-8")
        print("Arm 1 (`eqv3_only`) summary:", json.dumps(res1, indent=2), flush=True)
        del m1, tr1
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Arm 2: Matched-capacity PxD-EPC WITHOUT CHGCAR density supervision
    if 2 in selected_arms:
        print("\n=== [Arm 2/3] Training Matched-Capacity Control (`epc_no_chgcar`) ===", flush=True)
        t2 = time.time()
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
            dos_weight=0.0,
        )
        tr2 = AsymmetricEPCTrainer(model=m2, samples=strip_chgcar_targets(samples), config=cfg2)
        hist2 = tr2.fit(save_path=out_dir / "arm2_epc_no_chgcar.pt")
        m2.load_epc_checkpoint(out_dir / "arm2_epc_no_chgcar.pt")
        res2 = evaluate_full_benchmark(m2, samples)
        res2["wall_sec"] = round(time.time() - t2, 1)
        res2["final_train_loss"] = hist2[-1]["loss"]
        results["2_epc_no_chgcar"] = res2
        (out_dir / "res_arm2.json").write_text(json.dumps(res2, indent=2), encoding="utf-8")
        print("Arm 2 (`epc_no_chgcar`) summary:", json.dumps(res2, indent=2), flush=True)
        del m2, tr2
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Arm 3: Full Closed-Loop PxD-EPC (Joint E/F/stress + CHGCAR rho & Delta_rho + N(E_F))
    if 3 in selected_arms:
        print("\n=== [Arm 3/3] Training Full Closed-Loop `PxD-EPC` (`pxd_epc_full`) ===", flush=True)
        t3 = time.time()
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
        )
        tr3 = AsymmetricEPCTrainer(model=m3, samples=samples, config=cfg3)
        hist3 = tr3.fit(save_path=out_dir / "arm3_pxd_epc_full.pt")
        m3.load_epc_checkpoint(out_dir / "arm3_pxd_epc_full.pt")
        res3 = evaluate_full_benchmark(m3, samples)
        res3["wall_sec"] = round(time.time() - t3, 1)
        res3["final_train_loss"] = hist3[-1]["loss"]
        results["3_pxd_epc_full"] = res3
        (out_dir / "res_arm3.json").write_text(json.dumps(res3, indent=2), encoding="utf-8")
        print("Arm 3 (`pxd_epc_full`) summary:", json.dumps(res3, indent=2), flush=True)

    out_json = (
        out_dir / "ablation_results.json"
        if len(selected_arms) > 1
        else out_dir / f"ablation_arm_{'_'.join(map(str, sorted(selected_arms)))}.json"
    )
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSELECTED ARMS {sorted(selected_arms)} COMPLETE in {time.time() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
