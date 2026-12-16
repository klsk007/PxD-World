"""Train and evaluate PxD-SCF-Field-v1 with a frozen PxD-EPC trunk.

Use --base-ckpt EPC --stage all --output-dir RUN for training. Resume from
selected weights with --base-ckpt RUN/stage2_best.pt --stage 3, or score a
saved model with --stage eval --evaluate test. Only explicit test requests
read held-out force archives. Use --cache-dir to reuse frozen trial tensors.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]
import train_dielectric_response as baseline
from _variational_nims import load_nims, harmonic_diagnostics
from pxd_epc import DifferentiableCrystalGraph, PxDSCFModel, VariationalSCFConfig
from pxd_epc.trainer import AsymmetricEPCTrainer, EPCTrainConfig, paired_reference_eval

ZERO_FIELD = {
    "site_net",
    "factor",
    "anharmonic",
    "edge_net",
    "bond",
    "drive_site",
    "drive_edge",
    "w_q",
    "w_p",
}


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-ckpt", required=True, type=Path)
    parser.add_argument("--eqv3-checkpoint", type=Path)
    parser.add_argument("--eden-yaml-path", type=Path)
    parser.add_argument("--manifest", type=Path, default=baseline.DATABASE / "manifest_dielectric.json")
    parser.add_argument(
        "--output-dir", "--output", type=Path, default=Path("runs/variational_dielectric")
    )
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("saved", "float64"), default="saved")
    # Leave omitted options unset until we know the checkpoint's precision and solver settings.
    parser.add_argument("--scf-max-iters", type=int, help="SCF iteration limit (default 60)")
    parser.add_argument("--scf-tol", type=float, help="SCF RMS tolerance (FP32 2e-6, FP64 1e-11)")
    parser.add_argument("--pcg-max-iters", type=int, help="PCG iteration limit (default 120)")
    parser.add_argument("--pcg-tol", type=float, help="PCG relative tolerance (FP32 2e-6, FP64 1e-12)")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--split", choices=("split", "transfer_split"), default="split")
    parser.add_argument("--fold", "--matbench-fold", type=int, choices=range(5))
    parser.add_argument("--limit", type=int, help="Maximum parent groups per split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage", choices=("all", "1", "2", "3", "eval"))
    parser.add_argument("--skip-stage1", action="store_true")
    parser.add_argument(
        "--evaluate",
        choices=("train", "val", "test"),
        help="Evaluate a checkpoint, or score after explicitly requested stages",
    )
    parser.add_argument("--run-test-at-end", action="store_true")
    parser.add_argument("--eps-loss", choices=("relative", "log"), default="relative")
    parser.add_argument("--delta", type=float, default=1.0)
    parser.add_argument("--unknown-weight", type=float, default=1.0)
    parser.add_argument("--u-weight", type=float, default=1.0)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--nims-disps-per-compound", type=int, default=8)
    parser.add_argument(
        "--two-pass-paired-atoms",
        type=int,
        default=EPCTrainConfig.two_pass_paired_atoms,
        help="Minimum NIMS supercell size for two-pass training in stages I and III (0 disables).",
    )
    parser.add_argument("--stage1-epochs", type=int, default=6)
    parser.add_argument("--stage1-force-weight", type=float, default=50.0)
    parser.add_argument("--stage1-delta-force-weight", type=float, default=100.0)
    parser.add_argument("--sadl-weight", type=float, default=2e-3)
    parser.add_argument("--stage1-lr", type=float, default=3e-4)
    parser.add_argument("--stage2a-epochs", type=int, default=10)
    parser.add_argument("--stage2a-lr", type=float, default=3e-3)
    parser.add_argument("--stage2b-cached-epochs", type=int, default=35)
    parser.add_argument("--stage2b-live-epochs", type=int, default=5)
    parser.add_argument("--stage2-lr", type=float, default=2e-3)
    parser.add_argument("--scf-anchor-weight", type=float, default=0.05)
    parser.add_argument("--eps-bg-reg", type=float, default=1e-4)
    parser.add_argument("--stage3-epochs", type=int, default=5)
    parser.add_argument("--stage3-lr", type=float, default=5e-4)
    parser.add_argument("--stage3-force-weight", type=float, default=100.0)
    parser.add_argument("--stage3-force-val-weight", type=float, default=1.0)
    parser.add_argument(
        "--tol-k",
        type=float,
        default=1e-6,
        help="Modal resolution in eV/(amu Å²). Set from measured uncertainty.",
    )
    parser.add_argument("--eta", type=float, default=1.5)
    parser.add_argument("--g-cut", type=float, default=4.5)
    args = parser.parse_args(argv)
    args.stage = args.stage or ("eval" if args.evaluate else "all")
    if args.skip_stage1 and args.stage == "1":
        parser.error("Cannot both select and skip stage 1")
    if args.run_test_at_end:
        if args.evaluate not in (None, "test"):
            parser.error("--run-test-at-end conflicts with --evaluate train/val")
        args.evaluate = "test"
    if args.stage == "eval" and not args.evaluate:
        args.evaluate = "val"
    outputs = set()
    if args.stage in ("1", "all") and not args.skip_stage1:
        outputs.update(("stage1_curvature.pt", "stage1.metrics.json"))
    if args.stage in ("2", "all"):
        outputs.update(("stage2_best.pt", "stage2.metrics.json"))
    if args.stage in ("3", "all"):
        outputs.update(("stage3_best.pt", "stage3_best_dielectric.pt", "stage3.metrics.json"))
    if args.evaluate:
        outputs.add(f"final.{args.evaluate}.json")
    inputs = {
        p.resolve()
        for p in (args.base_ckpt, args.eqv3_checkpoint, args.eden_yaml_path, args.manifest)
        if p
    }
    if any((args.output_dir / name).resolve() in inputs for name in outputs):
        parser.error("An output would overwrite an input. Choose a separate --output-dir.")
    for key, value in vars(args).items():
        if type(value) not in (float, int):
            continue
        positive = key.endswith("_lr") or key in {
            "delta",
            "eta",
            "u_weight",
            "unknown_weight",
            "threads",
            "limit",
            "scf_tol",
            "pcg_tol",
            "pcg_max_iters",
            "hidden",
            "nims_disps_per_compound",
            "stage1_epochs",
            "stage3_epochs",
        }
        if not 0 <= value < math.inf or (positive and value == 0):
            parser.error(f"Invalid value for --{key.replace('_', '-')}")
    return args


def _zero_field(model):
    return {k: p for k, p in model.scf_layer.named_parameters() if k.split(".")[0] in ZERO_FIELD}


def _solver_config(args, cfg, dtype, *, resume):
    fp32 = dtype == torch.float32

    def iterations(requested, saved, legacy, default):
        if requested is not None:
            return requested
        return default if not resume or (fp32 and saved == legacy) else saved

    # Preserve custom solver settings on resume. Legacy FP32 checkpoints used
    # the library's implicit tolerances and smaller iteration limits.
    args.scf_max_iters = iterations(
        args.scf_max_iters, cfg.max_scf_iters, VariationalSCFConfig.max_scf_iters, 60
    )
    args.pcg_max_iters = iterations(
        args.pcg_max_iters, cfg.max_pcg_iters, VariationalSCFConfig.max_pcg_iters, 120
    )
    args.scf_tol = args.scf_tol or cfg.scf_tol or (2e-6 if fp32 else 1e-11)
    args.pcg_tol = args.pcg_tol or cfg.pcg_tol or (2e-6 if fp32 else 1e-12)
    return replace(
        cfg,
        max_scf_iters=args.scf_max_iters,
        scf_tol=args.scf_tol,
        max_pcg_iters=args.pcg_max_iters,
        pcg_tol=args.pcg_tol,
    )


def _load(args, lineage):
    state = torch.load(args.base_ckpt, map_location="cpu", weights_only=True)
    meta = state.get("variational_training", {})
    if meta and meta["split"] != lineage:
        raise ValueError("Checkpoint split lineage mismatch. Check manifest, split and Matbench fold.")
    cfg = VariationalSCFConfig(**state.get("scf_config", {}))
    resume = "scf_config" in state
    if args.stage != "eval" or not resume:
        cfg = replace(cfg, enable_bond_dipole=True)
    if args.stage == "eval" and meta:
        args.eps_loss, args.delta = meta["eps_loss"], meta["delta"]
    del state
    model = PxDSCFModel.from_checkpoint(
        args.base_ckpt,
        eqv3_checkpoint=args.eqv3_checkpoint,
        eden_yaml_path=args.eden_yaml_path,
        scf_config=cfg,
        allow_warm_start=True,
        device=args.device,
        dtype=torch.float64 if args.dtype == "float64" else None,
    )
    # The EPC loader determines the actual dtype for --dtype saved.
    model.scf_layer.config = _solver_config(args, cfg, model._inference_dtype(), resume=resume)
    model.requires_grad_(False).eval()
    eqv3 = getattr(model.backbone, "model", None)
    if hasattr(eqv3, "gradient_checkpointing_block_list"):
        eqv3.gradient_checkpointing_block_list = [1] * len(eqv3.gradient_checkpointing_block_list)
    return model, meta


def _map_device(values, device):
    return {
        k: _map_device(v, device) if isinstance(v, dict) else v.to(device) for k, v in values.items()
    }


def _trial_cache(model, splits, args, profile, lineage, base_sha):
    """Store graph and frozen features on CPU in atomic, independently reusable shards."""
    t0 = time.perf_counter()
    model.eval()
    rows = splits["train"] + splits["val"]
    ids = [r["id"] for r in rows]
    if any(r[args.split] not in {"train", "val"} for r in rows):
        raise ValueError("Held-out sample in trial cache")
    key = dict(
        version=1,
        base_sha256=base_sha,
        **lineage,
        dtype=profile["base_dtype"],
        ids=ids,
        provenance=model.base._init_provenance,
    )
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    directory = args.cache_dir / digest if args.cache_dir else None
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
    bank = {}
    hits = 0
    for start in range(0, len(rows), 128):
        chunk = rows[start : start + 128]
        path = directory / f"{start:06}.pt" if directory else None
        if path and path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved["key"] != digest or list(saved["entries"]) != [r["id"] for r in chunk]:
                raise ValueError(f"Invalid trial cache shard {path}")
            entries = saved["entries"]
            hits += len(entries)
        else:
            entries = {}
            for row in chunk:
                graph = baseline._graph(model, baseline._atoms(row), profile)
                trial = model.build_frozen_trial_cache(graph)
                entries[row["id"]] = (vars(graph.to("cpu")), _map_device(trial, "cpu"))
            if path:
                tmp = path.with_suffix(f".tmp.{os.getpid()}")
                try:
                    torch.save(dict(key=digest, entries=entries), tmp)
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
        for rid, (graph_data, trial) in entries.items():
            bank[rid] = (DifferentiableCrystalGraph(**graph_data), trial)
        print(f"Frozen trials {len(bank)}/{len(ids)} ({hits} reused)", flush=True)
    profile.update(
        trunk_cache_seconds=time.perf_counter() - t0,
        trunk_cache_ids=ids,
        trunk_cache_entries=len(bank),
        trunk_cache_hits=hits,
        trunk_cache_key=digest,
    )
    return bank


def _response(model, row, profile, bank, *, cached=False, training=False):
    if bank is None:
        graph = baseline._graph(model, baseline._atoms(row), profile)
        return model.linear_dielectric_response(graph, create_graph=False)
    graph, trial = bank[row["id"]]
    graph = graph.to(model.dev)
    if cached:
        return model.linear_dielectric_response_cached(
            graph,
            _map_device(trial, model.dev),
            create_graph=training,
        )
    return model.linear_dielectric_response(
        graph,
        precomputed_born_trial=trial["born_trial_dipole"],
        create_graph=training,
    )


def _summary(entries, seed):
    if not entries:
        return dict(summary={}, records=[], abstain="No eligible records in this split")
    groups = {"all": baseline._summarize(entries, seed)}
    for method in sorted({e["functional"] for e in entries if "functional" in e}):
        groups[method] = baseline._summarize([e for e in entries if e["functional"] == method], seed)
    return dict(summary=groups, records=entries)


def _dielectric_eval(model, rows, args, profile, bank=None):
    model.eval()
    records = []
    for row in rows:
        pred = _response(model, row, profile, bank)
        raw, eps = pred["born_raw"], pred["eps_inf"]
        pred.update(
            asr_raw=raw.mean(0).abs().max(),
            asr_sum_raw=raw.sum(0).norm(),
            asr_sum=pred["born"].sum(0).norm(),
        )
        loss, metrics, _ = baseline._response_loss(pred, row, args)
        share = pred["eps_inf_scf"].trace() / (eps.trace() - 3).clamp_min(1e-9)
        metrics.update(loss=float(loss), eps_inf_scf_share=float(share))
        if not all(map(math.isfinite, metrics.values())):
            raise FloatingPointError(f"Nonfinite validation metric in {row['id']}")
        record = {
            key: row.get(key)
            for key in (
                "id",
                "group_id",
                "parent_id",
                "functional",
                "is_hubbard_u",
                "gap_eV",
                "masks",
                "source",
                "uncertainty",
            )
        }
        prediction = {k: pred[k].tolist() for k in ("eps_inf", "born", "eps_inf_scf", "eps_inf_bg")}
        records.append(
            dict(**record, flags=row.get("flags", []), metrics=metrics, prediction=prediction)
        )
    return _summary(records, args.seed)


def _force_target(ref, frame, like):
    if frame.ref_id != ref.sample_id or frame.split != ref.split:
        raise ValueError(f"Invalid displacement pair {frame.sample_id}")
    return like.new_tensor(frame.forces - ref.forces)


def _backward_force_pair(model, parent, frame, args, profile, trainable):
    """Accumulate both endpoint derivatives and report the pair error once."""
    ref = parent.reference
    graph_eq = baseline._graph(model, ref.atoms, profile)
    target = _force_target(ref, frame, graph_eq.pos)
    two_pass = 0 < args.two_pass_paired_atoms <= len(frame.atoms)

    def backward(disp, eq):
        err = disp - eq - target
        loss = args.stage3_force_weight * F.smooth_l1_loss(err, torch.zeros_like(err), beta=0.02)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite force loss for {frame.sample_id}")
        loss.backward(inputs=trainable)
        return err.detach()

    if two_pass:
        with paired_reference_eval(model):
            eq = model.forward_graph(graph_eq)["forces"].detach()
    else:
        eq = model.forward_graph(graph_eq)["forces"]
    disp = model.forward_graph(baseline._graph(model, frame.atoms, profile))["forces"]
    err = backward(disp, eq)
    if two_pass:
        # Drop the displaced force graph before rebuilding the equilibrium
        # graph at the same weights. Both passes differentiate the same loss.
        disp_det = disp.detach()
        del disp, eq
        backward(disp_det, model.forward_graph(graph_eq)["forces"])
    return float(err.abs().mean())


def _force_eval(model, parents, args, profile, dielectric=None):
    model.eval()

    def forces(sample):
        graph = baseline._graph(model, sample.atoms, profile)
        return model.forward_graph(graph)["forces"].detach()

    records = []
    predictions = {r["id"]: r["prediction"] for r in dielectric["records"]} if dielectric else {}
    for parent in parents:
        row = parent.row
        eq = forces(parent.reference)
        errors = []
        for frame in parent.frames:
            target = _force_target(parent.reference, frame, eq)
            errors.append(forces(frame) - eq - target)
        entry = dict(
            id=row["id"],
            group_id=row["group_id"],
            metrics={},
            source_sha256=row["source_sha256"],
            equilibrium_source=parent.equilibrium_source,
        )
        if dielectric:
            pred = {k: torch.tensor(v, dtype=torch.float64) for k, v in predictions[row["id"]].items()}
            entry.update(harmonic_diagnostics(parent, model, pred, args, profile))
        baseline._errors(entry["metrics"], "delta_force", torch.stack(errors))
        entry["displaced_frames"] = len(errors)
        records.append(entry)
    return _summary(records, args.seed)


def _optimizer(model, lr, *, warmup, joint=False):
    model.requires_grad_(False)
    model.zero_grad(set_to_none=True)
    layer = model.scf_layer
    fast = [layer.w_p_field, *layer.field_bond.parameters()]
    if not warmup:
        fast.extend(model.born_head.parameters())
        fast.extend(model.eps_bg_head.parameters())
    groups = [dict(params=fast, lr=lr)]
    if not warmup:
        groups.append(dict(params=list(_zero_field(model).values()), lr=lr if joint else 0.1 * lr))
    for group in groups:
        for p in group["params"]:
            p.requires_grad_(True)
    return torch.optim.Adam(groups)


def _weight(row, args):
    if row["is_hubbard_u"] or row["functional"] == "PBE+U":
        return args.u_weight
    if row["gap_eV"] is None or row["functional"] != "PBE":
        return args.unknown_weight
    return 1.0


def _train_epoch(model, rows, parents, bank, args, profile, optimizer, anchor, rng, *, cached):
    """One step per DFPT group, interleaved with live NIMS endpoint pairs."""
    model.train()
    if model.base.training or any(p.requires_grad for p in model.base.parameters()):
        raise RuntimeError("A frozen eval base is required")
    by_group = defaultdict(list)
    for row in rows:
        if row[args.split] != "train":
            raise ValueError(f"Refusing to train on {row['id']}")
        by_group[row["group_id"]].append(row)
    # Randomly interleave entire groups with individual force steps. Both
    # endpoints of each pair are evaluated at identical, current weights.
    steps = [(relatives, None, None) for relatives in by_group.values()]
    steps.extend((None, p, f) for p in parents for f in p.frames)
    rng.shuffle(steps)
    entries, force_entries = [], []
    zero = _zero_field(model)
    count = sum(p.numel() for p in zero.values())
    # Internal position/field leaves are used for response derivatives. Only
    # request parameter gradients here to avoid unused EqV3 geometry Hessians.
    trainable = tuple(p for group in optimizer.param_groups for p in group["params"])
    for relatives, parent, frame in steps:
        optimizer.zero_grad(set_to_none=True)
        if relatives:
            for row in relatives:
                pred = _response(model, row, profile, bank, cached=cached, training=True)
                loss, _, _ = baseline._response_loss(pred, row, args, measure=False)
                objective = loss * _weight(row, args)
                if model.eps_bg_head is not None:
                    objective = objective + args.eps_bg_reg * pred["eps_inf_bg"].square().sum()
                if not torch.isfinite(objective):
                    raise FloatingPointError(f"Nonfinite loss for {row['id']}")
                (objective / len(relatives)).backward(inputs=trainable)
                entries.append(dict(group_id=row["group_id"], metrics=dict(loss=float(loss.detach()))))
                del pred, objective, loss
        else:
            if frame.split != "train":
                raise ValueError(f"Refusing to train on {frame.sample_id}")
            mae = _backward_force_pair(model, parent, frame, args, profile, trainable)
            force_entries.append(
                dict(group_id=parent.row["group_id"], metrics=dict(delta_force_mae=mae))
            )
        if anchor is not None and args.scf_anchor_weight:
            drift = sum((p - anchor[k]).square().sum() for k, p in zero.items())
            (args.scf_anchor_weight * drift / count).backward()
        gradients = [p.grad for p in trainable if p.grad is not None]
        if not gradients or not torch.stack([g.isfinite().all() for g in gradients]).all():
            raise FloatingPointError("Missing or nonfinite gradients")
        optimizer.step()
    train = _summary(entries, args.seed)["summary"]
    if force_entries:
        train["nims"] = baseline._summarize(force_entries, args.seed)
    return train


class TrainingRun:
    def __init__(self, args):
        self.start = time.perf_counter()
        self.args = args
        self.rng = random.Random(args.seed)
        self.lineage = dict(
            manifest_sha256=baseline._sha(args.manifest),
            assignment=args.split,
            excluded_matbench_fold=args.fold,
        )
        rows = json.loads(args.manifest.read_text(encoding="utf8"))
        self.splits, self.excluded = baseline.select_records(
            rows,
            split=args.split,
            fold=args.fold,
            stage="A",
            limit=args.limit,
            seed=args.seed,
        )
        if args.stage != "eval" and not self.splits["train"]:
            raise ValueError("No eligible training records")
        self.model, self.meta = _load(args, self.lineage)
        self.selected = args.base_ckpt
        self.hashes = {"input": baseline._sha(self.selected)}
        self.base_sha = self.meta.get("base_sha256", self.hashes["input"])
        self.profile = dict(
            graph_seconds=0.0,
            graphs=0,
            device=str(self.model.dev),
            base_dtype=str(self.model._inference_dtype()),
            threads=torch.get_num_threads(),
            peak_cuda_allocated_bytes=0,
        )
        self.parents = {}
        self.bank = None
        self.anchor = None
        args.output_dir.mkdir(parents=True, exist_ok=True)

    def _nims(self, split):
        if split not in self.parents:
            if split == "test" and self.args.evaluate != "test":
                raise ValueError("Test requires explicit evaluation")
            self.parents[split] = load_nims(self.splits[split], self.args, split=split)
        return self.parents[split]

    def _report(self, stage):
        args = self.args
        cfg = self.model.scf_layer.config
        train, val = self.splits["train"], self.splits["val"]
        if stage == "1":
            train, val = ([p.row for p in self._nims(s)] for s in ("train", "val"))
        return dict(
            stage=stage,
            split=self.lineage,
            excluded=self.excluded,
            axes=baseline.AXES,
            frames=baseline.FRAMES,
            counts={k: len(v) for k, v in self.splits.items()},
            train_ids=[r["id"] for r in train],
            val_ids=[r["id"] for r in val],
            seed=args.seed,
            scf_tol=cfg.scf_tol,
            scf_max_iters=cfg.max_scf_iters,
            pcg_tol=cfg.pcg_tol,
            pcg_max_iters=cfg.max_pcg_iters,
            base_sha256=self.base_sha,
            trainer_sha256=baseline._sha(Path(__file__)),
            args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            epochs=[],
            uncertainty="500 parent-group bootstrap draws, 95% intervals",
        )

    def _write(self, report, name):
        if self.model.dev.type == "cuda":
            torch.cuda.synchronize(self.model.dev)
            self.profile["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(self.model.dev)
        self.profile["elapsed_seconds"] = time.perf_counter() - self.start
        report.update(profile=self.profile.copy(), checkpoint_sha256=self.hashes.copy())
        path = self.args.output_dir / name
        tmp = path.with_suffix(f".tmp.{os.getpid()}")
        try:
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

    def _save(self, report, filename, epoch, score):
        meta = {
            k: report[k]
            for k in ("stage", "split", "train_ids", "val_ids", "base_sha256", "seed", "trainer_sha256")
        }
        meta.update(
            selected_epoch=epoch,
            score=score,
            eps_loss=self.args.eps_loss,
            delta=self.args.delta,
            input_sha256=self.hashes["input"],
        )
        if self.anchor is not None:
            meta["scf_anchor"] = self.anchor
        path = self.args.output_dir / filename
        self.model.save_checkpoint(path, extra={"variational_training": meta})
        self.hashes[filename] = baseline._sha(path)
        return path

    def _restore(self, filename):
        self.selected = self.args.output_dir / filename
        self.model.load_epc_checkpoint(self.selected)
        self.model.requires_grad_(False).eval()
        self.model.zero_grad(set_to_none=True)

    def stage1(self):
        args, model = self.args, self.model
        report = self._report("1")
        parents = self._nims("train")
        if not parents:
            raise ValueError(
                "Stage 1 needs NIMS training parents. Increase --limit or use --skip-stage1."
            )
        samples = [s for p in parents for s in (p.reference, *p.frames)]
        trainable = tuple(_zero_field(model).values())
        for param in trainable:
            param.requires_grad_(True)
        config = EPCTrainConfig(
            epochs=args.stage1_epochs,
            epc_lr=args.stage1_lr,
            sadl_weight=args.sadl_weight,
            force_weight=args.stage1_force_weight,
            delta_force_weight=args.stage1_delta_force_weight,
            two_pass_paired_atoms=args.two_pass_paired_atoms,
            seed=args.seed,
        )
        trainer = AsymmetricEPCTrainer(model, samples, config, dtype=model._inference_dtype())
        report["train_frames"] = trainer.train_ids
        best = math.inf
        for epoch in range(1, args.stage1_epochs + 1):
            t0 = time.perf_counter()
            order = trainer.train_ids.copy()
            self.rng.shuffle(order)
            values = defaultdict(list)
            for sid in order:
                for key, value in trainer.step_sample(sid, backward_inputs=trainable).items():
                    values[key].append(value)
            train = {k: sum(v) / len(v) for k, v in values.items()}
            val = _force_eval(model, self._nims("val"), args, self.profile)
            score = val["summary"]["all"]["delta_force_mae"]["value"] if val["records"] else None
            report["epochs"].append(
                dict(epoch=epoch, train=train, val=val["summary"], seconds=time.perf_counter() - t0)
            )
            if score is not None and not math.isfinite(score):
                raise FloatingPointError("Nonfinite validation force error")
            if score is None or score < best:
                self._save(report, "stage1_curvature.pt", epoch, score)
                report.update(
                    selected_epoch=epoch,
                    val=val,
                    selection="delta_force_mae"
                    if score is not None
                    else "fixed final epoch, no NIMS validation",
                )
                best = score
            print(f"Stage 1 epoch={epoch} val_delta_force_mae={score}", flush=True)
            self._write(report, "stage1.metrics.json")
        self._restore("stage1_curvature.pt")
        return report

    def _prepare_response(self):
        if self.bank is None:
            self.bank = _trial_cache(
                self.model, self.splits, self.args, self.profile, self.lineage, self.base_sha
            )
        if self.anchor is None:
            zero = _zero_field(self.model)
            saved = self.meta.get("scf_anchor") if "stage1_curvature.pt" not in self.hashes else None
            if saved is not None and (
                saved.keys() != zero.keys()
                or any(
                    saved[k].shape != p.shape or not torch.isfinite(saved[k]).all()
                    for k, p in zero.items()
                )
            ):
                raise ValueError("Incompatible Stage I SCF anchor")
            self.anchor = {
                k: (p.detach().clone() if saved is None else saved[k].to(p)) for k, p in zero.items()
            }

    def _heads(self):
        model = self.model
        if model.born_head is None and model.eps_bg_head is None:
            model.attach_dielectric_heads(
                born=True, eps_bg=True, hidden=self.args.hidden, bond=True, tensor_product=True
            )
        elif model.born_head is None or model.eps_bg_head is None:
            # A Field-v1 checkpoint may supply just one head. Keep its weights
            # and width so both modules reload from a single shared config.
            cfg = dict(model._dielectric_config, born=True, eps_bg=True)
            if model.born_head is None:
                cfg.update(bond=True, tensor_product=True)
            existing = model._dielectric_heads()
            model.attach_dielectric_heads(**cfg)
            for name, module in existing.items():
                setattr(model, name, module)

    def _validate(self):
        return _dielectric_eval(self.model, self.splits["val"], self.args, self.profile, self.bank)

    def fit_response(self, stage):
        args, model = self.args, self.model
        joint = stage == "3"
        parents = self._nims("train") if joint else []
        if joint and not parents:
            raise ValueError("Stage 3 needs NIMS training parents. Increase --limit or use --stage 2.")
        self._prepare_response()
        report = self._report(stage)
        if joint:
            report["nims_train_ids"] = [p.row["id"] for p in parents]
            report["train_frames"] = [f.sample_id for p in parents for f in p.frames]
            self._heads()
            phases = ["3"] * args.stage3_epochs
        else:
            # Preserve trained heads on a Stage II-b restart.
            warmup = args.stage2a_epochs if model._dielectric_config is None else 0
            phases = (
                ["2a"] * warmup
                + ["2b_cached"] * args.stage2b_cached_epochs
                + ["2b_live"] * args.stage2b_live_epochs
            )
            if not phases:
                raise ValueError("No Stage II epochs requested for this checkpoint")
        initial = self._validate()
        report["initial_val"] = initial
        best_dielectric = initial["summary"]["all"]["loss"]["value"] if initial["records"] else math.inf
        best = math.inf
        filename = f"stage{stage}_best.pt"
        for epoch, phase in enumerate(phases, 1):
            t0 = time.perf_counter()
            warm = phase == "2a"
            if epoch == 1 or (not warm and phases[epoch - 2] == "2a"):
                if warm:
                    optimizer = _optimizer(model, args.stage2a_lr, warmup=True)
                    scheduler = None
                else:
                    self._heads()
                    optimizer = _optimizer(
                        model, args.stage3_lr if joint else args.stage2_lr, warmup=False, joint=joint
                    )
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                        optimizer,
                        T_max=len(phases) - epoch + 1,
                    )
            lr = optimizer.param_groups[0]["lr"]
            train = _train_epoch(
                model,
                self.splits["train"],
                parents,
                self.bank,
                args,
                self.profile,
                optimizer,
                None if warm else self.anchor,
                self.rng,
                cached=phase in {"2a", "2b_cached"},
            )
            if scheduler:
                scheduler.step()
            val = self._validate()
            nims = _force_eval(model, self._nims("val"), args, self.profile, val) if joint else None
            loss = val["summary"]["all"]["loss"]["value"] if val["records"] else None
            score = loss
            if joint and nims["records"]:
                score += (
                    args.stage3_force_val_weight * nims["summary"]["all"]["delta_force_mae"]["value"]
                )
            if score is not None and not math.isfinite(score):
                raise FloatingPointError("Nonfinite validation objective")
            result = dict(
                epoch=epoch,
                phase=phase,
                lr=lr,
                train=train,
                val=val["summary"],
                score=score,
                seconds=time.perf_counter() - t0,
            )
            if joint:
                result["nims"] = nims["summary"]
                if loss is not None and loss < best_dielectric:
                    self._save(report, "stage3_best_dielectric.pt", epoch, loss)
                    report.update(best_dielectric_epoch=epoch, best_dielectric_loss=loss)
                    best_dielectric = loss
            report["epochs"].append(result)
            # Compare complete models in II-b, and support a warmup-only run.
            eligible = not warm or phases[-1] == "2a"
            if eligible and (score is None or score < best):
                self._save(report, filename, epoch, score)
                best = score
                selection = "live dielectric loss"
                if joint and nims["records"]:
                    selection += " + stage3_force_val_weight * NIMS delta_force_mae"
                report.update(
                    selected_epoch=epoch,
                    selected_score=score,
                    val=val,
                    selection=selection if score is not None else "fixed final epoch, no validation",
                )
                if joint:
                    report["nims"] = nims
            print(
                f"Stage {phase} epoch={epoch} val_loss={loss} score={score} dt={result['seconds']:.1f}s",
                flush=True,
            )
            self._write(report, f"stage{stage}.metrics.json")
        self._restore(filename)
        return report

    def evaluate(self, split):
        report = self._report("eval")
        report["selected_checkpoint"] = str(self.selected)
        report["selected_sha256"] = baseline._sha(self.selected)
        report[split] = _dielectric_eval(self.model, self.splits[split], self.args, self.profile)
        report["nims"] = _force_eval(
            self.model, self._nims(split), self.args, self.profile, report[split]
        )
        self._write(report, f"final.{split}.json")
        return report


def main(argv=None):
    args = _arguments(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if torch.device(args.device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(args.device)
    run = TrainingRun(args)
    if args.stage in ("1", "all") and not args.skip_stage1:
        report = run.stage1()
    if args.stage in ("2", "all"):
        report = run.fit_response("2")
    if args.stage in ("3", "all"):
        report = run.fit_response("3")
    if args.evaluate:
        report = run.evaluate(args.evaluate)
    print(f"Metrics written to {args.output_dir}")
    return report


if __name__ == "__main__":
    main()
