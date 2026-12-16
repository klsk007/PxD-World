"""Frozen response fitting and matched harmonic residual diagnostics.

Train a head with --stage A --base-ckpt BASE --variant bond --output HEAD.
Fit an adapter with --stage B --base-ckpt BASE --response-ckpt HEAD
--output ADAPTER --tol-k K, providing the measured modal resolution K in
eV/(amu Å²). Use --evaluate test with a saved response only after selection.

Errors are componentwise within each crystal and weighted equally by parent
group in summaries. The 0e/1e/2e errors use orthogonal 3x3 Cartesian projections.
The losses use rotationally invariant norms. No stress targets are assumed.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

from ase import Atoms
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pxd_epc import build_crystal_graph
from pxd_epc._polar import ifc_diagnostics, long_range_forces, response_swaps
from pxd_epc._response_residual import NimsHarmonic
from pxd_epc.dielectric import (
    PxDUniResponseModel,
    matrix_log_loss,
    project_born_asr,
    relative_frobenius,
    tensor_sectors,
    validate_insulator,
)
from pxd_epc.wannier_epw import _project_force_constants

DATABASE = Path(__file__).resolve().parents[2] / "public_epc_databases" / "08_dielectric_response"
AXES = "Cartesian xyz; born[site,field,displacement]; row lattice; positions in angstrom"
FRAMES = {"nims": "primitive_cartesian", "mace_mp": "vasp_task_cartesian"}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_records(records, *, split, fold, stage, limit, seed):
    """Reject crossing groups and remove entire Matbench test components."""
    prefix = "transfer_" if split == "transfer_split" else ""
    assignments = {}
    blocked = set()
    seen = set()
    for r in records:
        g, s = r[prefix + "group_id"], r[split]
        if not g or s not in {"train", "val", "test", "quarantine"}:
            raise ValueError(f"Invalid split or group in {r['id']}")
        if s != "quarantine":
            if assignments.setdefault(g, s) != s or set(r.get(prefix + "trunk_splits", [])) - {s}:
                raise ValueError(f"Leakage across splits in group {g}")
            if r.get("axes") != AXES:
                raise ValueError(
                    "Expected field-first Born tensors in the original Cartesian frame"
                )
        if r["id"] in seen:
            raise ValueError(f"Duplicate id {r['id']}")
        seen.add(r["id"])
        if fold is not None and fold in r[prefix + "matbench_test_folds"]:
            blocked.add(g)
    excluded = Counter()
    splits = {"train": [], "val": [], "test": []}
    for r in records:
        labels = r["masks"]
        if r[split] == "quarantine":
            excluded["quarantine"] += 1
        elif r[prefix + "group_id"] in blocked:
            excluded["matbench_test_relative"] += 1
        elif r["gap_eV"] is not None and not 0.1 <= r["gap_eV"] < math.inf:
            excluded["small_or_invalid_gap"] += 1
        elif r["source"] not in FRAMES or r.get("frame") != FRAMES[r["source"]]:
            excluded["unverified_provenance"] += 1
        elif not (labels["born"] or labels["eps_inf"]):
            excluded["no_active_label"] += 1
        elif stage == "B" and not (
            r["source"] == "nims"
            and r["functional"] == "PBE"
            and labels["born"]
            and labels["eps_inf"]
        ):
            excluded["no_matched_harmonic_reference"] += 1
        else:
            splits[r[split]].append(dict(r, group_id=r[prefix + "group_id"]))
    for name, rows in splits.items():
        if limit:
            groups = sorted({r["group_id"] for r in rows})
            random.Random(seed).shuffle(groups)
            keep = set(groups[:limit])
            splits[name] = [r for r in rows if r["group_id"] in keep]
            excluded["limit"] += len(rows) - len(splits[name])
    return splits, dict(excluded)


def _errors(metrics, key, error):
    err = error.detach().double()
    metrics[key + "_mae"] = float(err.abs().mean())
    metrics[key + "_rmse"] = float(err.square().mean().sqrt())


def _tensor_errors(metrics, key, error):
    _errors(metrics, key, error)
    for name, component in zip(("0e", "1e", "2e"), tensor_sectors(error)):
        _errors(metrics, key + "_" + name, component)
    _errors(metrics, key + "_trace_over_3", error.diagonal(dim1=-2, dim2=-1).mean(-1))


def _summarize(entries, seed):
    """Equal mean over groups. RMSE is sqrt(mean of group MSEs)."""
    metrics = defaultdict(lambda: defaultdict(list))
    for entry in entries:
        for key, value in entry["metrics"].items():
            metrics[key][entry["group_id"]].append(value)
    result = {}
    for key, groups in metrics.items():
        power = 2 if key.endswith("_rmse") else 1
        values = np.array([np.mean(np.array(groups[g]) ** power) for g in sorted(groups)])
        result[key] = dict(groups=len(groups), value=float(values.mean() ** (1 / power)))
        if len(values) > 1:
            rng = np.random.default_rng(seed)
            resampled = rng.choice(values, size=(500, len(values))).mean(1) ** (1 / power)
            result[key]["bootstrap95"] = np.quantile(resampled, [0.025, 0.975]).tolist()
    return result


def _graph(model, atoms, profile):
    start = time.perf_counter()
    anchor = next(model.base.bridge.parameters())
    graph = build_crystal_graph(
        atoms, cutoff=model.base.config.cutoff, dtype=anchor.dtype, device=anchor.device
    )
    profile["graph_seconds"] += time.perf_counter() - start
    profile["graphs"] += 1
    return graph


def _atoms(row):
    return Atoms(row["symbols"], positions=row["positions"], cell=row["cell"], pbc=True)


def _cached_response(model, row, profile, cache):
    evidence = dict(provenance=row["source"], gap_eV=row["gap_eV"])
    if cache is None:
        return model.response(_graph(model, _atoms(row), profile), evidence=evidence)
    validate_insulator(**evidence)
    entry = cache.get(row["id"])
    if entry is None:
        t0 = time.perf_counter()
        graph = _graph(model, _atoms(row), profile)
        if model.geometry is not None:
            features = None
        else:
            with torch.no_grad():
                out = model.base.forward_graph(graph, compute_forces=False)
                if model.variant == "preflow":
                    info = out["flow_info"]
                    h = info["h_0"].detach()
                    coeff = model.base.decoder.coefficients(
                        h, graph.z, graph.pos, graph.edge_index, graph.deformed_geometry()[3]
                    ).detach()
                    features = dict(h_1=h, coeff=coeff, flow_info={"s_1": info["s_0"].detach()})
                else:
                    features = dict(
                        h_1=out["h_1"].detach(),
                        coeff=out["coeff"].detach(),
                        flow_info={"s_1": out["flow_info"]["s_1"].detach()},
                    )
        profile["trunk_cache_seconds"] = profile.get("trunk_cache_seconds", 0.0) + (
            time.perf_counter() - t0
        )
        profile["trunk_cache_entries"] = profile.get("trunk_cache_entries", 0) + 1
        entry = (graph, features)
        cache[row["id"]] = entry
    graph, features = entry
    if model.geometry is not None:
        return model._readout(graph, {})
    return {
        **model.born_head(graph, features, return_details=True),
        **model.eps_head(graph, features, return_details=True),
    }


def _stage_a(model, row, args, profile, training, cache=None):
    with torch.set_grad_enabled(training):
        pred = _cached_response(model, row, profile, cache)
        return _response_loss(pred, row, args)


def _response_loss(pred, row, args, *, measure=True):
    """Shared per-crystal DFPT objective. Skip metric transfers during fast training."""
    metric = {}
    if measure:
        metric.update({k: float(pred[k].detach()) for k in ("asr_raw", "asr_sum_raw", "asr_sum")})
    terms = []
    if row["masks"]["born"]:
        z = pred["born"].new_tensor(row["born"])
        if z.shape != pred["born"].shape:
            raise ValueError("site order/count does not match the Born labels")
        if measure:
            metric["label_asr_sum_raw"] = float(z.sum(0).norm())
            metric["label_asr_raw"] = float(z.mean(0).abs().max())
        error = pred["born"] - project_born_asr(z)
        # Pseudo-Huber of the Frobenius error per atom, then site mean.
        s = error.square().sum((-1, -2))
        terms.append((s / (torch.sqrt(1 + s / args.delta**2) + 1)).mean())
        if measure:
            _tensor_errors(metric, "born", error)
    if row["masks"]["eps_inf"]:
        eps = pred["eps_inf"]
        target = eps.new_tensor(row["eps_inf"])
        if target.shape != (3, 3):
            raise ValueError("expected a single 3x3 electronic tensor")
        target = (target + target.T) / 2
        objective = relative_frobenius if args.eps_loss == "relative" else matrix_log_loss
        terms.append(objective(eps, target, delta=args.delta))
        if measure:
            _tensor_errors(metric, "eps_inf", eps - target)
            _errors(metric, "n", (eps.trace() / 3).sqrt() - (target.trace() / 3).sqrt())
    return sum(terms), metric, {}


def _standing_waves(h, reference, prediction):
    """Three smallest reciprocal-axis standing waves, with both polarizations."""
    reciprocal = 2 * math.pi * torch.linalg.inv(torch.tensor(h.atoms.cell.array)).T
    positions = torch.tensor(h.atoms.positions)
    species = torch.tensor(h.atoms.numbers)
    sign = torch.where(species == species[0], 1.0, -1.0).double()
    rows = []
    for q in reciprocal:
        n = q / q.norm()
        axis = torch.eye(3, dtype=n.dtype)[n.abs().argmin()]
        t = torch.linalg.cross(n, axis)
        t = t / t.norm()
        for label, polarization in [("L", n), ("T1", t), ("T2", torch.linalg.cross(n, t))]:
            wave = ((positions @ q).cos() * sign)[:, None] * polarization
            pattern = (wave - wave.mean(0)).flatten()
            pattern = pattern / pattern.norm()
            rows.append(
                dict(
                    q_Ainv=q.tolist(),
                    polarization=label,
                    ref_eV_A2=float(pattern @ reference @ pattern),
                    pred_eV_A2=float(pattern @ prediction @ pattern),
                )
            )
    return rows


def _base_deltas(model, h, profile, meta, check_steps):
    """Evaluate both endpoints on fresh graphs, with no detached force cache."""
    if model.independent_residual:
        return torch.zeros_like(h.forces)

    def forces(u):
        atoms = h.atoms.copy()
        atoms.positions += u.numpy()
        result = model.base.forward_graph(_graph(model, atoms, profile), compute_forces=True)
        out = result["forces"].detach().double().cpu()
        if torch.cuda.is_available():
            del result
            torch.cuda.empty_cache()
        return out

    zero = forces(torch.zeros_like(h.u[0]))
    meta["max_base_force_at_reference"] = float(zero.abs().max())
    if check_steps:
        # Both additions to the frozen energy are exactly quadratic at
        # fixed reference. Any step dependence comes from this base term.
        meta["base_step_checks"] = []
        first = None
        directions = h.u / h.u.flatten(1).norm(dim=1)[:, None, None]
        for step in (0.005, 0.010, 0.015):
            plus = torch.stack([(zero - forces(step * v)) / step for v in directions])
            minus = torch.stack([(forces(-step * v) - zero) / step for v in directions])
            central = (plus + minus) / 2
            if first is None:
                first = central
            meta["base_step_checks"].append(
                dict(
                    step_A=step,
                    one_sided_max_eV_A2=float((plus - minus).abs().max()),
                    change_from_first_eV_A2=float((central - first).abs().max()),
                )
            )
    return torch.stack([forces(u) - zero for u in h.u])


def _stage_b(model, row, args, profile, training, cache=None):
    """Fit ΔF_ref - ΔF_base - F_LR at the same reference and cell.

    Use the symmetry-expanded harmonic part of the measured force differences.
    ΔF_base uses actual paired model endpoints. The residual and LR forces at
    zero displacement vanish identically. Both LR conventions are scored on
    validation to expose tensor substitution error. Only the fitted convention
    is used for validation selection.
    """
    path = args.manifest.parent.parent / row["source_path"]
    if cache is None or (row["id"], False) not in cache:
        if _sha(path) != row["source_sha256"]:
            raise ValueError(f"Changed NIMS source {path}")
    loss, metric, meta = _harmonic_cell(
        model, row, args, profile, training, path, small_cell=False, cache=cache
    )
    if not training:
        _, small, second = _harmonic_cell(
            model, row, args, profile, False, path, small_cell=True, cache=cache
        )
        meta["small_cell"] = second
        metric.update({"small_cell_" + key: value for key, value in small.items()})
        for source in ("reference", "predicted"):
            for which in ("phi_ref", "phi_pred"):
                larger = np.array(meta[source]["gamma"][which]["k"])
                smaller = np.array(second[source]["gamma"][which]["k"])
                metric[f"{source}_{which}_gamma_k_size_max"] = float(np.max(abs(larger - smaller)))
    return loss, metric, meta


def _harmonic_cell(model, row, args, profile, training, path, *, small_cell=False, cache=None):
    key = (row["id"], bool(small_cell))
    cached = None if cache is None else cache.get(key)
    if cached is None:
        h = NimsHarmonic(path, small_cell=small_cell)
        if not (
            np.allclose(h.primitive.cell.array, row["cell"])
            and np.allclose(h.primitive.positions, row["positions"])
            and h.primitive.get_chemical_symbols() == row["symbols"]
            and np.allclose(h.born.numpy(), row["born"])
            and np.allclose(h.eps_inf.numpy(), row["eps_inf"])
        ):
            raise ValueError("Mismatched primitive, NAC labels, or site order")
        meta_static = dict(
            sites=len(h.atoms),
            displacements=len(h.u),
            max_force_drift=float(h.forces.mean(1).abs().max()),
        )
        raw_ref = h.raw_ifc()
        reference = _project_force_constants(raw_ref)
        ref_delta = -(h.u.flatten(1) @ reference.T).reshape_as(h.u)
        base = _base_deltas(model, h, profile, meta_static, args.check_steps and not training)
        graph = _graph(model, h.atoms, profile)
        z_ref = project_born_asr(h.born)
        eps_ref = (h.eps_inf + h.eps_inf.T) / 2
        tensors = {"reference": (z_ref[h.s2p], eps_ref)}
        z_pred = eps_pred = None
        rep_metrics = {}
        if args.lr_tensors == "predicted" or not training:
            with torch.no_grad():
                sc = model.response(graph)
                tensors["predicted"] = (sc["born"].detach(), sc["eps_inf"].detach())
                if not training:
                    pred = model.response(_graph(model, h.primitive, profile))
                    z_pred, eps_pred = pred["born"].detach().cpu(), pred["eps_inf"].detach().cpu()
                    rep_metrics["replication_born_max"] = float(
                        (sc["born"].detach().cpu() - z_pred[h.s2p]).abs().max()
                    )
                    rep_metrics["replication_eps_max"] = float(
                        (sc["eps_inf"].detach().cpu() - eps_pred).abs().max()
                    )
        eq = graph.to(dtype=torch.float64)
        eq.pos = torch.tensor(h.atoms.positions, device=eq.pos.device)
        eq.cell = torch.tensor(h.atoms.cell.array, device=eq.pos.device)
        lr_map = {}
        for source, (born, eps) in tensors.items():
            if training and source != args.lr_tensors:
                continue
            z = born.to(eq.pos)
            lr_map[source] = torch.stack(
                [
                    long_range_forces(
                        step, eq.pos, eq.cell, z, eps.to(eq.pos), eta=model.eta, g_cut=model.g_cut
                    )
                    for step in h.u.to(eq.pos)
                ]
            )
        cached = dict(
            h=h,
            meta_static=meta_static,
            raw_ref=raw_ref,
            reference=reference,
            ref_delta=ref_delta,
            base=base,
            z_ref=z_ref,
            eps_ref=eps_ref,
            z_pred=z_pred,
            eps_pred=eps_pred,
            rep_metrics=rep_metrics,
            eq=eq,
            lr_map=lr_map,
        )
        if cache is not None:
            cache[key] = cached
    h = cached["h"]
    raw_ref = cached["raw_ref"]
    reference = cached["reference"]
    ref_delta = cached["ref_delta"]
    base = cached["base"]
    z_ref, eps_ref = cached["z_ref"], cached["eps_ref"]
    z_pred, eps_pred = cached["z_pred"], cached["eps_pred"]
    eq = cached["eq"]
    lr_map = cached["lr_map"]
    metric = dict(cached["rep_metrics"])
    meta = dict(cached["meta_static"])
    _errors(metric, "finite_step_minus_harmonic_eV_A", h.forces - ref_delta)
    _errors(metric, "base_delta_eV_A", base - ref_delta)
    u = h.u.to(eq.pos).requires_grad_(True)
    energy = sum(model.residual(eq, step) for step in u.unbind())
    fit = -torch.autograd.grad(energy, u, create_graph=training)[0]
    loss = None
    for source, lr in lr_map.items():
        if training and source != args.lr_tensors:
            continue
        target = (ref_delta - base).to(eq.pos) - lr
        err = fit - target
        if source == args.lr_tensors:
            loss = err.square().sum((1, 2)).mean()
        _errors(metric, source + "_target_residual_eV_A", target)
        _errors(metric, source + "_force_eV_A", err)
        if training:
            continue
        total = base + (lr + fit.detach()).cpu()
        raw_pred = h.raw_ifc(total)
        prediction = _project_force_constants(raw_pred)
        _errors(metric, source + "_ifc_eV_A2", prediction - reference)
        waves = _standing_waves(h, reference, prediction)
        for polarization in ("L", "T"):
            _errors(
                metric,
                f"{source}_wave_{polarization}_eV_A2",
                torch.tensor(
                    [
                        w["pred_eV_A2"] - w["ref_eV_A2"]
                        for w in waves
                        if w["polarization"].startswith(polarization)
                    ],
                    dtype=torch.float64,
                ),
            )
        meta[source] = dict(
            ifc={k: float(v) for k, v in ifc_diagnostics(raw_pred).items()},
            standing_waves=waves,
            gamma=response_swaps(
                h.gamma(reference),
                h.gamma(prediction),
                h.masses,
                h.cell,
                z_ref,
                z_pred,
                eps_ref,
                eps_pred,
                tol_k=args.tol_k,
            ),
        )
    if not training:
        meta["reference_ifc"] = {k: float(v) for k, v in ifc_diagnostics(raw_ref).items()}
    return loss, metric, meta


def _configure_optimizer(model, args):
    """Explicit gradient whitelist. Freeze Stage A readouts during Stage B."""
    modules = ["born_head", "eps_head", "geometry"] if args.stage == "A" else ["residual"]
    model.requires_grad_(False)
    groups = []
    for name in modules:
        module = getattr(model, name)
        if module is not None:
            groups.append(dict(name=name, params=list(module.requires_grad_(True).parameters())))
    if model.base.training or any(p.requires_grad for p in model.base.parameters()):
        raise RuntimeError("A frozen eval base is required")
    return torch.optim.Adam(groups, lr=args.lr)


def _run_split(model, rows, args, profile, optimizer=None, cache=None):
    if not rows:
        if optimizer is not None:
            raise ValueError("No eligible training records. Keep held-out groups isolated.")
        return dict(summary={}, records=[], abstain="No eligible records in this split")
    training = optimizer is not None
    model.train(training)
    if args.stage == "B":
        for module in (model.born_head, model.eps_head, model.geometry):
            if module is not None:
                module.eval()
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["group_id"]].append(row)
    entries = []
    for relatives in by_group.values():
        if training:
            optimizer.zero_grad(set_to_none=True)
        for row in relatives:
            if args.stage == "A":
                loss, metrics, extra = _stage_a(model, row, args, profile, training, cache=cache)
            else:
                loss, metrics, extra = _stage_b(model, row, args, profile, training, cache=cache)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss in {row['id']}")
            metrics["loss"] = float(loss.detach())
            method = row["functional"]
            if training:
                weight = {"PBE": 1.0, "PBE+U": args.u_weight}.get(method, args.unknown_weight)
                (loss * (weight / len(relatives))).backward()
            entries.append(
                dict(
                    id=row["id"],
                    group_id=row["group_id"],
                    parent_id=row["parent_id"],
                    functional=method,
                    is_hubbard_u=row["is_hubbard_u"],
                    gap_eV=row["gap_eV"],
                    masks=row["masks"],
                    source=row["source"],
                    uncertainty=row.get("uncertainty"),
                    flags=row.get("flags", []),
                    metrics=metrics,
                    **extra,
                )
            )
        if training:
            for name, p in model.named_parameters():
                if p.grad is not None and (not p.requires_grad or not torch.isfinite(p.grad).all()):
                    raise FloatingPointError(f"Forbidden or nonfinite gradient in {name}")
            optimizer.step()
    summaries = {"all": _summarize(entries, args.seed)}
    for method in sorted({entry["functional"] for entry in entries}):
        summaries[method] = _summarize([e for e in entries if e["functional"] == method], args.seed)
    return dict(summary=summaries, records=entries)


@torch.no_grad()
def _matbench(model, args, profile):
    """Score actual scalar targets only, after model selection."""
    path = args.manifest.with_name("matbench_dielectric.json")
    records = [
        r for r in json.loads(path.read_text(encoding="utf8")) if r["fold"] == args.matbench_fold
    ]
    if not records:
        raise ValueError("Empty Matbench fold")
    entries = []
    exposure = "transfer_trunk_splits" if args.split == "transfer_split" else "trunk_splits"
    for r in records:
        eps = model.response(_graph(model, _atoms(r), profile))["eps_inf"]
        entries.append(
            dict(
                id=r["id"],
                target=r["n"],
                prediction=float((eps.trace() / 3).sqrt()),
                trunk_splits=r[exposure],
            )
        )
    metrics = {}
    _errors(
        metrics,
        "n",
        torch.tensor([e["prediction"] - e["target"] for e in entries], dtype=torch.float64),
    )
    unexposed = [e for e in entries if "train" not in e["trunk_splits"]]
    if unexposed:
        _errors(
            metrics,
            "n_no_known_trunk_train",
            torch.tensor([e["prediction"] - e["target"] for e in unexposed], dtype=torch.float64),
        )
    return dict(
        fold=args.matbench_fold,
        sha256=_sha(path),
        metrics=metrics,
        records=entries,
        known_trunk_train_count=len(entries) - len(unexposed),
        scope="External transfer. Upstream pretraining may have seen test relatives.",
    )


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-ckpt", required=True, type=Path)
    parser.add_argument("--eqv3-checkpoint", type=Path)
    parser.add_argument("--eden-yaml-path", type=Path)
    parser.add_argument(
        "--response-ckpt", type=Path, help="Stage A input to B or response to evaluate"
    )
    parser.add_argument("--manifest", type=Path, default=DATABASE / "manifest_dielectric.json")
    parser.add_argument(
        "--output", type=Path, help="Selected model (.pt), default dielectric_STAGE.pt"
    )
    parser.add_argument("--report", type=Path, help="Metrics JSON, defaults beside the checkpoint")
    parser.add_argument("--stage", choices=("A", "B"), default="A")
    parser.add_argument(
        "--variant", choices=("onsite", "bond", "preflow", "geometry"), default="onsite"
    )
    parser.add_argument("--tensor-product", action="store_true")
    parser.add_argument("--gamma-lf", type=float, default=0.0)
    parser.add_argument("--eps-loss", choices=("relative", "log"), default="relative")
    parser.add_argument("--delta", type=float, default=1.0, help="Robust loss scale")
    parser.add_argument("--u-weight", type=float, default=1.0)
    parser.add_argument("--unknown-weight", type=float, default=1.0)
    parser.add_argument("--split", choices=("split", "transfer_split"), default="split")
    parser.add_argument(
        "--matbench-fold",
        type=int,
        choices=range(5),
        help="Exclude these official test relatives before fitting or selection",
    )
    parser.add_argument("--eval-matbench", action="store_true", help="Score the excluded fold")
    parser.add_argument("--evaluate", choices=("train", "val", "test"), help="Evaluation only")
    parser.add_argument("--limit", type=int, help="Smoke test maximum parent groups per split")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument(
        "--no-cache-features",
        action="store_true",
        help="Disable Stage A frozen trunk feature caching across epochs",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--dtype",
        choices=("saved", "float64"),
        default="saved",
        help="Base precision when creating a new head. Heads are FP64.",
    )
    parser.add_argument("--threads", type=int)
    parser.add_argument("--tol-k", type=float, help="Stage B modal uncertainty in eV/(amu Å²)")
    parser.add_argument("--eta", type=float, help="Stage B LR range in Å, default 1.5")
    parser.add_argument(
        "--g-cut", type=float, help="Stage B reciprocal cutoff in Å^-1, default 4.5"
    )
    parser.add_argument("--lr-tensors", choices=("reference", "predicted"))
    parser.add_argument("--short-range", choices=("retained", "independent"))
    parser.add_argument(
        "--check-steps",
        action="store_true",
        help="Check validation base curvatures over ±0.005, 0.010, 0.015 Å",
    )
    a = parser.parse_args(argv)
    if bool(a.response_ckpt) != bool(a.evaluate or a.stage == "B"):
        parser.error("Supply --response-ckpt for Stage B or evaluation only")
    if a.eval_matbench and (a.matbench_fold is None or not a.evaluate):
        parser.error("--eval-matbench requires --evaluate and --matbench-fold")
    if a.stage == "B" and not (a.tol_k is not None and 0 <= a.tol_k < math.inf):
        parser.error("Provide measured Stage B --tol-k in eV/(amu Å²)")
    if a.stage == "A" and (
        a.check_steps or any(x is not None for x in (a.lr_tensors, a.short_range, a.eta, a.g_cut))
    ):
        parser.error("Range separation options apply only to Stage B")
    if any(
        not 0 < x < math.inf
        for x in (
            a.lr,
            a.epochs,
            a.delta,
            a.u_weight,
            a.unknown_weight,
            a.threads,
            a.limit,
            a.eta,
            a.g_cut,
        )
        if x is not None
    ):
        parser.error("Weights, scales, rates and counts must be positive and finite")
    a.output = a.output or Path(f"dielectric_{a.stage}.pt")
    stem = a.response_ckpt if a.evaluate else a.output
    a.report = a.report or stem.with_suffix(f".{a.evaluate or 'metrics'}.json")
    paths = [
        x.resolve()
        for x in (
            a.base_ckpt,
            a.response_ckpt,
            a.manifest,
            a.eqv3_checkpoint,
            a.eden_yaml_path,
            a.report,
            None if a.evaluate else a.output,
        )
        if x
    ]
    if len(set(paths)) != len(paths):
        parser.error("Input and output files must be distinct")
    return a


def _load(args, lineage):
    deps = dict(
        eqv3_checkpoint=args.eqv3_checkpoint, eden_yaml_path=args.eden_yaml_path, device=args.device
    )
    if not args.response_ckpt:
        return PxDUniResponseModel.from_base_checkpoint(
            args.base_ckpt,
            **deps,
            variant=args.variant,
            gamma_lf=args.gamma_lf,
            tensor_product=args.tensor_product,
            dtype=torch.float64 if args.dtype == "float64" else None,
        )
    model = PxDUniResponseModel.from_checkpoint(args.response_ckpt, args.base_ckpt, **deps)
    if model.metadata.get("split") != lineage:
        raise ValueError("Response split lineage mismatch. Refit on this manifest, split and fold.")
    if args.evaluate:
        if model.metadata["stage"] != args.stage:
            raise ValueError("Response stage mismatch")
        if args.stage == "B":
            saved = model.metadata["lr_tensors"]
            branch = "independent" if model.independent_residual else "retained"
            if (
                args.lr_tensors not in (None, saved)
                or args.short_range not in (None, branch)
                or args.eta not in (None, model.eta)
                or args.g_cut not in (None, model.g_cut)
            ):
                raise ValueError("Changing a fitted split requires a fresh Stage B fit")
            args.lr_tensors = saved
        args.delta = model.metadata["delta"]
        args.eps_loss = model.metadata["eps_loss"]
    else:
        if model.metadata["stage"] != "A":
            raise ValueError("Start a fresh Stage B fit from Stage A")
        model.enable_residual(args.eta or 1.5, args.g_cut or 4.5)
        model.independent_residual = args.short_range == "independent"
        args.lr_tensors = args.lr_tensors or "reference"
    return model


def main(argv=None):
    args = _arguments(argv)
    start = time.perf_counter()
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    lineage = dict(
        manifest_sha256=_sha(args.manifest),
        assignment=args.split,
        excluded_matbench_fold=args.matbench_fold,
    )
    if args.matbench_fold is not None:
        lineage["matbench_sha256"] = _sha(args.manifest.with_name("matbench_dielectric.json"))
    rows = json.loads(args.manifest.read_text(encoding="utf8"))
    splits, excluded = select_records(
        rows,
        split=args.split,
        fold=args.matbench_fold,
        stage=args.stage,
        limit=args.limit,
        seed=args.seed,
    )
    model = _load(args, lineage)
    if (
        args.stage == "B"
        and hasattr(model.base.backbone, "model")
        and hasattr(model.base.backbone.model, "gradient_checkpointing_block_list")
    ):
        eq_mod = model.base.backbone.model
        eq_mod.gradient_checkpointing_block_list = [1] * len(eq_mod.gradient_checkpointing_block_list)
    profile = dict(
        graph_seconds=0.0,
        graphs=0,
        base_dtype=str(next(model.base.bridge.parameters()).dtype),
        device=args.device,
        threads=torch.get_num_threads(),
    )
    report = dict(
        split=lineage,
        excluded=excluded,
        counts={k: len(v) for k, v in splits.items()},
        gap_unknown=sum(r["gap_eV"] is None for rs in splits.values() for r in rs),
        stage=args.stage,
        variant=model.variant,
        profile=profile,
        seed=args.seed,
        stress_loss=False,
        uncertainty="Bootstrap intervals resample parent groups",
        evidence="DFPT benchmark only. Unknown gaps do not certify insulating phases.",
    )
    if args.stage == "B":
        report.update(
            range_split=dict(
                eta=model.eta,
                g_cut=model.g_cut,
                lr_tensors=args.lr_tensors,
                independent=model.independent_residual,
                tol_k=args.tol_k,
            ),
            scope="NIMS 0.03 Å harmonic diagnostics on two meshes. No DFT step convergence data.",
        )
    if args.evaluate:
        report[args.evaluate] = _run_split(model, splits[args.evaluate], args, profile)
        if "abstain" in report[args.evaluate]:
            print(f"Abstain on {args.evaluate}. No eligible records after filtering.")
        if args.eval_matbench:
            report["matbench"] = _matbench(model, args, profile)
    else:
        report["selection"] = (
            "best validation" if splits["val"] else "fixed final epoch, no validation"
        )
        optimizer = _configure_optimizer(model, args)
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.05
            )
            if args.lr_schedule == "cosine" and args.epochs > 1
            else None
        )
        stage_cache = {} if args.epochs > 1 and not args.no_cache_features else None
        profile["trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        metadata = dict(
            stage=args.stage,
            split=lineage,
            seed=args.seed,
            lr=args.lr,
            lr_schedule=args.lr_schedule,
            limit=args.limit,
            selection=report["selection"],
            eps_loss=args.eps_loss,
            delta=args.delta,
            lr_tensors=args.lr_tensors,
            tol_k=args.tol_k,
            u_weight=args.u_weight,
            unknown_weight=args.unknown_weight,
            trainer_sha256=_sha(Path(__file__)),
            train_ids=[r["id"] for r in splits["train"]],
            val_ids=[r["id"] for r in splits["val"]],
        )
        if args.response_ckpt:
            metadata["stage_a"] = dict(sha256=_sha(args.response_ckpt), metadata=model.metadata)
        best = math.inf
        report["epochs"] = []
        for epoch in range(1, args.epochs + 1):
            ep_t0 = time.perf_counter()
            rng.shuffle(splits["train"])
            train = _run_split(model, splits["train"], args, profile, optimizer, cache=stage_cache)
            val = _run_split(model, splits["val"], args, profile, cache=stage_cache)
            if scheduler is not None:
                scheduler.step()
            report["epochs"].append(dict(epoch=epoch, train=train["summary"], val=val["summary"]))
            if "abstain" in val:
                print(f"epoch={epoch} no validation set, using the fixed final epoch", flush=True)
                if epoch == args.epochs:
                    model.save_checkpoint(
                        args.output, metadata=dict(metadata, selected_epoch=epoch)
                    )
                    report.update(selected_epoch=epoch, val=val)
                continue
            val_all = val["summary"]["all"]
            score = val_all["loss"]["value"]
            if score < best:
                best = score
                model.save_checkpoint(args.output, metadata=dict(metadata, selected_epoch=epoch))
                report.update(selected_epoch=epoch, val=val)
            train_loss = train["summary"]["all"]["loss"]["value"]
            extras = []
            for k, tag in (("born_mae", "born_mae"), ("eps_inf_mae", "eps_mae"), ("n_mae", "n_mae")):
                if k in val_all:
                    extras.append(f"{tag}={val_all[k]['value']:.5g}")
            extra_str = (" " + " ".join(extras)) if extras else ""
            print(
                f"epoch={epoch} train={train_loss:.6g} val={score:.8g} best={best:.8g}"
                f"{extra_str} dt={time.perf_counter() - ep_t0:.2f}s",
                flush=True,
            )
    profile["elapsed_seconds"] = time.perf_counter() - start
    if torch.device(args.device).type == "cuda":
        profile["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated(args.device)
    try:
        import psutil

        memory = psutil.Process().memory_info()
        profile["rss_bytes"] = memory.rss
        profile["peak_working_set_bytes"] = getattr(memory, "peak_wset", None)
    except ImportError:
        pass
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf8")
    print(f"Metrics written to {args.report}")
    return report


if __name__ == "__main__":
    main()
