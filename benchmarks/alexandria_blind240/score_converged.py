#!/usr/bin/env python3
"""Post-inference scoring only. Run after freezing all 240 structure-only outputs.

    python score_converged.py --pred-dir results_beta_converged/predictions

The input directory must contain exactly one JSON object per material, with
mat_id, status and pred_sc. The scorer never writes to that directory.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parent
DATA = "alexandria_blind240_dataset.json"
BASE = "alexandria_blind240_epw_results.json"
AUDIT = "training_split_audit.json"
OUT = "alexandria_blind240_epw_converged_results.json"
FIG = "alexandria_blind240_converged_validation"
# Normalize only line endings for copies between Windows and Linux.
PINS = {
    DATA: "a5a746dcbd2706a4ca87fac160920736db0496ed1ae1ed94362987ae4364bcf3",
    BASE: "be8df06905b8e576f0bda9d7dc1781d724efbc040fb3bc14d01863ff4f0d8c68",
}
T, L, W = "Tc_AD_mu010_K", "lambda_epc", "wlog_meV"
TR, LR = "Tc_tr_mu010_K", "lambda_tr"
F, C = "fast_pred_sc", "pred_sc"
SEED, REPS = 20261214, 5000
BETA = "f346f61b246215407fb273a6a0302aa9115bbe693e40d37c40b3dc4774a8069c"
GEOMETRY = "603e125dd8900f4460c6a5989a0870c9d533d3f6936cd021af7b33cffa2a9dec"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def no_duplicates(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def read(path, hashes, pinned=False):
    raw = path.read_bytes()
    hashes[path.name] = digest(raw)
    if pinned:
        check(digest(raw.replace(b"\r\n", b"\n")) == PINS[path.name],
              f"Input differs from fixed local benchmark: {path}")
    return json.loads(raw, object_pairs_hook=no_duplicates)


def index(records, name):
    indexed = {}
    for r in records:
        mid = r["mat_id"]
        check(isinstance(mid, str) and mid and mid not in indexed,
              f"{name}: missing or duplicate ID {mid!r}")
        indexed[mid] = r
    check(len(indexed) == 240, f"{name}: expected 240 IDs, found {len(indexed)}")
    return indexed


def fast_rule(item):
    """Replay the supplied fast script solely to document its cohort definition."""
    a = np.asarray(item["cell"], float)
    lengths = np.linalg.norm(a, axis=1)
    heights = 1 / np.linalg.norm(np.linalg.inv(a), axis=0)
    sc = [1, 1, 1]
    for i in sorted(range(3), key=lambda j: lengths[j]):
        if item["dim"] == "2D" and heights[i] >= 7.5:
            continue
        if lengths[i] < 4.8 and 2 * item["nsites"] * math.prod(sc) <= 12:
            sc[i] = 2
    return sc


def validate_numbers(obj, fields, mid):
    for k in fields:
        v = obj[k]
        check(type(v) in (int, float) and math.isfinite(v) and v >= 0,
              f"{mid}: invalid {k} = {v!r}")


def validate_predictions(records, new):
    for mid, r in records.items():
        check(r["status"] == "ok" and not r.get("error"), f"{mid}: failed prediction")
        p = r[C]
        if new:
            check("dfpt_ref" not in json.dumps(r, allow_nan=False), f"{mid}: reference in prediction")
            for prov in (r["fd_provenance"], r["provenance"]):
                check(prov["checkpoint"] == BETA, f"{mid}: checkpoint differs from Stage 2 Beta")
                check(prov["geometry"] == GEOMETRY, f"{mid}: geometry digest mismatch")
            check(r["fd_provenance"]["response"] == r["provenance"]["response"],
                  f"{mid}: inconsistent response versions")
        validate_numbers(p, (T, L, W, LR, TR) if new else (T, L, W, LR), mid)
        n, sc = p["n_imag_optical"], p["supercell"]
        check(type(n) is int and n >= 0, f"{mid}: invalid imaginary mode count")
        check(isinstance(sc, list) and len(sc) == 3 and all(type(i) is int and i > 0 for i in sc),
              f"{mid}: invalid supercell")
        check(not new or math.prod(sc) > 1, f"{mid}: unexpanded prediction")


def canonical(symbols):
    """Geometry-based stoichiometry, using the same convention as audit_training_split.py."""
    counts = Counter(symbols)
    divisor = math.gcd(*counts.values())
    return "".join(k + (str(v//divisor) if v != divisor else "") for k, v in sorted(counts.items()))


def train_matches(items, hashes):
    audit = read(ROOT / AUDIT, hashes)
    check(audit["geometry_file_sha256"] == GEOMETRY and audit["benchmark_size"] == len(items),
          "Training audit belongs to a different benchmark")
    train = audit["partitions"]["train"]
    matches = train["composition_matches"]
    ids = {r["mat_id"] for r in matches}
    formulas = {r["canonical_formula"] for r in matches}
    check(len(ids) == train["benchmark_composition_hits"] and
          len(formulas) == train["unique_composition_hits"], "Training audit counts inconsistent")
    for hit in matches:
        m = items[hit["mat_id"]]
        check(canonical(m["symbols"]) == hit["canonical_formula"] and m["dim"] == hit["dim"],
              "Training audit composition or dimension mismatch")
    check(ids == {k for k, m in items.items() if canonical(m["symbols"]) in formulas},
          "Training audit membership inconsistent")
    return ids


def join(pred_dir):
    hashes, predictions = {}, {}
    files = sorted(pred_dir.glob("*.json"))
    pred = index((read(path, predictions) for path in files), "converged")
    check(all(path.stem == mid for path, mid in zip(files, pred)), "Prediction filename/ID mismatch")
    validate_predictions(pred, new=True)
    # Only a complete, internally valid prediction set reaches this point.
    source = read(ROOT / DATA, hashes, pinned=True)
    items = index(source["materials"], "dataset")
    clean = [{k: m[k] for k in ("mat_id", "symbols", "positions", "cell", "dim")} for m in items.values()]
    check(digest(json.dumps(clean, sort_keys=True, allow_nan=False).encode()) == GEOMETRY,
          "Dataset projection differs from worker's fixed geometry set")
    base_path = ROOT / BASE if (ROOT / BASE).is_file() else ROOT / 'results_beta' / BASE
    baseline = index(read(base_path, hashes, pinned=True)["per_material"], "fast")
    validate_predictions(baseline, new=False)
    check(set(items) == set(pred) == set(baseline), "ID mismatch across sources")
    check(Counter(m["dim"] for m in items.values()) == {"3D": 160, "2D": 80},
          "Incorrect dimensionality counts")
    seen = train_matches(items, hashes)
    rows = []
    for mid, m in items.items():
        fast, new = baseline[mid], pred[mid]
        validate_numbers(m["dfpt_ref"], (T, L, W), mid)
        for x in [fast, new]:
            for k in m.keys() & x.keys():
                check(m[k] == x[k], f"{mid}: dataset mismatch in {k}")
        check(m["dfpt_ref"] == fast["dfpt_ref"], f"{mid}: inconsistent fast references")
        check({F, "fast_rule_sc", "verified_formula_unseen_in_train", "canonical_formula"}.isdisjoint(new),
              f"{mid}: reserved field in predictions")
        if m["dim"] == "2D":
            inv = np.linalg.inv(np.asarray(m["cell"]))
            frac = np.sort((np.asarray(m["positions"]) @ inv) % 1., axis=0)
            gaps = np.diff(frac, axis=0, append=frac[:1]+1).max(axis=0) / np.linalg.norm(inv, axis=0)
            vac = int(gaps.argmax())
            check(gaps[vac] > 7.5 and new["vacuum_axis"] == vac and new[C]["supercell"][vac] == 1,
                  f"{mid}: vacuum direction expanded")
        else:
            check(new["vacuum_axis"] is None, f"{mid}: 3D material assigned a vacuum axis")
        rows.append({**m, **new, F: fast[C], "fast_rule_sc": fast_rule(m),
                     "canonical_formula": canonical(m["symbols"]),
                     "verified_formula_unseen_in_train": mid not in seen})
    return rows, {
        "input_sha256": hashes, "prediction_files_sha256": predictions,
        "score_script_sha256": digest(Path(__file__).read_bytes()),
        "checkpoint_sha256": BETA, "structure_only_sha256": GEOMETRY,
        "version_counts": {
            f"{p}.{k}": dict(Counter(r[p][k] for r in rows))
            for p, k in [("fd_provenance", "worker"), ("fd_provenance", "response"),
                         ("provenance", "worker"), ("provenance", "integration")]
        },
    }


def cohorts(rows):
    fast = np.array([r[F]["n_imag_optical"] == 0 for r in rows])
    conv = np.array([r[C]["n_imag_optical"] == 0 for r in rows])
    gamma = np.array([r[F]["supercell"] == [1, 1, 1] for r in rows])
    rule = np.array([r["fast_rule_sc"] == [1, 1, 1] for r in rows])
    bulk = np.array([r["dim"] == "3D" for r in rows])
    return {
        "all_blind": np.ones(len(rows), dtype=bool), "dim_3D": bulk, "dim_2D": ~bulk,
        "both_stable": fast & conv, "fast_stable": fast, "converged_stable": conv,
        "fast_gamma": gamma, "fast_expanded": ~gamma, "fast_rule_gamma": rule,
        "fast_rule_expanded": ~rule, "nsites_ge_7": np.array([r["nsites"] >= 7 for r in rows]),
        "composition_unseen": np.array([r["verified_formula_unseen_in_train"] for r in rows]),
    }


def arrays(rows, key, fields=(T, L, W)):
    return np.asarray([[r[key][k] for r in rows] for k in fields], dtype=float)


def corr(x, y):
    x = x - x.mean(axis=-1, keepdims=True)
    y = y - y.mean(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (x * y).sum(-1) / np.sqrt((x*x).sum(-1) * (y*y).sum(-1))


def auc(y, ranks):
    # Mann–Whitney U with midranks gives half weight to tied pairs.
    n = y.sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return ((ranks * y).sum(-1) - n * (n+1) / 2) / (n * (y.shape[-1] - n))


def finite(x):
    return float(x) if np.isfinite(x) else None


def scores(ref, pred):
    out = {}
    for field, unit, x, y in zip((T, L, W), ("_K", "", "_meV"), ref, pred):
        diff = y-x
        out[field] = {
            "mae"+unit: float(np.mean(np.abs(diff))),
            "medae"+unit: float(np.median(np.abs(diff))),
            "bias"+unit: float(np.mean(diff)),
            "rmse"+unit: float(np.sqrt(np.mean(diff**2))),
            "spearman_r": finite(corr(rankdata(x), rankdata(y))),
            "pearson_r": finite(corr(x, y)),
        }
    screening = {}
    for threshold in (5, 10, 15):
        y = ref[0] >= threshold
        screening[f"Tc_ge_{threshold}K"] = {
            "positives": int(y.sum()), "base_rate": float(y.mean()),
            "roc_auc": finite(auc(y, rankdata(pred[0]))),
        }
    out["discovery_screening"] = screening
    return out


def bootstrap_metrics(ref, pred, rr):
    diff = np.abs(pred-ref)
    ranks = rankdata(pred, axis=-1)
    rho = corr(rr, ranks)
    return {
        "Tc_MAE_K": diff[0].mean(-1), "Tc_MedAE_K": np.median(diff[0], axis=-1),
        "Tc_rho": rho[0], "lambda_MAE": diff[1].mean(-1), "lambda_rho": rho[1],
        "wlog_MAE_meV": diff[2].mean(-1), "wlog_rho": rho[2],
        "AUC_10K": auc(ref[0] >= 10, ranks[0]),
    }


def delta(ref, fast, conv):
    rr = rankdata(ref, axis=-1)
    a, b = [bootstrap_metrics(ref, p, rr) for p in (fast, conv)]
    return {k: b[k]-a[k] for k in a}


def paired_bootstrap(rows, ref, fast, conv, rng):
    # Keep all entries of a repeated formula together, including mixed 2D/3D pairs.
    # Resampling clusters gives variable material counts. Batch by sample length.
    _, cluster = np.unique([r["canonical_formula"] for r in rows], return_inverse=True)
    n = int(cluster.max()+1)
    counts = rng.multinomial(n, np.full(n, 1/n), size=REPS)[:, cluster]
    sizes = counts.sum(axis=1)
    point = delta(ref, fast, conv)
    samples = {k: [] for k in point}
    for size in np.unique(sizes):
        subset = counts[sizes == size]
        for start in range(0, len(subset), 256):
            group = subset[start:start+256]
            ids = np.repeat(np.tile(np.arange(len(rows)), len(group)), group.ravel()).reshape(-1, size)
            d = delta(ref[:, ids], fast[:, ids], conv[:, ids])
            for k, v in d.items():
                samples[k].append(v)
    out = {}
    for k, parts in samples.items():
        values = np.concatenate(parts)
        valid = values[np.isfinite(values)]
        out[k] = {
            "estimate": finite(point[k]), "n_valid": int(valid.size),
            "ci95": np.quantile(valid, [.025, .975]).tolist() if valid.size and np.isfinite(point[k]) else None,
        }
    return out


def summarize(rows, rng):
    n = len(rows)
    if not n:
        return {"n": 0, "n_formulas": 0}
    ref, fast, new = [arrays(rows, k) for k in ("dfpt_ref", F, C)]
    out = {
        "n": n, "n_formulas": len({r["canonical_formula"] for r in rows}),
        "paired_delta": paired_bootstrap(rows, ref, fast, new, rng),
    }
    for key, p, name in [(F, fast, "fast"), (C, new, "converged")]:
        item = scores(ref, p)
        item["n_evaluated"] = n
        item["n_zero_imag_modes"] = sum(r[key]["n_imag_optical"] == 0 for r in rows)
        tr = arrays(rows, key, (TR, LR) if key == C else (LR,))
        diag = scores(ref[:2], tr) if key == C else scores(ref[:2], [fast[0], tr[0]])
        item["transport_diagnostics"] = {LR: diag[L]}
        if key == C:
            item["transport_diagnostics"].update({TR: diag[T], "discovery_screening": diag["discovery_screening"]})
        out[name] = item
    return out


def aggregate(rows, provenance):
    groups = cohorts(rows)
    results = {}
    for (k, mask), seed in zip(groups.items(), np.random.SeedSequence(SEED).spawn(len(groups))):
        selected = [r for r, keep in zip(rows, mask) if keep]
        results[k] = summarize(selected, np.random.default_rng(seed))
    return {
        "total_materials": len(rows), "ok_count": len(rows), "error_count": 0,
        "provenance": provenance,
        "scoring": {
            "primary": T, "reference": "dfpt_ref", "baseline": F, "prediction": C,
            "units": "Tc in K, lambda dimensionless, wlog in meV. No clipping or filtering.",
            "transport_diagnostics": "lambda_tr and available Tc_tr compared to corresponding pairing labels as diagnostics only.",
            "stability": "n_imag_optical == 0 in respective record. Both-stable requires this for both methods.",
            "composition_unseen": "Sensitivity cohort using verified_formula_unseen_in_train from training_split_audit.json, train partition only. Original formula_unseen_in_train is retained as supplied metadata only.",
            "fast_gamma": "Stored supercell [1,1,1]. fast_rule_gamma uses replayed fast script instead.",
            "fast_rule_discrepancies": [r["mat_id"] for r in rows if r[F]["supercell"] != r["fast_rule_sc"]],
            "bootstrap": {"contrast": "converged minus fast", "seed": SEED, "n": REPS,
                          "unit": "reduced formula within cohort, all IDs kept together",
                          "interval": "paired percentile 95%, finite draws per statistic, no multiplicity correction"},
        },
        "paired_comparison": results,
        "commensurate_supercell_results": {k: v["converged"] for k, v in results.items() if v["n"]},
        "per_material": rows,
    }


FOREST = {
    "all_blind": "All", "dim_3D": "3D", "dim_2D": "2D",
    "both_stable": "Stable", "fast_gamma": r"Fast $\Gamma$",
}
CAPTION = (
    "Blind comparison of PxD-EPC Stage 2 Beta with Alexandria DFPT for all 240 materials. "
    "Panels (a) and (b) show the fast and expanded protocols for Allen–Dynes Tc in K at μ* = 0.10. "
    "Panels (c) and (d) show the corresponding dimensionless pairing strength λ. "
    "Blue circles represent 3D materials and orange triangles represent 2D materials. "
    "Parity axes use log(1 + x) spacing with ticks in the original units. "
    "All values are uncapped. Dashed diagonals denote equality and ρ is Spearman correlation. "
    "Panel (e) shows receiver operating characteristic curves for DFPT Tc ≥ 10 K using predicted "
    "Tc as the score, with areas under the curves in parentheses. Ties enter as a group. "
    "The dashed diagonal denotes random ranking. Panel (f) shows changes in median absolute Tc "
    "error, expanded minus fast in K. Negative values favor the expanded protocol. "
    "The dashed vertical line marks no change. Points show paired estimates and horizontal bars "
    "show 95% percentile intervals from 5,000 paired bootstrap draws of reduced formulas. "
    "Stable requires zero reported imaginary modes for both protocols. Fast Γ denotes the "
    "stored fast 1×1×1 supercells. These two subsets can overlap."
)


def roc(y, score):
    order = np.argsort(-score, kind="stable")
    ends = np.r_[np.diff(score[order]) != 0, True]
    tp = np.r_[0, np.cumsum(y[order])[ends]]
    fp = np.r_[0, np.cumsum(~y[order])[ends]]
    return fp/fp[-1], tp/tp[-1]


def parity_scale(maximum, is_temp):
    # Common limits for each pair of panels. No cap or winsorization.
    top = max(maximum, 1.0 if is_temp else 0.5)
    hi = np.log1p(top)
    ticks = [0.]
    for power in range(-1, int(np.floor(np.log10(top)))+1):
        for m in (1, 2, 3, 5):
            v = m*10.**power
            if v <= top and np.log1p(v) - np.log1p(ticks[-1]) >= .166*hi:
                ticks.append(v)
    labels = [f"{v:g}" if v < 1000 else f"{v/1000:g}k" for v in ticks]
    return (-.045*hi, 1.045*hi), np.log1p(ticks), labels


def plot(results, dst):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    ink, muted, lines, grid = "#193449", "#405B6D", "#8296A1", "#DFE6E9"
    blue, orange, accent = "#006AA0", "#C85A18", "#007467"
    mpl.rcParams.update({
        **{k: 10 for k in ("font.size", "axes.labelsize", "axes.titlesize",
                          "xtick.labelsize", "ytick.labelsize", "legend.fontsize")},
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "text.color": ink, "axes.labelcolor": ink, "axes.edgecolor": muted,
        "xtick.color": muted, "ytick.color": muted,
        "axes.linewidth": .8, "xtick.major.width": .8, "ytick.major.width": .8,
        "xtick.major.size": 3., "ytick.major.size": 3.,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    rows = results["per_material"]
    stats = results["paired_comparison"]
    ref, fast, new = [arrays(rows, k) for k in ("dfpt_ref", F, C)]
    bulk = cohorts(rows)["dim_3D"]
    fig, axes = plt.subplots(3, 2, figsize=(17.78/2.54, 24.30/2.54))
    fig.subplots_adjust(left=.105, right=.965, top=.924, bottom=.061, hspace=.46, wspace=.405)
    markers = [(bulk, blue, "o", "3D"), (~bulk, orange, "^", "2D")]
    fig.legend(handles=[Line2D([], [], linestyle="none", marker=m, color=c, markersize=5.5,
                              label=f"{label}  ({mask.sum()})") for mask, c, m, label in markers],
               ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.5, .999),
               columnspacing=2.7, handlelength=1.15, handletextpad=.35)
    dashed = dict(color=lines, lw=.9, ls=(0, (3, 3)), zorder=1)

    def header(ax, name, right=""):
        ax.text(.0, 1.045, name, ha="left", va="bottom", transform=ax.transAxes, weight="bold")
        ax.text(1., 1.045, right, ha="right", va="bottom", transform=ax.transAxes, color=muted)

    for i, (field, label) in enumerate([(T, r"$T_{\mathrm{c}}$ (K)"), (L, r"$\lambda$")]):
        limits, ticks, labels = parity_scale(max(np.max(a[i]) for a in (ref, fast, new)), i == 0)
        for j, (name, pred, method) in enumerate([("Fast", fast, "fast"), ("Expanded", new, "converged")]):
            ax = axes[i, j]
            ax.grid(color=grid, lw=.55)
            ax.plot(limits, limits, **dashed)
            for mask, color, marker, _ in markers:
                ax.scatter(np.log1p(ref[i, mask]), np.log1p(pred[i, mask]), marker=marker,
                           s=16 if marker == "o" else 20, color=color, alpha=.7,
                           linewidths=.25, edgecolors="white", zorder=2)
            ax.set_xticks(ticks, labels)
            ax.set_yticks(ticks, labels)
            ax.set(xlim=limits, ylim=limits, xlabel=f"DFPT {label}", ylabel=f"Predicted {label}")
            rho = stats["all_blind"][method][field]["spearman_r"]
            text = rf"$\rho={rho:.3f}$" if rho is not None else r"$\rho$ n/a"
            header(ax, f"({'abcd'[2*i+j]})  {name}", text)
    ax = axes[2, 0]
    header(ax, r"(e)  Screening at 10 K")
    ax.grid(color=grid, lw=.55)
    ax.plot((0, 1), (0, 1), **dashed)
    for name, pred, color, style in [("Fast", fast, muted, (0, (4, 1.5))), ("Expanded", new, accent, "-")]:
        x, y = roc(ref[0] >= 10, pred[0])
        area = auc(ref[0] >= 10, rankdata(pred[0]))
        ax.plot(x, y, label=f"{name} ({area:.3f})", lw=1.6, color=color, ls=style)
    ax.set(xlim=(-.015, 1.015), ylim=(-.015, 1.015), xlabel="False positive rate", ylabel="True positive rate",
           xticks=np.linspace(0, 1, 5), yticks=np.linspace(0, 1, 5))
    ax.legend(loc="lower right", frameon=False, borderaxespad=.15, handlelength=1.4, handletextpad=.45)

    ax = axes[2, 1]
    header(ax, r"(f)  Median absolute error")
    ax.grid(axis="x", color=grid, lw=.55)
    ax.axvline(0, **dashed)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4)
    for i, k in enumerate(FOREST):
        cohort = stats[k]
        if not cohort["n"]:
            ax.text(.5, i, "n/a", ha="center", transform=ax.get_yaxis_transform())
            continue
        s = cohort["paired_delta"]["Tc_MedAE_K"]
        ax.hlines(i, *s["ci95"], color=accent, lw=1.65)
        ax.plot(s["estimate"], i, "o", color=accent, mec="white", mew=.6, ms=6)
    ax.set_yticks(range(len(FOREST)), FOREST.values())
    ax.set_ylim(len(FOREST)-.5, -.5)
    ax.margins(x=.08)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    ax.set_xlabel(r"Expanded $-$ fast (K)")
    for ext in (".pdf", ".png"):
        fig.savefig(dst / (FIG+ext), dpi=600, facecolor="white")
    plt.close(fig)


def write_source(results, dst):
    d = dst / "source_data" / FIG
    d.mkdir(parents=True, exist_ok=True)
    with (d / "parity_and_roc.csv").open("w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["mat_id", "dim", "reduced_formula", "fast_gamma", "both_stable",
                    "DFPT_Tc_K", "fast_Tc_K", "expanded_Tc_K", "DFPT_lambda", "fast_lambda", "expanded_lambda"])
        for r in results["per_material"]:
            w.writerow([r["mat_id"], r["dim"], r["reduced_formula"], r[F]["supercell"] == [1,1,1],
                        r[F]["n_imag_optical"] == r[C]["n_imag_optical"] == 0,
                        *(r[key][v] for v in (T, L) for key in ("dfpt_ref", F, C))])
    with (d / "paired_differences.csv").open("w", encoding="utf-8", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["cohort", "n", "n_formulas", "metric", "expanded_minus_fast", "lower95", "upper95", "draws"])
        for key, group in results["paired_comparison"].items():
            for name, v in group.get("paired_delta", {}).items():
                w.writerow([key, group["n"], group["n_formulas"], name, v["estimate"],
                            *(v["ci95"] or (None, None)), v["n_valid"]])
    (d / "caption.md").write_text(
        CAPTION + "\n\nPrint at 17.78 cm width. The PNG is 600 dpi and the PDF is vector. "
        "The paired differences CSV includes the plotted `Tc_MedAE_K` row per cohort. "
        "Input hashes and scoring conventions are recorded in " + OUT +
        ". To redraw from that file, run `python score_converged.py --redraw` in its directory.\n",
        encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--pred-dir", type=Path)
    action.add_argument("--redraw", action="store_true", help="Redraw from the existing score file")
    args = parser.parse_args()
    if args.redraw:
        results = json.loads((ROOT / OUT).read_text(encoding="utf-8"))
    else:
        records, provenance = join(args.pred_dir)
        results = aggregate(records, provenance)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        d = Path(tmp)
        if not args.redraw:
            (d / OUT).write_text(json.dumps(results, indent=2, allow_nan=False)+"\n", encoding="utf-8")
        plot(results, d)
        write_source(results, d)
        for path in d.rglob("*"):
            if path.is_file():
                target = ROOT / path.relative_to(d)
                target.parent.mkdir(parents=True, exist_ok=True)
                path.replace(target)
                print("Saved", target)


if __name__ == "__main__":
    main()
