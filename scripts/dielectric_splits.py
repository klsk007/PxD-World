"""Reconcile the fixed Scheme B groups, response data, and official Matbench tests."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import gzip
import hashlib
from itertools import product
import json
import math

import numpy as np
from ase.data import atomic_numbers
from ase.io import iread
from scipy.spatial import cKDTree

from dielectric_mp_tasks import mpid, sha256


class Components:
    def __init__(self):
        self.parent = {}

    def find(self, node):
        self.parent.setdefault(node, node)
        while node != self.parent[node]:
            self.parent[node] = self.parent[self.parent[node]]
            node = self.parent[node]
        return node

    def union(self, a, b):
        x, y = self.find(a), self.find(b)
        self.parent[max(x, y)] = min(x, y)


def composition(symbols):
    counts = Counter(symbols)
    gcd = math.gcd(*counts.values())
    return tuple((s, n // gcd) for s, n in sorted(counts.items()))


def fingerprint(row, k=32):
    """Periodic radial shells averaged over equivalent stoichiometric species.

    Use enough copies for a guaranteed k-neighbor radius via the reciprocal
    face heights. This representation is invariant to rotations, permutations,
    origin, lattice basis, conventional cells and repeats. It can merge distinct
    homometric crystals, which is conservative for a leakage exclusion.
    """
    cell, pos = np.asarray(row["cell"]), np.asarray(row["positions"])
    inv = np.linalg.inv(cell)
    xyz = (pos @ inv % 1) @ cell
    enough = math.ceil(((k + 1) / len(pos)) ** (1 / 3))
    bounds = np.full(3, enough // 2, dtype=int)
    while True:
        shifts = np.array(list(product(*(range(-m, m + 1) for m in bounds)))) @ cell
        cloud = (shifts[:, None] + xyz).reshape(-1, 3)
        radii = cKDTree(cloud).query(xyz, k=k + 1)[0][:, 1:]
        required = np.ceil(radii.max() * np.linalg.norm(inv, axis=0)).astype(int)
        if np.all(required <= bounds):
            break
        bounds = np.maximum(required, bounds)
    symbols = np.asarray(row["symbols"])
    shells = np.stack([radii[symbols == s].mean(0) for s in np.unique(symbols)])
    return abs(np.linalg.det(cell)) / len(symbols), shells


def near(a, b):
    # Conservative near-relaxation envelope. No quantization boundaries.
    va, sa = a
    vb, sb = b
    if max(va, vb) > 1.25 * min(va, vb):
        return False
    # Ideal zincblende and wurtzite have identical first 16 distances.
    # Compare the more distant shells after removing uniform cell expansion.
    scale = (va / vb) ** (1 / 6)
    a, b = sa / scale, sb * scale
    return np.sqrt(np.mean((sa - sb) ** 2)) <= 0.25 + 0.03 * np.mean(
        np.minimum(sa, sb)
    ) and np.all(abs(a - b) <= 0.10 + 0.09 * np.minimum(a, b))


def charge_geometry(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        header = f.readline()
        scale = float(f.readline())
        cell = np.array([f.readline().split() for _ in range(3)], dtype=float) * scale
        names, numbers = f.readline().split(), list(map(int, f.readline().split()))
        mode = f.readline().lower()
        if scale <= 0 or not mode.startswith("direct"):
            raise ValueError(f"Unexpected CHGCAR convention in {path}")
        pos = (
            np.array(
                [f.readline().split()[:3] for _ in range(sum(numbers))], dtype=float
            )
            @ cell
        )
    meta = json.loads(path.with_name("meta.json").read_text(encoding="utf8"))
    if meta["task_id"] not in header or meta["material_id"] not in header:
        raise ValueError(f"Inconsistent CHGCAR metadata in {path}")
    return dict(
        symbols=np.repeat(names, numbers).tolist(),
        cell=cell,
        positions=pos,
        material_id=meta["material_id"],
        task_id=meta["task_id"],
    )


def trunk_references(manifest):
    """Read local parents. Collapse all 85 NIMS force frames into their NAC parent."""
    rows = json.loads(manifest.read_text(encoding="utf8"))
    files = defaultdict(dict)
    refs = []
    for row in rows:
        ref = dict(id="trunk:" + row["id"], domain=row["domain"], split=row["split"])
        refs.append(ref)
        if row["domain"] == "nims_phonondb_pbe":
            ref["nims_parent"] = row["sub_domain"]
        elif row["domain"] == "mp_vasp_chgcar":
            ref.update(charge_geometry(manifest.parent / row["chgcar"]))
        else:
            path = (manifest.parent / row["outcar"]).resolve()
            frames = files[path]
            if int(row["frame"]) in frames:
                raise ValueError(f"Duplicate frame reference {row['id']}")
            frames[int(row["frame"])] = ref
    for path, frames in files.items():
        for i, atoms in enumerate(iread(path, index=":")):
            if i not in frames:
                continue
            ref = frames.pop(i)
            ref.update(
                symbols=atoms.get_chemical_symbols(),
                positions=atoms.positions,
                cell=atoms.cell.array,
            )
            if ref["domain"] == "alexandria_lowdim_pbe":
                if not ref["id"].endswith("_" + atoms.info["mat_id"]):
                    raise ValueError("Alexandria manifest alignment failed")
                ref["alex_id"] = atoms.info["mat_id"]
            if not frames:
                break
        if frames:
            raise ValueError(f"Missing {len(frames)} manifest frames in {path}")
    return refs


def identifier_edges(graph, row):
    key = row["id"]
    for name in ("material_id", "snapshot_material_id", "task_id"):
        if value := row.get(name):
            prefix = "task" if name == "task_id" else "material"
            graph.union(key, prefix + ":" + mpid(value))
    if "alex_id" in row:
        graph.union(key, "alex:" + row["alex_id"])
    if "nims_parent" in row:
        graph.union(key, "nims:" + row["nims_parent"])


def link_structures(graph, records):
    buckets = defaultdict(list)
    for row in records:
        if "symbols" in row:
            buckets[composition(row["symbols"])].append(row)
        identifier_edges(graph, row)
    linked = 0
    for bucket in buckets.values():
        if len(bucket) < 2:
            continue
        seen = []
        for row in bucket:
            fp = fingerprint(row)
            for other, prior in seen:
                if graph.find(other) != graph.find(row["id"]) and near(fp, prior):
                    graph.union(row["id"], other)
                    linked += 1
            seen.append((row["id"], fp))
    return linked


def map_published_pairs(graph, raw, bench):
    # Supplement local structure matching using the published 5281-frame
    # StructureMatcher audit. Its MP frame indices are NOT our aggregate order.
    with (raw / "mp_matbench_overlap.csv").open(encoding="utf8", newline="") as f:
        for pair in csv.DictReader(f):
            row = bench[int(pair["matbench_index"])]
            if len(row["symbols"]) != int(pair["matbench_nsites"]) or not np.isclose(
                row["n"], float(pair["matbench_n"]), atol=1e-10, rtol=0
            ):
                raise ValueError("Matbench reference order mismatch")
            graph.union(row["id"], "material:" + mpid(pair["mp_material_id"]))
            graph.union(row["id"], "task:" + mpid(pair["mp_dielectric_task_id"]))


def chemistry(row):
    return "-".join(sorted(set(row["symbols"])))


def transfer_target(row):
    names = set(row["symbols"])
    rare = any(57 <= atomic_numbers[s] <= 71 or s in {"Sc", "Y"} for s in names)
    return rare or ("O" in names and ("Ti" in names or len(names) >= 4))


def group_id(members):
    return hashlib.sha256("\n".join(sorted(members)).encode()).hexdigest()[:24]


def resolve(members, inherited, transfer=False, target=False):
    if len(inherited) > 1:
        return "quarantine", "trunk_conflict"
    if transfer and target:
        if inherited and inherited != {"test"}:
            return "quarantine", "transfer_target_trunk_exposed"
        return "test", None
    if inherited:
        return next(iter(inherited)), None
    score = int(group_id(members), 16) % 100
    return ("train" if score < 80 else "val" if score < 90 else "test"), None


def group_records(graph, refs, bench, rows, transfer=False):
    prefix = "transfer_" if transfer else ""
    if transfer:
        # Build a coarser connected partition, including all historical exposures.
        for row in refs + rows + bench:
            if "symbols" in row:
                graph.union(row["id"], "chemistry:" + chemistry(row))
    groups = defaultdict(list)
    for row in rows:
        groups[graph.find(row["id"])].append(row)
    trunk = defaultdict(list)
    for row in refs:
        trunk[graph.find(row["id"])].append(row)
    folds = defaultdict(set)
    for row in bench:
        root = graph.find(row["id"])
        folds[root].add(row["fold"])
        row[prefix + "trunk_splits"] = sorted({x["split"] for x in trunk[root]})
    field = prefix + "split"
    for root, members in groups.items():
        inherited = {ref["split"] for ref in trunk[root]}
        identities = [row["id"] for row in members]
        group = group_id(identities)
        target = transfer and any(transfer_target(row) for row in members)
        split, reason = resolve(identities, inherited, transfer=transfer, target=target)
        if split != "quarantine" and inherited - {split}:
            raise RuntimeError(f"Violates a frozen group: {group}")
        for row in members:
            row[prefix + "group_id"] = group
            row[prefix + "trunk_splits"] = sorted(inherited)
            row[prefix + "matbench_test_folds"] = sorted(folds[root])
            row[field] = "quarantine" if row["excluded"] else split
            row[prefix + "split_exclusion"] = reason
            if transfer:
                row["transfer_target"] = target
            else:
                row["trunk_relatives"] = sorted(
                    {x.get("nims_parent", x["id"]) for x in trunk[root]}
                )
    return {
        "groups": len(groups),
        "groups_with_multiple_labels": sum(len(g) > 1 for g in groups.values()),
        "frozen_conflicts": sum(
            len({x["split"] for x in trunk[g]}) > 1 for g in groups
        ),
        "matbench_matched_count": sum(
            len_members
            for g, len_members in Counter(
                graph.find(row["id"]) for row in bench
            ).items()
            if g in groups
        ),
        "matbench_trunk_exposed": sum(
            "train" in row[prefix + "trunk_splits"] for row in bench
        ),
        "split_exclusion_reasons": dict(
            Counter(
                row[prefix + "split_exclusion"]
                for row in rows
                if row[prefix + "split_exclusion"]
            )
        ),
        "counts": dict(Counter(row[field] for row in rows)),
        "sites": {
            name: sum(len(r["symbols"]) for r in rows if r[field] == name)
            for name in ("train", "val", "test", "quarantine")
        },
        "by_source": {
            src: dict(Counter(r[field] for r in rows if r["source"] == src))
            for src in sorted(set(r["source"] for r in rows))
        },
    }


def audit(rows, transfer=False):
    prefix = "transfer_" if transfer else ""
    assignments = defaultdict(set)
    for row in rows:
        split = row[prefix + "split"]
        if split == "quarantine":
            continue
        assignments[row[prefix + "group_id"]].add(split)
        if set(row[prefix + "trunk_splits"]) - {split}:
            raise ValueError("Trunk/head split leakage")
        if transfer:
            assignments[chemistry(row)].add(split)
            if row["transfer_target"] and split != "test":
                raise ValueError("Holdout leaked")
        elif row.get("material_id"):
            assignments["mat:" + mpid(row["material_id"])].add(split)
            assignments["task:" + mpid(row["task_id"])].add(split)
    if any(len(v) != 1 for v in assignments.values()):
        raise ValueError("Response split leakage")


def build_splits(root, raw, rows, bench):
    path = root / "manifests/pxd_epc_scheme_b_unified_manifest.json"
    refs = trunk_references(path)
    parents = {r["parent_id"] for r in rows if r["source"] == "nims"}
    if {r["nims_parent"] for r in refs if "nims_parent" in r} != parents:
        raise ValueError("NIMS parent coverage mismatch")
    graph = Components()
    map_published_pairs(graph, raw, bench)
    n_links = link_structures(graph, refs + rows + bench)
    mp_ids = {r["material_id"] for r in rows if r["source"] == "mace_mp"}
    mp_intersection = Counter(
        r["split"] for r in refs if r.get("material_id") in mp_ids
    )
    summary = dict(
        manifest_sha256=sha256(path),
        trunk_domains=dict(Counter(r["domain"] for r in refs)),
        mp_id_overlap=dict(mp_intersection),
        structure_unions=n_links,
    )
    for transfer in (False, True):
        name = "transfer_split" if transfer else "split"
        summary[name] = group_records(graph, refs, bench, rows, transfer)
        audit(rows, transfer)
        summary[name]["leaking_groups"] = 0
    return summary
