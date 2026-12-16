"""Materialize leakage-audited, raw-Cartesian dielectric records for PxD-EPC.

Run with Python 3.10+, ase, numpy, scipy, PyYAML, spglib, pyarrow and requests.
Only the aggregate MACE-Field release is a source of labels. Neither its three
alternative splits nor any displaced NIMS structure contributes training labels.
Outputs contain excluded rows for auditing. Consumers must select a named split
and honor each label's mask.
"""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
import lzma
from pathlib import Path
import re
import zipfile

import numpy as np
from ase.data import atomic_masses, atomic_numbers
from scipy.spatial import cKDTree
import spglib
import yaml

from dielectric_matbench import load_matbench
from dielectric_mp_tasks import (
    AGGREGATE,
    ASSETS,
    ZIP,
    fetch_assets,
    mpid,
    sha256,
    snapshot,
    task_metadata,
)
from dielectric_splits import build_splits

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "public_epc_databases"
NIMS = "03_nims_phonondb_vasp"
LABELS = ("born", "eps_inf", "eps_ion", "eps_total")
AXES = (
    "Cartesian xyz; born[site,field,displacement]; row lattice; positions in angstrom"
)
MAX_ASR_MEAN = 0.05
MIN_GAP = 0.10


def maxabs(x):
    return float(np.max(np.abs(x)))


def checked(x, shape, name):
    a = np.asarray(x, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(
            f"Invalid shape or nonfinite values for {name}, expected {shape}"
        )
    return a


def validate_labels(row):
    """Keep unprojected BECs. Record dielectric skew *before* taking the symmetric part."""
    n = len(row["symbols"])
    flags, reasons, qc = row["flags"], row["excluded"], row["qc"]
    mask = row["masks"] = {k: row.get(k) is not None for k in LABELS}
    for name in LABELS:
        if mask[name]:
            shape = (n, 3, 3) if name == "born" else (3, 3)
            row[name] = checked(row[name], shape, name)
        else:
            row[name] = None
    if mask["born"]:
        z = row["born"]
        qc.update(
            asr_sum_norm=float(np.linalg.norm(z.sum(0))),
            asr_mean_max=maxabs(z.mean(0)),
            born_skew_max=maxabs(z - z.transpose(0, 2, 1)),
            born_abs_max=maxabs(z),
        )
        if qc["asr_mean_max"] > MAX_ASR_MEAN:
            reasons.append("asr_mean_gt_0.05")
    if all(mask[k] for k in LABELS[1:]):
        total = row["eps_total"]
        expected = row["eps_inf"] + row["eps_ion"]
        qc["total_error"] = maxabs(total - expected)
        if not np.allclose(total, expected, rtol=1e-7, atol=2e-7):
            reasons.append("inconsistent_total")
    for name in LABELS[1:]:
        if not mask[name]:
            continue
        eps = row[name]
        skew = qc[f"{name}_skew_max"] = maxabs(eps - eps.T)
        if skew > 1e-6:
            flags.append(name + "_asymmetry")
        scale = max(1.0, maxabs(eps))
        if skew > 1e-6 + 0.01 * scale:
            reasons.append(name + "_large_asymmetry")
        sym = row[name] = (eps + eps.T) / 2
        eig = np.linalg.eigvalsh(sym)
        qc[f"{name}_lambda_min"] = float(eig[0])
        qc[f"{name}_lambda_max"] = float(eig[2])
        if name == "eps_inf" and eig[0] < 1:
            if eig[0] >= 1 - (1e-6 + 1e-8 * scale):
                flags.append("eps_inf_roundoff")
            else:
                reasons.append("eps_inf_unphysical")
        if name == "eps_ion" and (eig[0] < -1e-6 * scale or eig[2] > 500):
            flags.append("ionic_instability_or_softening")
            mask["eps_ion"] = mask["eps_total"] = False
    if row["gap_eV"] is None:
        flags.append("gap_unavailable")
    elif row["gap_eV"] < MIN_GAP:
        reasons.append("gap_below_0.10_eV")
    if any(atomic_numbers[s] > 99 for s in row["symbols"]):
        reasons.append("unsupported_species")
    for k in LABELS:
        if row[k] is not None:
            row[k] = row[k].tolist()
    if reasons:
        mask.update(dict.fromkeys(mask, False))


def primitive_check(doc, lattice, abc, symbols):
    """Check both phono3py primitive orders and every unit/supercell periodic image."""
    other = doc["phonon_primitive_cell"]
    if (
        [p["symbol"] for p in other["points"]] != symbols
        or not np.allclose(other["lattice"], lattice, atol=1e-9, rtol=0)
        or not np.allclose(
            [p["coordinates"] for p in other["points"]], abc, atol=1e-9, rtol=0
        )
    ):
        raise ValueError("Phonon and NAC primitive order differ")
    prim = np.array(doc.get("primitive_matrix", np.eye(3)))
    if not np.allclose(
        prim.T @ doc["unit_cell"]["lattice"], lattice, atol=1e-8, rtol=0
    ):
        raise ValueError("Incorrect primitive lattice")
    for key in ("unit_cell", "supercell", "phonon_supercell"):
        obj = doc[key]
        points = obj["points"]
        xyz = np.array([p["coordinates"] for p in points]) @ obj["lattice"]
        diff = (xyz @ np.linalg.inv(lattice))[:, None] - abc
        match = np.max(abs(diff - np.rint(diff)), axis=2) < 1e-7
        if (
            not np.all(match.sum(1) == 1)
            or not np.all(match.sum(0) == len(points) / len(abc))
            or [symbols[i] for i in match.argmax(1)] != [p["symbol"] for p in points]
        ):
            raise ValueError(f"Ambiguous primitive mapping in {key}")


def read_nims(root):
    suffix = "_phono3py_params.yaml.xz"
    for path in sorted((root / NIMS / "raw").glob("*" + suffix)):
        # Stop before the multi-MB displacement arrays, which are not response labels.
        with lzma.open(path, "rt", encoding="utf8") as f:
            lines = []
            for line in f:
                if line.startswith("phonon_displacements:"):
                    break
                lines.append(line)
        doc = yaml.load(
            "".join(lines), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        )
        nac, p = doc["nac"], doc["primitive_cell"]
        points = p["points"]
        lattice = checked(p["lattice"], (3, 3), "lattice")
        abc = checked(
            [s["coordinates"] for s in points], (len(points), 3), "coordinates"
        )
        symbols = [s["symbol"] for s in points]
        primitive_check(doc, lattice, abc, symbols)
        if nac["unit_conversion_factor"] != 14.4:
            raise ValueError("Unknown NIMS NAC conversion factor")
        parent = path.name.removesuffix(suffix)
        row = dict(
            id="nims:" + parent,
            parent_id=parent,
            source="nims",
            source_path=path.relative_to(root).as_posix(),
            source_sha256=sha256(path),
            source_version=doc["phono3py"]["version"],
            axes=AXES,
            frame="primitive_cartesian",
            symbols=symbols,
            masses=[s["mass"] for s in points],
            positions=(abc @ lattice).tolist(),
            cell=lattice.tolist(),
            primitive_matrix=doc.get("primitive_matrix", np.eye(3).tolist()),
            nac_factor=14.4,
            material_id=None,
            task_id=None,
            flags=[],
            excluded=[],
            qc={},
            functional="PBE",
            is_hubbard_u=False,
            gap_eV=None,
            uncertainty=None,
            functional_provenance="NIMS phono3py 103-compound PBE release",
            born=nac["born_effective_charge"],
            eps_inf=nac["dielectric_constant"],
        )
        if parent in {
            "wurtzite-GaSb",
            "wurtzite-InAs",
            "wurtzite-InN",
            "wurtzite-InSb",
        }:
            row["flags"].append("check_cross_polymorph_nac_and_gap")
        validate_labels(row)
        yield row


def outcar_probe(raw):
    """Validate signs, order and flattening against independently parsed OUTCARs."""
    result = {}
    for path in sorted(raw.glob("mp_outcar_*.jsonl.gz")):
        if path.name not in ASSETS:
            continue
        with gzip.open(path, "rb") as f:
            for line in f:
                if b"DFPT Dielectric" not in line:
                    continue
                obj = json.loads(line)
                if obj["state"] != "successful":
                    continue
                calc = obj["calcs_reversed"][0]["output"]
                z = calc.get("outcar", {}).get("born")
                if z is None:
                    z = (calc.get("dielectric") or {}).get("born_charges")
                if z is not None:
                    result[mpid(obj["task_id"])] = z
    if "mp-1140142" not in result:
        raise ValueError("Missing asymmetric space group 9 OUTCAR reference")
    return result


def site_symmetry(row, abc, tol=2e-4):
    """Check site tensors against space-group operations, without symmetrizing."""
    lattice = np.array(row["cell"]).T
    numbers = np.array([atomic_numbers[s] for s in row["symbols"]])
    symmetry = spglib.get_symmetry((lattice.T, abc, numbers), symprec=tol)
    if not symmetry:
        row["excluded"].append("symmetry_unresolved")
        return
    # Fractional coordinates in a torus. Refuse ambiguous nearby images.
    images = (
        abc @ symmetry["rotations"].transpose(0, 2, 1)
        + symmetry["translations"][:, None]
    )
    d, idx = cKDTree(abc % 1, boxsize=1.0).query(images % 1, k=2)
    order = idx[..., 0]
    delta = images - abc[order]
    if (
        maxabs((delta - np.rint(delta)) @ lattice.T) > 2 * tol
        or np.min(d[..., 1]) < tol
        or np.any(numbers[order] != numbers)
        or not np.all(np.sort(order) == np.arange(len(numbers)))
    ):
        row["excluded"].append("ambiguous_symmetry")
        return
    z = np.array(row["born"])
    r = (lattice @ symmetry["rotations"] @ np.linalg.inv(lattice))[:, None]
    residual = maxabs(r @ z @ r.swapaxes(-1, -2) - z[order])
    row["qc"].update(n_symmetry_ops=len(r), site_symmetry_max=residual)
    if residual > 0.05 + 0.02 * maxabs(z):
        row["excluded"].append("site_symmetry_residual")


def mace_frames(data):
    # The upstream writer explicitly flattens row-major, not ASE 3x3 special keys.
    stream = io.StringIO(data.decode())
    while count := stream.readline():
        header = stream.readline()
        if "Properties=species:S:1:pos:R:3:REF_forces:R:3:REF_becs:R:9 " not in header:
            raise ValueError("Unexpected MACE columns")

        def tensor(name):
            a = np.fromstring(
                re.search(rf' {name}="([^"]*)"', " " + header)[1], sep=" "
            )
            return checked(a, (9,), name).reshape(3, 3)

        n = int(count)
        lines = [stream.readline().split() for _ in range(n)]
        x = checked([s[1:] for s in lines], (n, 15), "MACE atom columns")
        yield dict(
            material_id=mpid(re.search(r" material_id=(\S+)", header)[1]),
            task_id=mpid(re.search(r" dielectric_task_id=(\S+)", header)[1]),
            symbols=[s[0] for s in lines],
            positions=x[:, :3].tolist(),
            cell=tensor("Lattice").tolist(),
            born=x[:, 6:].reshape(n, 3, 3),
            eps_inf=tensor("REF_epsilon_static"),
            eps_ion=tensor("REF_epsilon_ionic"),
            eps_total=tensor("REF_epsilon_total"),
            polar=tensor("REF_polarizability"),
        )


def join_task(row, task, origin):
    """Compare raw *task* outputs directly. Never substitute IEEE endpoint tensors."""
    reasons = row["excluded"]
    qc = row["qc"]
    out = task["output"]
    qc["is_stopped"] = out["outcar"]["is_stopped"]
    if qc["is_stopped"] is not False:
        reasons.append("task_stopped_or_unknown")
    sites = out["structure"]["sites"]
    lattice = np.asarray(out["structure"]["lattice"]["matrix"])
    abc = np.array([s["abc"] for s in sites])
    if (
        row["symbols"] != [s["label"] for s in sites]
        or maxabs(lattice - row["cell"]) > 1e-8
    ):
        reasons.append("task_lattice_or_order")
    else:
        delta = row["positions"] @ np.linalg.inv(lattice) - abc
        qc["task_position_max_A"] = maxabs((delta - np.rint(delta)) @ lattice)
        if qc["task_position_max_A"] > 1e-7:
            reasons.append("task_geometry_mismatch")
        else:
            row.update(positions=(abc @ lattice).tolist(), cell=lattice.tolist())
            site_symmetry(row, abc)
    for label, key in (("eps_inf", "epsilon_static"), ("eps_ion", "epsilon_ionic")):
        raw = checked(out[key], (3, 3), key)
        qc["archive_vs_task_" + label] = maxabs(row[label] - raw)
        if not np.allclose(row[label], raw, atol=1e-7, rtol=1e-8):
            reasons.append("task_frame_mismatch_" + label)
    if not np.allclose(
        row.pop("polar") + np.eye(3), row["eps_inf"], atol=1e-7, rtol=1e-8
    ):
        reasons.append("polarizability_mismatch")
    if origin is None:
        reasons.append("unconfirmed_origin")
    else:
        row["snapshot_material_id"] = origin["material_id"]
        row["warnings"] = origin["warnings"]
        qc["archive_vs_ieee_electronic"] = maxabs(row["eps_inf"] - origin["electronic"])
        if (
            row["material_id"] != origin["material_id"]
            or len(sites) != origin["nsites"]
        ):
            reasons.append("origin_id_or_count_mismatch")
    inp = task["input"]
    incar = json.loads(inp["incar"])
    hubbard = bool(incar.get("LDAU", False))
    pseudo = inp["potcar_spec"]
    method = "PBE+U" if hubbard else "PBE"
    if (
        not incar.get("LEPSILON")
        or task["task_type"] != "DFPT Dielectric"
        or not pseudo
        or any("PAW_PBE" not in p["titel"] for p in pseudo)
        or task["run_type"] != ("GGA+U" if hubbard else "GGA")
    ):
        reasons.append("unresolved_method")
        method = "unknown"
        if task["run_type"] != ("GGA+U" if hubbard else "GGA"):
            hubbard = None
    if out["is_metal"]:
        reasons.append("metal")
    row.update(
        run_type=task["run_type"],
        functional=method,
        is_hubbard_u=hubbard,
        gap_eV=out["bandgap"],
        incar=incar,
        potcar_spec=pseudo,
        total_magnetization=out["outcar"]["total_magnetization"],
        task_source={key: task[key] for key in ("part", "row_group", "row")},
    )


def read_mp(root, raw):
    tasks, origins, probe = task_metadata(raw), snapshot(raw), outcar_probe(raw)
    if len(origins) != 7332:
        raise ValueError("Incorrect MP origin count")
    with zipfile.ZipFile(raw / ZIP) as archive:
        data = archive.read(AGGREGATE)
    seen = set()
    for idx, row in enumerate(mace_frames(data)):
        mid, tid = row["material_id"], row["task_id"]
        if (mid, tid) in seen:
            raise ValueError(f"Duplicate MACE pair {mid}/{tid}")
        seen.add((mid, tid))
        row.update(
            id=f"mace:{mid}:{tid}",
            source="mace_mp",
            source_version="resubmitted",
            parent_id=mid,
            axes=AXES,
            frame="vasp_task_cartesian",
            source_path=(raw / ZIP).relative_to(root).as_posix(),
            source_sha256=ASSETS[ZIP][1],
            source_index=idx,
            flags=[],
            excluded=[],
            qc={},
            uncertainty=None,
            functional_provenance="MP core/tasks delta 9, verified VASP INCAR and POTCAR titles",
            masses=[float(atomic_masses[atomic_numbers[s]]) for s in row["symbols"]],
        )
        if tid in probe:
            z = np.array(probe[tid])
            if z.shape != row["born"].shape or maxabs(z - row["born"]) > 1e-7:
                raise ValueError(f"OUTCAR and MACE axis/sign mismatch for {tid}")
            row["qc"]["nested_outcar_verified"] = True
        join_task(row, tasks[tid], origins.get(tid))
        validate_labels(row)
        yield row


def census(rows):
    usable = [r for r in rows if r["split"] != "quarantine"]
    return dict(
        records=len(rows),
        sites=sum(len(r["symbols"]) for r in rows),
        usable_records=len(usable),
        usable_sites=sum(len(r["symbols"]) for r in usable),
        functional=dict(Counter(r["functional"] for r in rows)),
        usable_functional=dict(Counter(r["functional"] for r in usable)),
        present={k: sum(r[k] is not None for r in rows) for k in LABELS},
        missing={k: sum(r[k] is None for r in rows) for k in LABELS},
        usable_labels={k: sum(r["masks"][k] for r in usable) for k in LABELS},
        born_skew_gt_0_01=sum(r["qc"]["born_skew_max"] > 0.01 for r in rows),
        max_asr_sum_norm=max(r["qc"]["asr_sum_norm"] for r in rows),
        excluded_by_qc=sum(bool(r["excluded"]) for r in rows),
        excluded_reasons=dict(Counter(x for r in rows for x in r["excluded"])),
        flags=dict(Counter(x for r in rows for x in r["flags"])),
    )


def write_json(path, data, indent=None):
    text = json.dumps(
        data, sort_keys=True, separators=(",", ":"), indent=indent, allow_nan=False
    )
    temporary = path.with_suffix(".json.tmp")
    temporary.write_bytes(text.encode("utf8"))
    temporary.replace(path)
    return sha256(path)


def prepare(root):
    root = root.resolve()
    output = root / "08_dielectric_response"
    raw = output / "raw"
    fetch_assets(raw)
    bench = load_matbench(raw)
    nims = list(read_nims(root))
    print(f"{len(nims)} NIMS parents, {len(bench)} Matbench targets", flush=True)
    mp = list(read_mp(root, raw))
    print(f"{len(mp)} MP tasks audited, indexing Scheme B...", flush=True)
    rows = nims + mp
    if (
        len(nims),
        len(mp),
        sum(len(r["symbols"]) for r in nims),
        sum(len(r["symbols"]) for r in mp),
    ) != (103, 5274, 272, 89208):
        raise ValueError("Incomplete input census")
    splits = build_splits(root, raw, rows, bench)
    with zipfile.ZipFile(raw / ZIP) as archive:
        digest = hashlib.sha256(archive.read(AGGREGATE)).hexdigest()
    hashes = {
        name: sha256(raw / name)
        for name in (
            *ASSETS,
            "matbench_dielectric.json.gz",
            "matbench_v0.1_validation.json",
            "dielectric_tasks.json",
        )
    }
    hashes[AGGREGATE] = digest
    hashes.update({r["source_path"]: r["source_sha256"] for r in nims})
    hashes["manifest_dielectric.json"] = write_json(
        output / "manifest_dielectric.json", rows
    )
    hashes["matbench_dielectric.json"] = write_json(
        output / "matbench_dielectric.json", bench
    )
    summary = dict(
        schema_version=1,
        axes=AXES,
        sha256=hashes,
        urls={k: url for k, (url, _) in ASSETS.items()},
        counts=census(rows),
        nims=census(nims),
        mace_mp=census(mp),
        aggregate_duplicate_pairs=0,
        matbench_folds=dict(Counter(r["fold"] for r in bench)),
        split_audit=splits,
        frame_audit=dict(
            task_joined=len(mp),
            completed_outcars=sum(r["qc"]["is_stopped"] is False for r in mp),
            origin_id_and_count_matched=sum(
                not set(r["excluded"])
                & {"unconfirmed_origin", "origin_id_or_count_mismatch"}
                for r in mp
            ),
            max_archive_vs_task={
                key: max(r["qc"]["archive_vs_task_" + key] for r in mp)
                for key in ("eps_inf", "eps_ion")
            },
            max_archive_vs_task_positions_A=max(
                r["qc"]["task_position_max_A"] for r in mp
            ),
            different_from_ieee_gt_1e_6=sum(
                r["qc"].get("archive_vs_ieee_electronic", 0) > 1e-6 for r in mp
            ),
            signed_nested_outcar_comparisons=sum(
                r["qc"].get("nested_outcar_verified", False) for r in mp
            ),
            independent_finite_field_labels=0,
        ),
        thresholds=dict(
            gap_eV=MIN_GAP,
            mean_asr=MAX_ASR_MEAN,
            symmetry_tol_A=2e-4,
            site_symmetry_abs_plus_rel=[0.05, 0.02],
            epsilon_skew_abs_plus_rel=[1e-6, 0.01],
            ionic_softening=500,
            total_atol=2e-7,
            total_rtol=1e-7,
        ),
        scope="Raw response labels only. Unknown gaps and untested dynamical stability are not evidence of insulation. "
        "Out-of-fold head transfer cannot undo upstream pretraining. Do not tune on test.",
    )
    checksum = write_json(output / "summary_dielectric.json", summary, indent=2)
    (output / "SHA256SUMS").write_bytes(
        "".join(
            f"{sha256(output / name)}  {name}\n"
            for name in (
                "manifest_dielectric.json",
                "summary_dielectric.json",
                "matbench_dielectric.json",
            )
        ).encode()
    )
    print(
        json.dumps(
            {
                "summary_sha256": checksum,
                "counts": summary["counts"],
                "split_audit": splits,
                "frame_audit": summary["frame_audit"],
            },
            indent=2,
        )
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help="Path to public_epc_databases containing the frozen Scheme B manifest",
    )
    prepare(parser.parse_args().root)
