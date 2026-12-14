"""Pinned MP sources and selective range reader for the task provenance join."""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ZIP = "MACE-Field-MP-Dielectrics.zip"
AGGREGATE = "MP-Dielectrics-filtered.extxyz"
CORE = "https://materialsproject-parsed.s3.amazonaws.com/core/tasks/"
ASSETS = {
    ZIP: (
        "https://github.com/mdi-group/2025-04-mace-field/releases/download/resubmitted/"
        + ZIP,
        "b58ac226a9d4bc8d59e92eec2333383a64759b0ac42df9baf60e4526ca56f964",
    ),
    "mp_dielectric.parquet": (
        "https://materialsproject-build.s3.amazonaws.com/collections/dielectric/version=2026-09-28/"
        "part-00000-f078b9b8-0518-4085-8979-f1d2b01c5d4d-c000.zstd.parquet",
        "e7ce0a5cd6266845934a7c279f86094caac456974ad30c96ee535766df32099c",
    ),
    "task_delta.json": (
        CORE + "_delta_log/00000000000000000009.json",
        "c5d2d8a0992439c5ff31be28f9f492b2bb8511bc173ede0abf9d7e6d8533c744",
    ),
    "mp_outcar_low_symmetry.jsonl.gz": (
        "https://materialsproject-parsed.s3.amazonaws.com/tasks_atomate2/format=jsonl/"
        "nelements=2/symmetry_number=9/dt=2011-05-12-21-09-42-000000.jsonl.gz",
        "d1d0630d2eb20c92e5c44e4dd6f44ee7f9eb34114fc1d0d5cac1f63568a3373a",
    ),
    "mp_outcar_sample.jsonl.gz": (
        "https://materialsproject-parsed.s3.amazonaws.com/tasks_atomate2/format=jsonl/"
        "nelements=3/symmetry_number=121/dt=2011-05-13-23-58-29-000000.jsonl.gz",
        "1602db28347301bd5cc77d6bdfb772dca43ae1d1685bb9d04442df7e9504401f",
    ),
    "mp_matbench_overlap.csv": (
        "https://raw.githubusercontent.com/mdi-group/2025-04-mace-field/main/scripts/Dielectrics/"
        "MP-Dielectrics-filtered-vs-matbench-dielectric-overlap.csv",
        "4b2f034ffcc552a7224150af2c34f860a9ac9366869eaa2338191591e2a946d3",
    ),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_assets(raw):
    raw.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in ASSETS.items():
        path = raw / name
        if not path.exists():
            response = requests.get(url)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != expected:
                raise ValueError(f"Unexpected SHA-256 for {url}")
            path.write_bytes(response.content)
        if sha256(path) != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")


def mpid(value):
    """Preserve the caller's material vs task namespace, normalize the number only."""
    value = str(value).lower().removeprefix("mp-")
    if value.isdigit():
        return f"mp-{int(value)}"
    if not re.fullmatch("[a-z]+", value):
        raise ValueError(f"Invalid MP ID {value!r}")
    number = 0
    for char in value:
        number = 26 * number + ord(char) - ord("a")
    return f"mp-{number}"


def snapshot(raw):
    import pyarrow.parquet as pq

    cols = [
        "nsites",
        "material_id",
        "origins",
        "deprecated",
        "warnings",
        "electronic",
        "ionic",
        "total",
    ]
    rows = pq.read_table(raw / "mp_dielectric.parquet", columns=cols).to_pylist()
    result = {}
    for row in rows:
        if row["deprecated"]:
            continue
        (task,) = [o["task_id"] for o in row["origins"] if o["name"] == "dielectric"]
        key = mpid(task)
        if key in result:
            raise ValueError(f"Duplicate dielectric origin {key}")
        result[key] = {k: v for k, v in row.items() if k != "origins"}
        result[key]["material_id"] = mpid(row["material_id"])
    return result


class RangedParquet(io.RawIOBase):
    """Fetch only the selected parquet column chunks and footer, with exact range validation."""

    def __init__(self, obj, cache):
        self.size = obj["size"]
        self.url = CORE + obj["path"]
        self.pos = 0
        self.session = requests.Session()
        self.cache = cache / obj["path"]
        self.cache.mkdir(parents=True, exist_ok=True)

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def tell(self):
        return self.pos

    def readable(self):
        return True

    def seekable(self):
        return True

    def read(self, size=-1):
        start = self.pos
        end = min(start + size, self.size) if size >= 0 else self.size
        if start >= end:
            return b""
        name = self.cache / f"{start}_{end}"
        if not name.exists():
            for attempt in range(4):
                try:
                    r = self.session.get(
                        self.url, headers={"Range": f"bytes={start}-{end - 1}"}
                    )
                    r.raise_for_status()
                    span = r.headers.get("Content-Range")
                    if (
                        span != f"bytes {start}-{end - 1}/{self.size}"
                        or len(r.content) != end - start
                    ):
                        raise ValueError(f"Bad range {span}")
                    name.write_bytes(r.content)
                    break
                except requests.RequestException:
                    if attempt == 3:
                        raise
        self.pos = end
        return name.read_bytes()


def gather_tasks(raw, selected):
    import pyarrow.parquet as pq

    objects = [
        x["add"]
        for x in map(json.loads, (raw / "task_delta.json").read_text().splitlines())
        if "add" in x
    ]
    cache = raw / "task_ranges"
    cols = [
        "calc_type",
        "task_type",
        "run_type",
        "input.incar",
        "input.potcar_spec.list.element.titel",
        "input.potcar_spec.list.element.hash",
        "output.bandgap",
        "output.is_metal",
        "output.epsilon_static",
        "output.epsilon_ionic",
        "output.outcar.total_magnetization",
        "output.outcar.is_stopped",
        "output.structure.lattice.matrix",
        "output.structure.sites.list.element.label",
        "output.structure.sites.list.element.abc",
    ]

    def scan(obj):
        source = RangedParquet(obj, cache)
        pqfile = pq.ParquetFile(source)
        matches = []
        for rg in range(pqfile.num_row_groups):
            result = pqfile.read_row_group(rg, columns=["task_id"])
            ids = [mpid(i) for i in result["task_id"].to_pylist()]
            hits = [(idx, value) for idx, value in enumerate(ids) if value in selected]
            if hits:
                matches.append((obj, rg, hits))
        return matches

    def extract(matched):
        obj, rg, hits = matched
        pqfile = pq.ParquetFile(RangedParquet(obj, cache))
        table = pqfile.read_row_group(rg, columns=cols)
        rows = table.take([i for i, _ in hits]).to_pylist()
        print(f"{obj['path'][:10]} group {rg}: {len(hits)} tasks", flush=True)
        return [
            (tid, dict(row, part=obj["path"], row_group=rg, row=i))
            for (i, tid), row in zip(hits, rows, strict=True)
        ]

    with ThreadPoolExecutor(max_workers=6) as pool:
        matched = [m for groups in pool.map(scan, objects) for m in groups]
        print(f"{len(matched)} row groups with selected MP origins", flush=True)
        pairs = [pair for rows in pool.map(extract, matched) for pair in rows]
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate MP task IDs")
    return result


def task_metadata(raw):
    target = raw / "dielectric_tasks.json"
    if not target.exists():
        fetch_assets(raw)
        with zipfile.ZipFile(raw / ZIP) as archive:
            tasks = re.findall(
                rb" dielectric_task_id=(mp-[0-9]+)", archive.read(AGGREGATE)
            )
        selection = {x.decode() for x in tasks} | set(snapshot(raw))
        metadata = gather_tasks(raw, selection)
        target.write_text(
            json.dumps(metadata, sort_keys=True, allow_nan=False), encoding="utf8"
        )
    if (
        sha256(target)
        != "b092c65427cb64d1928b1bba7be36ad91a26c51e4c40fc898f58ec93188feaa9"
    ):
        raise ValueError("MP core task projection checksum mismatch")
    return json.loads(target.read_text(encoding="utf8"))


if __name__ == "__main__":
    import sys

    print(len(task_metadata(Path(sys.argv[1]))))
