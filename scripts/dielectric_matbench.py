"""Pin both the official Matbench v0.1 labels and the original five ID partitions."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

SOURCES = (
    (
        "https://ml.materialsproject.org/projects/matbench_dielectric.json.gz",
        "83befa09bc2ec2f4b6143afc413157827a90e5e2e42c1eb507ccfa01bf26a1d6",
    ),
    (
        "https://raw.githubusercontent.com/materialsproject/matbench/main/matbench/matbench_v0.1_validation.json",
        "94c17bc3dac32c67d33d69289927a5fec174497e74bbc47293e23d3d147e9a6d",
    ),
)


def _fetch(raw: Path, url: str, digest: str) -> bytes:
    path = raw / url.rsplit("/", 1)[-1]
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(url) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Matbench SHA-256 mismatch at {path}")
    if not path.exists():
        path.write_bytes(data)
    return data


def load_matbench(raw: Path) -> list[dict]:
    raw.mkdir(parents=True, exist_ok=True)
    table = json.loads(gzip.decompress(_fetch(raw, *SOURCES[0])))
    partitions = json.loads(_fetch(raw, *SOURCES[1]))["splits"]["matbench_dielectric"]
    ids = [f"mb-dielectric-{i:04d}" for i in range(1, 4765)]
    if (
        table["columns"] != ["structure", "n"]
        or len(table["data"]) != len(ids)
        or table["index"] != list(range(len(ids)))
    ):
        raise ValueError("Unexpected dielectric dataset order")
    fold_by_id = {}
    for i in range(5):
        split = partitions[f"fold_{i}"]
        test = set(split["test"])
        if (
            test & fold_by_id.keys()
            or set(split["train"]) != set(ids) - test
            or len(split["train"]) + len(split["test"]) != len(ids)
        ):
            raise ValueError(f"Inconsistent Matbench fold {i}")
        fold_by_id.update(dict.fromkeys(test, i))
    if fold_by_id.keys() != set(ids):
        raise ValueError("Incomplete Matbench test coverage")

    records = []
    for key, (structure, n) in zip(ids, table["data"]):
        sites = structure["sites"]
        if any(len(s["species"]) != 1 or s["species"][0]["occu"] != 1 for s in sites):
            raise ValueError(f"Disordered site in {key}")
        records.append(
            dict(
                id=key,
                symbols=[s["species"][0]["element"] for s in sites],
                positions=[s["xyz"] for s in sites],
                cell=structure["lattice"]["matrix"],
                n=n,
                fold=fold_by_id[key],
            )
        )
    return records
