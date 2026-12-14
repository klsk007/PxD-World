"""Offline QC, connected components and pinned local census tests."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from ase.build import bulk
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from dielectric_mp_tasks import mpid
from dielectric_splits import (
    Components,
    audit,
    fingerprint,
    link_structures,
    near,
    resolve,
)
from prepare_dielectric_dataset import DEFAULT_ROOT, validate_labels


def test_normalization_and_components():
    assert mpid("mp-aaaaaczy") == mpid("czy") == "mp-2026"
    assert mpid("MP-000002026") == "mp-2026"
    with pytest.raises(ValueError):
        mpid("mp-x4")
    graph = Components()
    link_structures(
        graph,
        [
            {"id": "a", "material_id": "mp-czy"},
            {"id": "b", "material_id": "mp-2026", "task_id": "mp-2010"},
            {"id": "c", "task_id": "2010"},
            {"id": "d", "task_id": "mp-2026"},
        ],
    )
    assert graph.find("a") == graph.find("b") == graph.find("c")
    assert graph.find("a") != graph.find("d")
    assert resolve(["a"], {"train", "test"}) == ("quarantine", "trunk_conflict")
    assert resolve(["a"], {"train"}, True, True)[0] == "quarantine"
    assert resolve(["a"], set(), True, True)[0] == "test"


def test_periodic_fingerprint_on_primitive_conventional_and_rotated_repeats():
    def obj(a):
        return dict(
            symbols=a.get_chemical_symbols(), positions=a.positions, cell=a.cell.array
        )

    prim = bulk("MgO", "rocksalt", a=4.25)
    repeated = bulk("MgO", "rocksalt", a=4.25, cubic=True).repeat((2, 1, 1))[::-1]
    repeated.rotate(47, "x", rotate_cell=True)
    repeated.translate([5.4, 0.3, -11.3])
    repeated.set_cell([[1, 1, 0], [0, 1, 0], [0, 0, -1]] @ repeated.cell)
    a, b = fingerprint(obj(prim)), fingerprint(obj(repeated))
    np.testing.assert_allclose(a[1], b[1], atol=1e-12, rtol=0)
    assert near(a, b)
    repeated.positions[0, 1] += 0.05
    assert near(a, fingerprint(obj(repeated)))
    repeated.set_cell(2 * repeated.cell, scale_atoms=True)
    assert not near(a, fingerprint(obj(repeated)))
    zb = bulk("SiC", "zincblende", a=4.36)
    wz = bulk("SiC", "wurtzite", a=4.36 / np.sqrt(2))
    assert not near(fingerprint(obj(zb)), fingerprint(obj(wz)))


def test_independent_qc_masks_and_skew():
    z = np.array([[1.0, 0.0, 0.5], [-0.8, 2.0, 0.1], [0.0, 0.0, 3.0]])

    def frame(**kw):
        r = dict(
            symbols=["Mg", "O"],
            flags=[],
            qc={},
            excluded=[],
            gap_eV=None,
            born=np.array([z, -z]),
            eps_inf=3 * np.eye(3),
        )
        r.update(kw)
        validate_labels(r)
        return r

    r = frame()
    assert r["qc"]["born_skew_max"] == 0.8
    assert r["masks"] == dict(born=True, eps_inf=True, eps_ion=False, eps_total=False)
    np.testing.assert_array_equal(r["born"][0], z)
    assert frame(born=None)["masks"]["eps_inf"]
    assert "eps_inf_roundoff" in frame(eps_inf=(1 - 1e-7) * np.eye(3))["flags"]
    assert (
        "inconsistent_total"
        in frame(eps_total=np.eye(3), eps_ion=np.eye(3))["excluded"]
    )
    assert frame(eps_inf=-np.eye(3))["excluded"]
    assert frame(gap_eV=0.01)["excluded"]
    assert frame(born=np.array([z, z]))["excluded"]
    with pytest.raises(ValueError):
        frame(eps_inf=np.full((3, 3), np.nan))


def test_local_artifacts_are_consistent():
    out = DEFAULT_ROOT / "08_dielectric_response"
    if not out.exists():
        pytest.skip("Requires local public database")
    for line in (out / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == expected
    rows = json.loads((out / "manifest_dielectric.json").read_bytes())
    info = json.loads((out / "summary_dielectric.json").read_bytes())
    mb = json.loads((out / "matbench_dielectric.json").read_bytes())
    assert len(mb) == 4764 and set(r["fold"] for r in mb) == set(range(5))
    assert Counter(r["source"] for r in rows) == {"nims": 103, "mace_mp": 5274}
    assert info["split_audit"]["mp_id_overlap"] == {"train": 179, "val": 18, "test": 25}
    assert info["frame_audit"]["origin_id_and_count_matched"] == 5221
    assert info["frame_audit"]["completed_outcars"] == 5274
    assert info["mace_mp"]["born_skew_gt_0_01"] == 3885
    assert info["nims"]["missing"]["eps_ion"] == 103
    assert info["nims"]["sites"] == 272
    assert info["mace_mp"]["sites"] == 89208
    s = next(r for r in rows if r["task_id"] == "mp-1140142")
    assert s["qc"]["nested_outcar_verified"]
    assert s["born"][0][0][1] == 1.70478 and s["born"][0][1][0] == 0.08666
    by_material = {r["material_id"]: r for r in rows if r["source"] == "mace_mp"}
    assert "eps_inf_roundoff" in by_material["mp-18310"]["flags"]
    assert "eps_inf_unphysical" in by_material["mp-556005"]["excluded"]
    assert "asr_mean_gt_0.05" in by_material["mp-10161"]["excluded"]
    for transfer in (False, True):
        audit(rows, transfer)
        key = "transfer_split" if transfer else "split"
        assert Counter(r[key] for r in rows) == info["split_audit"][key]["counts"]
        exposure = "transfer_trunk_splits" if transfer else "trunk_splits"
        assert info["split_audit"][key]["matbench_trunk_exposed"] == sum(
            "train" in r[exposure] for r in mb
        )
