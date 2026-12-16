"""Local response training, data isolation and range separation checks."""

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from ase import Atoms
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_dielectric_response import AXES, DATABASE, _base_deltas, main, select_records
from pxd_epc import PxDEPCConfig, PxDEPCModel, build_crystal_graph
from pxd_epc._polar import long_range_forces
from pxd_epc._response_residual import HarmonicResidual, NimsHarmonic
from pxd_epc.dielectric import PxDUniResponseModel


@pytest.fixture(scope="module", autouse=True)
def _cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def _record(key, split):
    identity = torch.eye(3)
    return dict(
        id=key,
        group_id=key,
        transfer_group_id=key,
        parent_id=key,
        source="mace_mp",
        split=split,
        transfer_split=split,
        masks=dict(born=True, eps_inf=True),
        axes=AXES,
        frame="vasp_task_cartesian",
        symbols=["Mg", "O"],
        cell=(5 * identity).tolist(),
        positions=[[0.0, 0.0, 0.0], [1.9, 0.2, -0.1]],
        gap_eV=2.0,
        is_hubbard_u=False,
        functional="PBE",
        matbench_test_folds=[],
        born=torch.stack([2 * identity, -2 * identity]).tolist(),
        eps_inf=(3 * identity).tolist(),
    )


def test_component_exclusion_and_leakage():
    a, b = _record("a", "train"), _record("b", "train")
    b["group_id"] = "a"
    a["matbench_test_folds"] = [1]
    kw = dict(split="split", fold=1, stage="A", limit=None, seed=42)
    splits, excluded = select_records([a, b], **kw)
    assert splits["train"] == [] and excluded["matbench_test_relative"] == 2
    b["split"] = "test"
    with pytest.raises(ValueError, match="Leakage"):
        select_records([a, b], **kw)
    # Chemistry components can be coarser than the main connected groups.
    a.update(transfer_group_id="chem", transfer_matbench_test_folds=[1])
    b.update(transfer_group_id="chem", transfer_matbench_test_folds=[])
    kw["split"] = "transfer_split"
    splits, excluded = select_records([a, b], **kw)
    assert excluded["matbench_test_relative"] == 2
    a["transfer_split"] = "quarantine"
    kw["fold"] = None
    splits, excluded = select_records([a, b], **kw)
    assert excluded["quarantine"] == 1 and splits["train"][0]["group_id"] == "chem"


@pytest.mark.parametrize("variant", ["onsite", "bond", "geometry", "preflow"])
def test_train_and_score_frozen_heads(tmp_path, variant):
    torch.manual_seed(142)
    base, head = tmp_path / "base.pt", tmp_path / "head.pt"
    PxDEPCModel(PxDEPCConfig(flow_steps=1, enable_dos_head=False)).double().save_checkpoint(base)
    original = hashlib.sha256(base.read_bytes()).digest()
    rows = [_record(k, s) for k, s in zip("abcde", ["train", "train", "val", "val", "test"])]
    rows[1]["masks"]["born"] = False
    rows[1]["born"] = None
    rows[3].update(is_hubbard_u=True, functional="PBE+U", eps_inf=None)
    rows[3]["masks"]["eps_inf"] = False
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(rows), encoding="utf8")
    cli = ["--base-ckpt", str(base), "--manifest", str(path)]
    report = main(cli + ["--variant", variant, "--output", str(head)])
    metrics = report["val"]["summary"]
    for k in ("born_0e_mae", "born_1e_rmse", "born_2e_mae", "born_rmse", "asr_raw", "eps_inf_mae"):
        assert k in metrics["all"]
    assert "eps_inf_mae" in metrics["PBE"] and "eps_inf_mae" not in metrics["PBE+U"]
    assert "test" not in report
    assert metrics["all"]["asr_sum"]["value"] < 1e-13
    assert hashlib.sha256(base.read_bytes()).digest() == original
    loaded = PxDUniResponseModel.from_checkpoint(head, base)
    assert loaded.metadata["train_ids"] == ["a", "b"] and loaded.metadata["val_ids"] == ["c", "d"]
    assert loaded.variant == variant and loaded.residual is None
    assert not loaded.base.training and not any(p.requires_grad for p in loaded.base.parameters())
    evaluate = cli + ["--evaluate", "val", "--response-ckpt", str(head)]
    assert main(evaluate)["val"] == report["val"]
    with pytest.raises(ValueError, match="lineage"):
        main(evaluate + ["--split", "transfer_split"])


@pytest.mark.parametrize("variant", ["onsite", "bond", "geometry", "preflow"])
def test_cached_stage_a_matches_uncached_multi_epoch(tmp_path, variant):
    torch.manual_seed(2026)
    base = tmp_path / "base.pt"
    PxDEPCModel(PxDEPCConfig(flow_steps=1, enable_dos_head=False)).double().save_checkpoint(base)
    rows = [_record(k, s) for k, s in zip("abcd", ["train", "train", "val", "val"])]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(rows), encoding="utf8")
    common = [
        "--base-ckpt",
        str(base),
        "--manifest",
        str(path),
        "--variant",
        variant,
        "--tensor-product",
        "--epochs",
        "3",
        "--lr-schedule",
        "cosine",
    ]
    head_cached = tmp_path / "head_cached.pt"
    head_uncached = tmp_path / "head_uncached.pt"
    rep_cached = main(common + ["--output", str(head_cached)])
    rep_uncached = main(common + ["--no-cache-features", "--output", str(head_uncached)])
    assert rep_cached["epochs"] == rep_uncached["epochs"]
    assert rep_cached["val"] == rep_uncached["val"]
    m_cached = PxDUniResponseModel.from_checkpoint(head_cached, base)
    m_uncached = PxDUniResponseModel.from_checkpoint(head_uncached, base)
    for k, v in m_cached.state_dict().items():
        assert torch.equal(v, m_uncached.state_dict()[k]), f"Mismatch in {k}"


def test_local_harmonic_adapter_conservation():
    torch.manual_seed(33)
    atoms = Atoms(
        "GaN2", positions=[[0, 0, 0], [2, 0.3, 0.8], [-1.0, 1.0, 0.4]], cell=[10] * 3, pbc=True
    )
    graph = build_crystal_graph(atoms, dtype=torch.float64)
    adapter = HarmonicResidual().double()
    with torch.no_grad():
        adapter.spring[-1].weight.normal_()
    u = torch.randn_like(graph.pos).requires_grad_(True)
    energy = adapter(graph, u)
    assert abs(float(energy.detach())) > 1e-4
    force = -torch.autograd.grad(energy, u, create_graph=True)[0]
    assert float(force.sum(0).abs().max().detach()) < 1e-13
    rotation = torch.linalg.cross(graph.pos, torch.ones_like(graph.pos))
    assert abs(float(adapter(graph, rotation).detach())) < 1e-25
    torch.testing.assert_close(adapter(graph, 2 * u + 3), 4 * energy, rtol=1e-14, atol=1e-14)
    force.square().sum().backward()
    assert torch.isfinite(adapter.spring[0].weight.grad).all()


def test_no_validation_fallback_and_scalar_transfer(tmp_path):
    base, head = tmp_path / "base.pt", tmp_path / "response.pt"
    PxDEPCModel(PxDEPCConfig(flow_steps=0)).save_checkpoint(base)
    rows = [_record("a", "train"), _record("v", "val")]
    rows[1]["matbench_test_folds"] = [4]
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(rows), encoding="utf8")
    bench = [dict(rows[1], n=2.5, fold=4, trunk_splits=["train"])]
    bench_path = tmp_path / "matbench_dielectric.json"
    bench_path.write_text(json.dumps(bench), encoding="utf8")
    cli = ["--base-ckpt", str(base), "--manifest", str(path), "--matbench-fold", "4"]
    trained = main(cli + ["--variant", "geometry", "--output", str(head)])
    assert trained["selection"] == "fixed final epoch, no validation"
    assert trained["val"]["records"] == []
    score = main(cli + ["--evaluate", "test", "--response-ckpt", str(head), "--eval-matbench"])
    assert "abstain" in score["test"] and score["matbench"]["known_trunk_train_count"] == 1
    row = score["matbench"]["records"][0]
    assert score["matbench"]["metrics"]["n_mae"] == abs(row["prediction"] - 2.5)


def test_paired_retained_response_matches_total_force_difference():
    torch.manual_seed(7)
    base = PxDEPCModel(PxDEPCConfig(flow_steps=1, cutoff=3.0)).double().eval()
    model = PxDUniResponseModel(base, variant="geometry", residual=True).eval()
    with torch.no_grad():
        model.residual.spring[-1].bias.fill_(0.3)
    atoms = Atoms("MgO", positions=[[0.0, 0.0, 0.0], [1.8, 0.2, 0.1]], cell=[6] * 3, pbc=True)
    eq = build_crystal_graph(atoms, cutoff=3.0, dtype=torch.float64)
    displacement = torch.zeros_like(eq.pos)
    displacement[0, 0] = 0.01
    pair = SimpleNamespace(atoms=atoms, u=displacement.unsqueeze(0))
    profile, meta = dict(graph_seconds=0.0, graphs=0), {}
    delta = _base_deltas(model, pair, profile, meta, check_steps=True)[0]
    assert meta["max_base_force_at_reference"] > 1e-8
    assert len(meta["base_step_checks"]) == 3 and delta.norm() > 1e-8
    displaced = atoms.copy()
    displaced.positions += displacement.numpy()
    end = build_crystal_graph(displaced, cutoff=3.0, dtype=torch.float64)
    identity = torch.eye(3, dtype=torch.float64)
    tensors = torch.stack([identity, -identity]), 3 * identity

    def force(graph):
        return model.forward_graph(graph, regime="insulator", reference=eq, tensors=tensors)[
            "forces"
        ]

    total = force(end) - force(eq)
    lr = long_range_forces(displacement, eq.pos, eq.cell, *tensors)
    u = displacement.requires_grad_()
    residual = -torch.autograd.grad(model.residual(eq, u), u)[0]
    torch.testing.assert_close(total - delta - lr, residual, rtol=0, atol=1e-13)


def test_nims_stage_b_fit(tmp_path):
    pytest.importorskip("phonopy")
    raw = DATABASE.parent / "03_nims_phonondb_vasp" / "raw"
    if not raw.is_dir():
        pytest.skip("Local NIMS harmonic files absent")
    rows = []
    for name, split in [("rocksalt-MgO", "train"), ("rocksalt-RbF", "val")]:
        path = raw / (name + "_phono3py_params.yaml.xz")
        h = NimsHarmonic(path)
        row = _record(name, split)
        row.update(
            symbols=h.primitive.get_chemical_symbols(),
            positions=h.primitive.positions.tolist(),
            cell=h.cell.tolist(),
            born=h.born.tolist(),
            eps_inf=h.eps_inf.tolist(),
            source="nims",
            frame="primitive_cartesian",
            gap_eV=None,
            source_path=str(path),
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        rows.append(row)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(rows), encoding="utf8")
    base, a, b = (tmp_path / name for name in ("base.pt", "a.pt", "b.pt"))
    PxDEPCModel(PxDEPCConfig(flow_steps=0, cutoff=3.0, g_cutoff=1.0)).double().save_checkpoint(base)
    cli = ["--base-ckpt", str(base), "--manifest", str(manifest)]
    main(cli + ["--output", str(a), "--variant", "geometry"])
    report = main(
        cli
        + [
            "--stage",
            "B",
            "--response-ckpt",
            str(a),
            "--output",
            str(b),
            "--tol-k",
            "0.0001",
            "--g-cut",
            "1.2",
            "--short-range",
            "independent",
        ]
    )
    val = report["val"]["records"][0]
    assert val["sites"] == 512 and val["displacements"] == 2
    assert val["small_cell"]["sites"] == 64 and val["small_cell"]["displacements"] == 2
    for source in ("predicted", "reference"):
        assert len(val[source]["standing_waves"]) == 9
        assert source + "_ifc_eV_A2_rmse" in val["metrics"]
        assert "phi_ref" in val[source]["gamma"]
        assert source + "_phi_pred_gamma_k_size_max" in val["metrics"]
    loaded = PxDUniResponseModel.from_checkpoint(b, base)
    assert loaded.independent_residual and loaded.g_cut == 1.2
    assert torch.count_nonzero(loaded.residual.spring[-1].weight)
