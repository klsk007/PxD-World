"""CPU diagnostics for klsk007/PxD-EPC 2863351. Does not modify the checkout.

Run with the repository's standalone test dependencies and spglib installed.
Usage: python verify_release.py path/to/PxD-EPC --output observations.json
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from unittest.mock import patch

import ase
import e3nn
import numpy as np
import torch
from ase import Atoms
from ase.io import read, write
from torch import nn

sys.dont_write_bytecode = True


def h2(length=6.0, bond=1.0):
    return Atoms("H2", positions=[[0, 0, 0], [bond, 0, 0]], cell=[length]*3, pbc=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stale_checkpoint(tmp):
    """Real CLI flow, POSCARs, JSON, training, validation, and final evaluation."""
    import run_hydride_ablation as abl
    from pxd_epc import PxDEPCConfig, PxDEPCModel
    from pxd_epc.trainer import load_samples_from_manifest

    torch.manual_seed(1)
    frames = []
    for i, split in enumerate(["train", "val", "test"]):
        name = split + ".vasp"
        write(tmp / name, h2(bond=0.9 + i * 0.1), format="vasp")
        forces = [[0.2, 0, 0], [-0.2, 0, 0]]
        if split == "val":
            forces[0][0] = None  # valid JSON null within an otherwise well-shaped label
        frames.append(dict(id=split, structure=name, forces=forces, split=split))
    manifest = tmp / "frames.json"
    manifest.write_text(json.dumps(frames, allow_nan=False), encoding="utf-8")
    labels = load_samples_from_manifest(manifest)
    ckpt = tmp / "arm1_eqv3_only.pt"
    PxDEPCModel(PxDEPCConfig(eqv3_train_mode="top_blocks")).save_checkpoint(
        ckpt, extra=dict(epoch=77)
    )
    old_sha = digest(ckpt)
    argv = ["run_hydride_ablation.py", "--manifest", str(manifest), "--out-dir",
            str(tmp), "--arms", "1", "--device", "cpu", "--epochs", "1"]
    try:
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            abl.main()
    except (RuntimeError, ValueError) as exc:
        return dict(rejection=str(exc), checkpoint_unchanged=old_sha == digest(ckpt),
                    published_result=(tmp / "res_arm1.json").is_file())
    raw = (tmp / "res_arm1.json").read_text(encoding="utf-8")
    res = json.loads(raw)
    hist = res["epoch_history"]
    return dict(json_null_became_nan=bool(np.isnan(labels[1].forces[0, 0])),
                validation_force_mae_is_nan=math.isnan(hist[0]["val_force_mae"]),
                training_epochs=len(hist), selected_epoch=res["selected_epoch"],
                eval_split=res["eval_split"], checkpoint_unchanged=old_sha == digest(ckpt),
                reported_sha_matches_old=res["checkpoint_sha256"] == old_sha,
                reported_test_mae_meV_A=res["force_mae_meV_A"],
                actual_last_epoch_test_mae_meV_A=res["final_epoch_eval"]["force_mae_meV_A"])


def sample_checks():
    from pxd_epc import PxDEPCModel
    from pxd_epc.trainer import AsymmetricEPCTrainer, EPCTrainConfig, HydrideSample
    from run_hydride_ablation import strip_chgcar_targets

    torch.manual_seed(20)
    bad = HydrideSample("bad-shapes", h2(), forces=np.zeros(3), stress=np.zeros(1))
    model = PxDEPCModel()
    tr = AsymmetricEPCTrainer(model, [bad], EPCTrainConfig(epochs=1))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loss = tr.step_sample(bad.sample_id)["loss"]
    result = dict(malformed_force_and_stress_loss=loss, broadcast_warnings=[
        str(w.message) for w in caught if "broadcast" in str(w.message)])
    only_rho = HydrideSample("rho-only", h2(), deform_density=np.ones((3, 3, 3)))
    model = PxDEPCModel()
    for mod in (model.bridge, model.decoder, model.epc_head, model.dos_head):
        mod.requires_grad_(False)
    tr = AsymmetricEPCTrainer(model, strip_chgcar_targets([only_rho], keep_dos=False),
        EPCTrainConfig(epochs=1, density_weight=0., delta_density_weight=0.,
                       dos_weight=0., anchor_weight=0., flow_straight_weight=0., flow_ke_weight=0.))
    try:
        tr.step_sample(only_rho.sample_id)
        result["arm1_rho_only"] = "accepted"
    except RuntimeError as exc:
        result["arm1_rho_only"] = str(exc)
    return result


def pairs():
    from pxd_epc import PxDEPCModel
    from pxd_epc.trainer import HydrideSample
    from run_hydride_ablation import evaluate_full_benchmark

    torch.manual_seed(20)
    m = PxDEPCModel().eval()
    a = h2()
    f = np.array([[0.4, 0., 0.], [-0.4, 0., 0.]])
    ref = HydrideSample("A_100GPa_ref", a, forces=f)
    b = a.copy()
    b.set_cell([7., 6., 6.], scale_atoms=False)
    result = {}
    for k, atoms, force in (("identity", a.copy(), f), ("permuted", a[[1, 0]], f[[1, 0]]),
                            ("changed_cell_same_cartesian", b, f)):
        val = HydrideSample("A_100GPa_mode_03", atoms, forces=force, ref_id=ref.sample_id, split="val")
        try:
            bench = evaluate_full_benchmark(m, [ref, val])
        except ValueError as exc:
            result[k] = {"rejection": str(exc)}
            continue
        mode = bench["optical_mode_decomposition"][0]
        result[k] = {key: mode[key] for key in ("disp_norm_A", "k_mode_dft_eV_A2", "k_mode_pred_eV_A2")}
        result[k]["delta_force_mae_meV_A"] = bench["delta_force_mae_meV_A"]
    return result


def selection():
    """Control only step metrics, validation trajectory and writes. Use the original fit loop."""
    from pxd_epc import PxDEPCModel
    from pxd_epc.trainer import AsymmetricEPCTrainer, EPCTrainConfig, HydrideSample

    result = {}
    for metric in ("force", "joint"):
        result[metric] = {}
        for rho in (False, True):
            torch.manual_seed(42)
            model = PxDEPCModel()
            frames = [HydrideSample("train", h2(), energy=-1.,
                      deform_density=np.ones((3, 3, 3)) if rho else None)]
            tr = AsymmetricEPCTrainer(model, frames, EPCTrainConfig(
                epochs=2, select_metric=metric, density_weight=5. if rho else 0.,
                delta_density_weight=12. if rho else 0.))
            scores = [dict(val_force_mae=0.019, val_density_pct=3.),
                      dict(val_force_mae=0.020, val_density_pct=1.)]
            with patch.object(tr, "step_sample", return_value={"loss": 1.}), \
                 patch.object(tr, "evaluate_validation", side_effect=scores), \
                 patch.object(model, "save_checkpoint") as save, \
                 contextlib.redirect_stdout(io.StringIO()):
                tr.fit(save_path="unused.pt")
            result[metric]["with_rho" if rho else "without_rho"] = save.call_args.kwargs["extra"]["epoch"]
    return result


def derivatives():
    from pxd_epc import PxDEPCConfig, PxDEPCModel, build_crystal_graph

    torch.manual_seed(66)
    m = PxDEPCModel(PxDEPCConfig(epc_use_latent=False, flow_steps=0)).double().train()
    with torch.no_grad():
        m.epc_head.bond_out.weight.normal_(0, 0.25)
    a = Atoms("H2", positions=[[0, 0, 0], [1, .3, 0]], cell=[7]*3, pbc=True)
    g = build_crystal_graph(a, dtype=torch.float64)
    g.pos.requires_grad_(True)
    holder = []
    hook = m.backbone.register_forward_pre_hook(lambda module, args: holder.append(args[1]))
    try:
        o = m.forward_graph(g, decompose_forces=True, compute_stress=False)
    finally:
        hook.remove()

    def px(y, x):
        v = torch.autograd.grad(y, x, retain_graph=True, allow_unused=True)[0]
        return None if v is None else v[0, 0].item()

    def displaced(d):
        b = a.copy()
        b.positions[0, 0] += d
        return m.forward_graph(build_crystal_graph(b, dtype=torch.float64), decompose_forces=True)

    step = 1e-5
    plus, minus = displaced(step), displaced(-step)
    result = dict(external_dFx_dx=px(o["forces"][0, 0], g.pos), step_A=step)
    for key in ("forces", "forces_epc_direct", "forces_coeff_feedback", "forces_latent_electronic"):
        y = o[key][0, 0]
        result[key] = dict(value_eV_A=y.item(), internal_dFx_dx=px(y, holder[0]),
                           central_difference=(plus[key][0, 0] - minus[key][0, 0]).item() / (2*step))
    return result


def eqv3_storage(tmp):
    """Isolate serialization and CLI policy. No real EqV3 inference is involved."""
    from pxd_epc import PxDEPCConfig, PxDEPCModel, cli

    class ScalarBackbone(nn.Module):
        def __init__(self, train_mode, **kw):
            super().__init__()
            self.model = nn.Linear(1, 1, bias=False)
            nn.init.ones_(self.model.weight)
            self.model.requires_grad_(train_mode != "frozen")

    base = tmp / "base.bin"
    base.write_bytes(b"scalar backbone")
    tuned = tmp / "tuned.pt"
    frozen = tmp / "frozen.pt"
    result = {}
    with patch("pxd_epc.model.EqV3DifferentiableBackbone", ScalarBackbone):
        cfg = PxDEPCConfig(backbone_type="eqv3", eqv3_train_mode="top_blocks", flow_steps=2)
        m = PxDEPCModel(cfg, eqv3_checkpoint=base)
        result["initial"] = m.backbone.model.weight.item()
        with torch.no_grad():
            m.backbone.model.weight.fill_(2.)
        m.save_checkpoint(tuned)
        n = PxDEPCModel.from_checkpoint(tuned, eqv3_checkpoint=base,
                                        config_overrides={"eqv3_train_mode": "frozen"})
        result["after_loading_frozen"] = n.backbone.model.weight.item()
        n.save_checkpoint(frozen)
        state = torch.load(frozen, map_location="cpu", weights_only=True)
        result["frozen_has_eqv3_finetuned"] = "eqv3_finetuned" in state
        r = PxDEPCModel.from_checkpoint(frozen, eqv3_checkpoint=base)
        result["after_resave_and_restore"] = r.backbone.model.weight.item()
        with patch.object(cli, "load_samples_from_manifest", return_value=[]), \
             patch.object(cli, "AsymmetricEPCTrainer") as trainer, \
             contextlib.redirect_stdout(io.StringIO()):
            cli.train_main(["--manifest", "unused", "-o", str(tmp / "unused.pt"),
                            "--resume-ckpt", str(tuned), "--device", "cpu", "--eqv3", str(base),
                            "--eqv3-mode", "frozen", "--flow-steps", "4"])
            passed = trainer.call_args.kwargs["model"]
            result["cli_requested"] = dict(mode="frozen", flow_steps=4)
            result["cli_got"] = dict(mode=passed.config.eqv3_train_mode,
                flow_steps=passed.config.flow_steps, trainable=passed.backbone.model.weight.requires_grad)
    return result


def legacy(tmp, repo):
    from pxd_epc import PxDEPCConfig, PxDEPCModel, build_crystal_graph

    torch.manual_seed(310)
    m = PxDEPCModel(PxDEPCConfig(epc_use_latent=True)).eval()
    with torch.no_grad():
        m.epc_head.onsite_out.weight.normal_(0, 0.1)
    a = Atoms("SH3", scaled_positions=[[0, 0, 0], [.5, .02, 0], [0, .5, -.03], [.01, 0, .5]],
              cell=[3.1] * 3, pbc=True)
    g = build_crystal_graph(a)
    def energy(model):
        return model.eval().forward_graph(g, compute_forces=False)["energy"].item()

    p = tmp / "legacy.pt"
    m.save_checkpoint(p)
    payload = torch.load(p, map_location="cpu", weights_only=True)
    del payload["config"]["epc_use_latent"]
    torch.save(payload, p)
    wrong = PxDEPCModel(PxDEPCConfig(epc_use_latent=False))
    wrong.load_epc_checkpoint(p)
    orig = energy(m)
    result = dict(original_eV=orig, abs_direct_difference_eV=abs(energy(wrong) - orig),
                  abs_from_checkpoint_difference_eV=abs(energy(PxDEPCModel.from_checkpoint(p)) - orig))
    payload["config"]["epc_use_latent"] = True
    for key in ("standalone_backbone", "dos_head"):
        torch.save({k: v for k, v in payload.items() if k != key}, p)
        try:
            result["missing_" + key] = [energy(PxDEPCModel.from_checkpoint(p)) for _ in range(2)]
        except ValueError as exc:
            result["missing_" + key] = str(exc).replace(str(p), "legacy.pt")
    real = repo / "checkpoints" / "PxD-ERC-Hyd81.pt"
    if real.exists() and real.stat().st_size > 1024:
        actual = torch.load(real, map_location="cpu", weights_only=True)
        result["Hyd81_metadata_only"] = dict(sha256=digest(real),
            has_epc_use_latent="epc_use_latent" in actual["config"], has_provenance="provenance" in actual)
    return result


def hyd81_storage(tmp, repo):
    """Use the release tensors. Stand-ins hold only their named slots, with no neural computation."""
    from pxd_epc import PxDEPCModel

    archive = repo / "checkpoints" / "PxD-ERC-Hyd81.pt"
    if not archive.exists() or archive.stat().st_size < 1024:
        return {"skipped": "Hyd81 not available"}
    state = torch.load(archive, map_location="cpu", weights_only=True)
    tuned = state["eqv3_finetuned"]

    def shell(tensors, trainable=False):
        root = nn.Module()
        for key, tensor in tensors.items():
            names = key.split(".")
            node = root
            for name in names[:-1]:
                if name not in node._modules:
                    node.add_module(name, nn.Module())
                node = node._modules[name]
            node.register_parameter(names[-1], nn.Parameter(torch.zeros_like(tensor),
                                    requires_grad=trainable and tensor.is_floating_point()))
        return root

    class ShellBackbone(nn.Module):
        def __init__(self, train_mode, **kwargs):
            super().__init__()
            self.model = shell(tuned, trainable=train_mode != "frozen")
            self.potcar_ref = shell(state["potcar_ref"])

    stub = tmp / "placeholder"
    stub.write_bytes(b"placeholder, no production backbone or decoder")
    result = dict(archive_sha256=digest(archive), saved_keys=len(tuned),
                  saved_elements=sum(t.numel() for t in tuned.values()))
    with patch("pxd_epc.model.EqV3DifferentiableBackbone", ShellBackbone), \
         patch("pxd_epc.model.EdenMultipoleDecoderWrapper", lambda _: shell(state["decoder"])):
        for mode in ["top_blocks", "frozen"]:
            m = PxDEPCModel.from_checkpoint(archive, eqv3_checkpoint=stub, eden_yaml_path=stub,
                                            config_overrides={"eqv3_train_mode": mode})
            loaded = m.backbone.model.state_dict()
            path = tmp / (mode + "_shell.pt")
            m.save_checkpoint(path)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            re_saved = payload.get("eqv3_finetuned", {})
            result[mode] = dict(identical_after_load=sum(torch.equal(loaded[k], v) for k, v in tuned.items()),
                                keys_resaved=len(re_saved),
                                identical_resaved=sum(k in re_saved and torch.equal(re_saved[k], v)
                                                      for k, v in tuned.items()))
    return result


def isolated_atom():
    from pxd_epc import PxDEPCModel, build_crystal_graph

    m = PxDEPCModel().eval().requires_grad_(False)
    g = build_crystal_graph(Atoms("H", positions=[[0., 0., 0.]], cell=[5.]*3, pbc=True))
    result = dict(normal=m.forward_graph(g)["forces"].tolist())
    try:
        result["decomposed"] = m.forward_graph(g, decompose_forces=True)["forces"].tolist()
    except RuntimeError as exc:
        result["decomposed"] = str(exc)
    return result


def distances(tmp):
    """Check generated POSCAR files only. No POTCAR or VASP job required."""
    import generate_hydride_vasp_suite as gen

    result = {}
    for seed in (20261211, 320):
        root = tmp / str(seed)
        argv = ["generate_hydride_vasp_suite.py", "--out-dir", str(root), "--seed", str(seed),
                "--potcar-dir", str(tmp / "no-potcars")]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
            gen.main()
        minima = {}
        for p in sorted(root.rglob("POSCAR")):
            d = read(p, format="vasp").get_all_distances(mic=True)
            np.fill_diagonal(d, np.inf)
            minima[p.parent.relative_to(root).as_posix()] = float(d.min())
        result[str(seed)] = dict(n=len(minima), min_A=min(minima.values()),
            below_078_A={k: v for k, v in minima.items() if v < 0.78})
    return result


def skew():
    from ase.geometry import find_mic
    from pxd_epc import PxDEPCModel
    from pxd_epc.trainer import HydrideSample
    import run_hydride_ablation as abl
    torch.manual_seed(20)
    cell = [[6, 0, 0], [3, 3 * np.sqrt(3), 0], [0, 0, 6]]
    a = Atoms("HeH", scaled_positions=[[0, 0, 0], [0, 0, 0.25]], cell=cell, pbc=True)
    b = a.copy()
    b.positions[1] += np.array([0.49, 0.48, 0.0]) @ a.cell.array
    df = np.array([[-1., 0, 0], [1., 0, 0]])
    ref = HydrideSample("A_100GPa_ref", a, forces=np.zeros_like(df))
    val = HydrideSample("A_100GPa_mode_03", b, forces=df, ref_id=ref.sample_id, split="val")
    u, _ = find_mic(b.positions - a.positions, a.cell, a.pbc)
    candidates = [(b.positions[1] - a.positions[1]) - np.array([i, j, k]) @ a.cell.array
                  for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)]
    assert np.allclose(min(candidates, key=np.linalg.norm), u[1])
    check = {"ase_and_enumeration_disp_A": float(np.linalg.norm(u)),
             "ase_and_enumeration_k_eV_A2": float(-np.sum(df * u) / np.sum(u*u))}
    try:
        res = abl.evaluate_full_benchmark(PxDEPCModel().eval(), [ref, val])
        mode = res["optical_mode_decomposition"][0]
        check.update(repo_disp_A=mode["disp_norm_A"], repo_k_eV_A2=mode["k_mode_dft_eV_A2"])
    except ValueError as exc:
        check["rejected"] = str(exc)
    return check


def groups():
    import run_hydride_ablation as abl
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        frames = []
        for k, split in enumerate(["train", "val"]):
            poscar = "H%d.vasp" % k
            atoms = Atoms("H2", positions=[[0, 0, 0], [0.85 + .1*k, 0, 0]], cell=[6]*3, pbc=True)
            write(tmp / poscar, atoms, format="vasp")
            frames.append(dict(id=("AB"[k] + "_100GPa_ref"), structure=poscar,
                               forces=[[.2, 0, 0], [-.2, 0, 0]], split=split))
        manifest = tmp / "manifest.json"
        manifest.write_text(json.dumps(frames), encoding="utf8")
        check = {}
        for flags in (["--test-groups"], ["--test-groups", "B_100GPa"]):
            out = tmp / ("out%d" % len(flags))
            args = ["run_hydride_ablation.py", "--manifest", str(manifest), "--out-dir", str(out),
                    "--arms", "0", "--device", "cpu"] + flags
            try:
                with patch.object(sys, "argv", args), contextlib.redirect_stdout(io.StringIO()):
                    abl.main()
                check[" ".join(flags)] = json.loads((out / "res_arm0.json").read_text(encoding="utf8"))["eval_split"]
            except (ValueError, SystemExit) as exc:
                check[" ".join(flags)] = "rejected: " + str(exc)
        return check


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    repo = args.repo.resolve()
    sys.path[:0] = [str(repo / "src"), str(repo / "scripts")]
    torch.set_num_threads(2)
    git = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, capture_output=True)
    result = dict(environment=dict(commit=git.stdout.strip(), python=sys.version.split()[0],
        torch=str(torch.__version__), e3nn=e3nn.__version__, numpy=np.__version__, ase=ase.__version__))
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        cases = {"stale_checkpoint": lambda: stale_checkpoint(tmp), "sample_checks": sample_checks,
                 "pairs": pairs, "selection": selection, "derivatives": derivatives,
                 "eqv3_scalar_stub": lambda: eqv3_storage(tmp), "legacy": lambda: legacy(tmp, repo),
                 "hyd81_storage_shells": lambda: hyd81_storage(tmp, repo),
                 "isolated_atom": isolated_atom, "distances": lambda: distances(tmp),
                 "skew": skew, "groups": groups}
        for name, case in cases.items():
            print("Checking", name, flush=True)
            try:
                result[name] = case()
            except Exception as exc:
                result[name] = dict(error=type(exc).__name__, detail=str(exc).replace(str(tmp), "<tmp>"))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Wrote", args.output.name)


if __name__ == "__main__":
    main()
