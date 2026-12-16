"""Regression checks for frozen-trunk dielectric fitting and force fine-tuning."""

from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
import lzma
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from unittest.mock import patch
import weakref

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
from pxd_epc import build_crystal_graph, variational_scf
from pxd_epc.backbone import EqV3DifferentiableBackbone
from pxd_epc.trainer import AsymmetricEPCTrainer, EPCTrainConfig
from pxd_world import PxDWorldModel
from test_variational_electric_enthalpy import D, FIELD, _graph, _model
from train_dielectric_response import AXES, _atoms
from _variational_nims import load_nims


@pytest.fixture(scope="module", autouse=True)
def _small_matrix_threads():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(previous)


def test_external_scale_keeps_zero_field_screening_bit_identical():
    m, g = _model(heads=False), _graph()
    layer = m.scf_layer
    wp = layer.w_p.detach().clone()
    assert torch.equal(layer.w_p_field, wp)

    def predict():
        return (
            m.forward_graph(g, compute_stress=True),
            m.linear_dielectric_response(g)["eps_inf_scf"],
            *(
                m.forward_graph(g, external_field=FIELD, disable_screening=off)["macroscopic_dipole"]
                for off in (False, True)
            ),
        )

    before = predict()
    with torch.no_grad():
        layer.w_p_field.mul_(3)
    after = predict()
    assert torch.equal(layer.w_p, wp)
    for key in ("energy", "forces", "stress", "charges", "dipoles_cart"):
        assert torch.equal(before[0][key], after[0][key]), key
    for a, b in zip(before[1:], after[1:]):
        assert (a - b).abs().max() > 1e-8


def test_external_scale_checkpoint_migration_both_loaders(tmp_path):
    m = _model(bond=False, heads=False)
    old, early, new = [tmp_path / f"{s}.pt" for s in ("scf", "early", "field")]
    # A deliberately non-default scale catches cloning before weight restoration.
    with torch.no_grad():
        m.scf_layer.w_p.mul_(2)
    m.save_checkpoint(old)
    state = torch.load(old, map_location="cpu", weights_only=True)
    assert state["scf_version"] == "PxD-SCF-v1"
    assert "w_p_field" not in state["scf_layer"] and m.scf_layer.w_p_field is None
    wp = state["scf_layer"]["w_p"]
    config = replace(m.scf_layer.config, enable_bond_dipole=True)
    upgraded = PxDWorldModel.from_checkpoint(old, scf_config=config)
    assert torch.equal(upgraded.scf_layer.w_p_field, wp)
    upgraded.attach_dielectric_heads()
    with torch.no_grad():
        upgraded.scf_layer.w_p_field.add_(0.035)
    upgraded.save_checkpoint(new)
    state = torch.load(new, map_location="cpu", weights_only=True)
    assert state["scf_version"] == "PxD-SCF-Field-v1"
    scale = state["scf_layer"].pop("w_p_field")
    torch.save(state, early)
    for path, expected in ((new, scale), (early, wp), (old, None)):
        from_disk = PxDWorldModel.from_checkpoint(path)
        m.load_epc_checkpoint(path)
        for model in (from_disk, m):
            layer = model.scf_layer
            assert torch.equal(layer.w_p, wp)
            if expected is None:
                assert layer.w_p_field is None and "w_p_field" not in layer.state_dict()
            else:
                assert torch.equal(layer.w_p_field, expected)
                assert layer.w_p.data_ptr() != layer.w_p_field.data_ptr()
        for name, value in from_disk.state_dict().items():
            assert torch.equal(value, m.state_dict()[name]), name
    m.load_epc_checkpoint(old, scf_config=config)
    assert torch.equal(m.scf_layer.w_p_field, wp)


def test_frozen_trial_vjps_and_live_response():
    m, g = _model(), _graph()
    m.base.requires_grad_(False)
    # Count the three unsplit trial VJPs on the standard autograd path.
    m.use_frozen_backbone_jvp = False
    with (
        patch.object(m.base, "forward_graph", wraps=m.base.forward_graph) as trunk,
        patch.object(torch.autograd, "grad", wraps=torch.autograd.grad) as vjp,
    ):
        cache = m.build_frozen_trial_cache(g)
        assert trunk.call_count == 1 and vjp.call_count == 3
        assert set(cache) == {"h_1", "s_1", "coeff", "screening", "dipoles_cart", "born_trial_dipole"}
        assert set(cache["screening"]) == {"phi", "field_cart", "k_tf"}
        for value in {**cache, **cache["screening"]}.values():
            if isinstance(value, torch.Tensor):
                assert not value.requires_grad and value.grad_fn is None

        vjp.reset_mock()
        full = m.linear_dielectric_response(g, create_graph=True)
        count = vjp.call_count
        vjp.reset_mock()
        z = cache["born_trial_dipole"]
        live = m.linear_dielectric_response(g, precomputed_born_trial=z, create_graph=True)
        assert trunk.call_count == 3 and vjp.call_count == count - 3
    assert full.keys() == live.keys()
    for key, value in full.items():
        torch.testing.assert_close(value, live[key], rtol=0, atol=0, msg=key)
    for response in (full, live):
        m.zero_grad(set_to_none=True)
        (response["eps_inf"].sum() + response["born"].square().sum()).backward()
        grad = m.scf_layer.w_p_field.grad
        assert grad is not None and grad.abs().max() > 0
        if response is full:
            expected = grad.clone()
        else:
            assert torch.equal(grad, expected)

    for bad in (z.tolist(), z[:1], z.to(torch.complex128), z * float("nan"), z + float("inf")):
        with pytest.raises(ValueError, match="precomputed_born_trial"):
            m.linear_dielectric_response(g, precomputed_born_trial=bad)
    m.base.requires_grad_(True)
    with pytest.raises(ValueError, match="precomputed_born_trial"):
        m.linear_dielectric_response(g, precomputed_born_trial=z, create_graph=True)


@pytest.mark.parametrize("heads", [False, True])
def test_cached_permittivity_is_exact_and_differentiable(heads):
    m, g = _model(heads=heads), _graph()
    m.base.requires_grad_(False)
    cache = m.build_frozen_trial_cache(g)
    live = m.linear_dielectric_response(g)
    with (
        patch.object(m.base, "forward_graph", side_effect=AssertionError("trunk rerun")),
        patch.object(variational_scf, "_pcg_solve", wraps=variational_scf._pcg_solve) as pcg,
    ):
        pred = m.linear_dielectric_response_cached(g, cache, create_graph=True)
        assert pcg.call_count == 3
    assert live.keys() == pred.keys()
    for key in ("eps_inf", "eps_inf_scf", "eps_inf_bg", "born_trial_dipole", "born_bg"):
        assert (live[key] - pred[key]).abs().max() < 1e-13, key
    (pred["eps_inf"].sum() + pred["born"].square().sum()).backward()
    for p in (m.scf_layer.w_p_field, m.scf_layer.field_bond.weight, m.scf_layer.w_p):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0


def _nims_record(root, name, split, length):
    """CsCl-type two-site cell, harmonic force difference, non-zero DFT residual."""
    eye = torch.eye(3, dtype=D)
    cell = dict(
        lattice=(length * eye).tolist(),
        points=[
            dict(symbol="Mg", coordinates=[0.0] * 3, mass=24.305),
            dict(symbol="O", coordinates=[0.5] * 3, mass=15.999),
        ],
    )
    nac = dict(
        born_effective_charge=torch.stack((0.25 * eye, -0.25 * eye)).tolist(),
        dielectric_constant=(4 * eye).tolist(),
    )
    f0 = torch.tensor([[0.003, 0.001, 0.0], [-0.003, -0.001, 0.0]], dtype=D)
    singles = []
    for site in (1, 2):
        for sign in (1, -1):
            u = 0.02 * sign * eye[0]
            df = (2 * site - 3) * 2 * torch.stack((u, -u))
            singles.append(dict(atom=site, displacement=u.tolist(), forces=(f0 + df).tolist()))
    # The same-atom cancellation is a separate calculation at R(0).
    cancellation = dict(atom=1, displacement=singles[1]["displacement"], forces=f0.tolist())
    pairs = [dict(singles[0], paired_with=[cancellation]), singles[2]]
    data = dict(
        phono3py=dict(symmetry_tolerance=1e-5),
        unit_cell=cell,
        primitive_cell=cell,
        phonon_primitive_cell=cell,
        supercell=cell,
        phonon_supercell=cell,
        nac=nac,
        supercell_matrix=eye.long().tolist(),
        phonon_supercell_matrix=eye.long().tolist(),
        phonon_displacements=singles,
        displacement_pairs=pairs,
    )
    path = root / "03_nims_phonondb_vasp" / "raw" / f"{name}_phono3py_params.yaml.xz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with lzma.open(path, "wt", encoding="utf8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)
    return dict(
        id=f"nims:{name}",
        parent_id=name,
        group_id=name,
        split=split,
        source="nims",
        source_path=str(path.relative_to(root)),
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        masks=dict(born=True, eps_inf=True),
        axes=AXES,
        frame="primitive_cartesian",
        symbols=["Mg", "O"],
        cell=cell["lattice"],
        positions=[[0.0] * 3, [length / 2] * 3],
        gap_eV=None,
        is_hubbard_u=False,
        functional="PBE",
        matbench_test_folds=[],
        born=nac["born_effective_charge"],
        eps_inf=nac["dielectric_constant"],
    )


def test_nims_reference_forces_and_provenance(tmp_path):
    row = _nims_record(tmp_path, "compound", "train", 2.15)
    args = SimpleNamespace(
        manifest=tmp_path / "08_dielectric_response" / "manifest_dielectric.json",
        split="split",
        nims_disps_per_compound=1,
    )
    (parent,) = load_nims([row], args, split="train")
    (frame,) = parent.frames
    assert frame.ref_id == parent.reference.sample_id
    assert parent.reference.forces[0].tolist() == [0.003, 0.001, 0.0]
    assert (frame.forces - parent.reference.forces)[0, 0] == pytest.approx(-0.04)
    with pytest.raises(ValueError, match="split"):
        load_nims([row], args, split="val")
    with pytest.raises(ValueError, match="explicit test"):
        load_nims([dict(row, split="test")], args, split="test")
    with (tmp_path / row["source_path"]).open("ab") as handle:
        handle.write(b"modified")
    with pytest.raises(ValueError, match="SHA"):
        load_nims([row], args, split="train")


@pytest.fixture
def force_pair(tmp_path):
    row = _nims_record(tmp_path, "pair", "train", 2.10)
    args = SimpleNamespace(
        manifest=tmp_path / "08_dielectric_response" / "manifest_dielectric.json",
        split="split",
        nims_disps_per_compound=1,
    )
    (parent,) = load_nims([row], args, split="train")
    # Break inversion symmetry so omitting the reference force gradient is detectable.
    for sample in (parent.reference, *parent.frames):
        sample.atoms.positions[1] += [0.035, -0.022, 0.013]
    return parent


@contextmanager
def _check_force_passes(model, *, two_pass=False, validation=False):
    """Trace graph construction and backward order without retaining any tensors."""
    forward = model.forward_graph
    events = []
    previous_force = None

    def observe(*args, **kwargs):
        nonlocal previous_force
        if (two_pass or validation) and previous_force is not None:
            assert previous_force() is None, "Previous endpoint still live at next forward"
        out = forward(*args, **kwargs)
        force = out["forces"]
        previous_force = weakref.ref(force)
        assert force.requires_grad == model.training
        if model.training:
            events.append("live")
            force.register_hook(lambda grad: events.append("backward"))
        else:
            events.append("eval")
        return out

    with patch.object(model, "forward_graph", new=observe):
        yield
    if validation:
        assert events == ["eval", "eval"]
    elif two_pass:
        assert events == ["eval", "live", "backward", "live", "backward"]
    else:
        assert events == ["live", "live", "backward", "backward"]


def _assert_paired_gradients(one, two):
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in one.scf_layer.parameters())
    for name, p in one.named_parameters():
        a, b = p.grad, two.get_parameter(name).grad
        if a is None or b is None:
            assert a is b, name
        else:
            assert a.dtype == b.dtype == D
            assert (a - b).abs().max() < 1e-13, name


@pytest.mark.parametrize("train_bridge", [False, True])
@pytest.mark.parametrize("precomputed", [False, True])
def test_frozen_backbone_jvp_dielectric_gradients(train_bridge, precomputed):
    graph = _graph()

    def run(enabled):
        model = _model()
        model.base.requires_grad_(False)
        model.bridge.requires_grad_(train_bridge)
        model.use_frozen_backbone_jvp = enabled
        z = None
        if precomputed:
            # A trainable bridge needs a live trial derivative, even when supplied separately.
            pos = graph.pos.detach().requires_grad_()
            trial = model.base.forward_graph(replace(graph, pos=pos), compute_forces=False)
            z = model._trial_born(
                trial["dipoles_cart"].sum(0), pos, higher=train_bridge, retain_graph=train_bridge,
            )

        reverse_modes = []
        dual_calls = 0

        def observe_backbone(module, args, output):
            nonlocal dual_calls
            if torch.autograd.forward_ad.unpack_dual(args[1]).tangent is not None:
                dual_calls += 1
            else:
                output[1][0].register_hook(lambda grad: reverse_modes.append(torch.is_grad_enabled()))

        with model.backbone.register_forward_hook(observe_backbone):
            response = model.linear_dielectric_response(graph, create_graph=True, precomputed_born_trial=z)
            (response["eps_inf"].square().mean() + response["born"].square().mean()).backward()
        if enabled:
            assert reverse_modes == [False] * (3 if precomputed else 6)
            assert dual_calls == (6 if train_bridge and not precomputed else 3)
            assert response["born_trial_dipole"].requires_grad == train_bridge
        else:
            assert any(reverse_modes) and dual_calls == 0
        modules = [model.scf_layer, model.born_head, model.eps_bg_head]
        if train_bridge:
            modules.append(model.bridge)
        for module in modules:
            assert any(p.grad is not None and p.grad.abs().max() > 0 for p in module.parameters())
        return model, response

    reference, expected = run(False)
    split, actual = run(True)
    for key in ("eps_inf", "born", "born_scf", "born_trial_dipole"):
        assert expected[key].dtype == actual[key].dtype == D
        assert (expected[key] - actual[key]).abs().max() < 1e-13, key
    _assert_paired_gradients(reference, split)


@pytest.mark.parametrize("two_pass_paired_atoms", [0, 1])
def test_frozen_backbone_jvp_paired_field_gradients(force_pair, two_pass_paired_atoms):
    ref, (frame,) = force_pair.reference, force_pair.frames
    frame.energy, frame.dos_ef = -1.0, 0.4
    frame.stress = torch.linspace(-0.01, 0.01, 6, dtype=D).numpy()
    frame.forces[0, 1] += 0.012
    model = _model()
    model.backbone.requires_grad_(False)
    assert model.use_frozen_backbone_jvp
    cfg = EPCTrainConfig(
        two_pass_paired_atoms=two_pass_paired_atoms,
        sadl_weight=0.01,
        sadl_demand=0.95,
        delta_force_weight=10.0,
        # Keep the same model weights and compare unclipped gradients.
        bridge_lr=0.0,
        decoder_lr=0.0,
        epc_lr=0.0,
        grad_clip=0.0,
    )
    forward = model.forward_graph
    ref_pos = _graph(ref.atoms).pos
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}

    def step(enabled):
        model.use_frozen_backbone_jvp = enabled
        trainer = AsymmetricEPCTrainer(model, [ref, frame], cfg, dtype=D)
        values = {}
        dual_calls = 0
        higher_order_vjps = []

        def fixed_field(graph, **kwargs):
            out = forward(graph, external_field=FIELD, field_ref_pos=ref_pos, **kwargs)
            if kwargs["compute_stress"]:
                for key in ("energy", "forces", "stress", "coeff", "delta_coeff_scf"):
                    values[key] = out[key].detach()
            return out

        def observe_backbone(module, args, output):
            nonlocal dual_calls
            if torch.autograd.forward_ad.unpack_dual(args[1]).tangent is not None:
                dual_calls += 1
            elif model.training and output[1][0].requires_grad:
                output[1][0].register_hook(lambda grad: higher_order_vjps.append(torch.is_grad_enabled()))

        with (
            patch.object(model, "forward_graph", new=fixed_field),
            model.backbone.register_forward_hook(observe_backbone),
            _check_force_passes(model, two_pass=bool(two_pass_paired_atoms)),
        ):
            metrics = trainer.step_sample(frame.sample_id, backward_inputs=tuple(trainable.values()))
        # Both live endpoints must use fwAD. The strained Born reference
        # may also require a separate backbone evaluation.
        assert dual_calls >= 2 if enabled else dual_calls == 0
        assert higher_order_vjps and any(higher_order_vjps) != enabled
        assert "stress" in values
        assert "delta_force_mae" in metrics
        assert min(metrics["sadl_polar_k_exc"], metrics["sadl_polar_k_tr"]) < metrics["sadl_polar_q"]
        for name, p in trainable.items():
            assert p.grad is not None, name
            values[name] = p.grad.detach().clone()
        return values

    expected = step(False)
    actual = step(True)
    assert expected.keys() == actual.keys()
    for key, value in expected.items():
        assert value.dtype == actual[key].dtype == D
        assert (value - actual[key]).abs().max() < 1e-13, key


def _eqv3_fixture(parity):
    """Exercise the EqV3 wrapper's real signed passes, hooks and shift without FairChem."""

    class Block(torch.nn.Linear):
        def forward(self, x):
            r = self.so3_rotation
            return super().forward(x * r.wigner) * r.wigner_inv

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList(Block(n, 128) for n in (3, 128, 128, 128))
            self.gradient_checkpointing_block_list = [0] * len(self.blocks)
            self.so3_rotation = SimpleNamespace()
            for block in self.blocks:
                block.so3_rotation = self.so3_rotation
            self.norm = torch.nn.Tanh()

        def forward(self, batch):
            # Like EqV3 edge frames, these random draws must agree during replay.
            x = (batch.pos @ batch.cell[0])[:, None, :] + torch.rand(len(batch.pos), 25, 3, dtype=D)
            # Stand in for the shared rotation tensors overwritten by the second signed pass.
            self.so3_rotation.wigner = 1 + 0.1 * batch.pos[:, None, :1]
            self.so3_rotation.wigner_inv = 1 - 0.1 * batch.pos[:, None, 1:2]
            for i, block in enumerate(self.blocks):
                if self.gradient_checkpointing_block_list[i]:
                    x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
                else:
                    x = block(x)
                x = x.sin()
            return {"energy": self.norm(x)[:, 0, 0].sum()}

    class Backbone(EqV3DifferentiableBackbone):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.model = Encoder()
            self.parity_vec = parity
            self.normalizers, self.elementrefs = {}, {}
            self.potcar_ref = torch.nn.Embedding(100, 1)
            self.configure_trainable("frozen")
            self.a2g = SimpleNamespace(convert=lambda atoms: atoms)

        def collate(self, data, otf_graph):
            def batch(device):
                return SimpleNamespace(
                    pos=torch.as_tensor(data[0].positions, device=device),
                    cell=torch.as_tensor(data[0].cell.array, device=device),
                )

            return SimpleNamespace(to=batch)

    return Backbone().double()


def test_checkpointed_eqv3_dielectric_replays_signed_rotations():
    graph = _graph()

    def run(checkpointed):
        model = _model()
        model.base.backbone = _eqv3_fixture(model.backbone.parity_vec)
        model.base.requires_grad_(False)
        model.use_frozen_backbone_jvp = checkpointed
        encoder = model.backbone.model
        encoder.gradient_checkpointing_block_list = [int(checkpointed)] * len(encoder.blocks)
        out = model.linear_dielectric_response(graph, create_graph=True)
        (out["eps_inf"].square().mean() + out["born"].square().mean()).backward()
        return model, out

    reference, expected = run(False)
    split, actual = run(True)
    for key in ("eps_inf", "born", "born_scf", "born_trial_dipole"):
        assert (expected[key] - actual[key]).abs().max() < 1e-13, key
    _assert_paired_gradients(reference, split)


@pytest.mark.parametrize("live_shift", [False, True])
def test_frozen_eqv3_stress_rng_and_energy_shift(live_shift):
    model, graph = _model(), _graph()
    model.base.backbone = _eqv3_fixture(model.backbone.parity_vec)
    model.backbone.potcar_ref.requires_grad_(live_shift)
    model.train()
    initial = torch.get_rng_state()

    def run(enabled):
        model.use_frozen_backbone_jvp = enabled
        model.zero_grad(set_to_none=True)
        torch.set_rng_state(initial)
        out = model.forward_graph(
            graph, compute_forces=False, compute_stress=True,
            external_field=FIELD, field_ref_pos=graph.pos * 0.99,
        )
        (out["energy"] + out["stress"].square().sum()).backward()
        shift = model.backbone.potcar_ref.weight.grad
        if live_shift:
            assert torch.equal(shift[:, 0], torch.bincount(graph.z, minlength=len(shift)))
        else:
            assert shift is None
            if enabled:
                assert not out["energy_base"].requires_grad
        values = {key: out[key].detach() for key in ("energy", "stress", "coeff", "delta_coeff_scf")}
        values.update({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
        return values, torch.get_rng_state()

    expected, rng = run(False)
    with patch.object(variational_scf.fwAD, "make_dual", wraps=variational_scf.fwAD.make_dual) as dual:
        actual, after = run(True)
    assert dual.called and torch.equal(rng, after)
    assert actual.keys() == expected.keys()
    for key in expected:
        assert (actual[key] - expected[key]).abs().max() < 1e-13, key


def test_frozen_backbone_jvp_bypasses_outer_derivatives_and_finetuning():
    model, graph = _model(heads=False), _graph()
    model.backbone.requires_grad_(False)
    with patch.object(variational_scf, "_FrozenBackbonePass", side_effect=AssertionError("unexpected split")):
        model.forward_graph(graph)  # evaluation
        model.linear_dielectric_response(graph, create_graph=False)
        model.train()
        model.forward_graph(graph, compute_forces=False)
        model.forward_graph(graph, decompose_forces=True)
        model.forward_graph(replace(graph, pos=graph.pos.clone().requires_grad_()))
        model.forward_graph(replace(graph, cell=graph.cell.clone().requires_grad_()), compute_stress=True)
        model.linear_dielectric_response(replace(graph, pos=graph.pos.clone().requires_grad_()))
        model.linear_dielectric_response(replace(graph, cell=graph.cell.clone().requires_grad_()))
        model.forward_graph(graph, external_field=FIELD.clone().requires_grad_())
        model.backbone.blocks[-1].requires_grad_(True)
        model.forward_graph(graph)
        model.linear_dielectric_response(graph, create_graph=True)


@pytest.mark.parametrize("frozen", [True, False])
def test_stage1_two_pass_paired_scf_sadl_gradients(force_pair, frozen):
    ref, (frame,) = force_pair.reference, force_pair.frames
    rho = torch.linspace(-0.2, 0.2, 64, dtype=D).view(4, 4, 4).numpy()
    ref.deform_density, frame.deform_density = rho, 0.8 * rho
    frame.forces[0, 1] += 0.012  # distinct force magnitudes for invariant SADL
    frame.energy, frame.dos_ef = -1.0, 0.4
    frame.stress = torch.zeros(6, dtype=D).numpy()

    def step(threshold):
        model = _model(heads=False)
        model.base.requires_grad_(not frozen)
        cfg = EPCTrainConfig(
            two_pass_paired_atoms=threshold,
            probes_per_step=12,
            grad_clip=0.0,  # compare raw gradients
            force_weight=50.0,
            delta_force_weight=100.0,
            delta_density_weight=2.0,
            sadl_weight=0.01,
            sadl_demand=0.95,
        )
        trainer = AsymmetricEPCTrainer(model, [ref, frame], cfg, dtype=D)
        trainable = tuple(p for p in model.parameters() if p.requires_grad)
        with _check_force_passes(model, two_pass=bool(threshold)):
            metrics = trainer.step_sample(frame.sample_id, backward_inputs=trainable)
        assert model.training and model.base.training == (not frozen)
        assert len(trainer.sadl.history) == 1
        assert trainer.scheduler.last_epoch == 1
        assert {int(state["step"]) for state in trainer.optimizer.state.values()} == {1}
        assert {"loss", "delta_force_mae", "delta_density_pct", "sadl_invariant_q"} <= metrics.keys()
        assert min(metrics["sadl_polar_k_exc"], metrics["sadl_polar_k_tr"]) < metrics["sadl_polar_q"]
        return model, metrics

    one, expected = step(0)
    two, actual = step(1)
    _assert_paired_gradients(one, two)
    assert expected.keys() == actual.keys()
    for key in expected:
        assert abs(expected[key] - actual[key]) < 1e-13, key


def test_stage3_two_pass_nims_gradients(force_pair):
    from train_variational_dielectric import _optimizer, _train_epoch

    def step(threshold):
        model = _model()
        optimizer = _optimizer(model, 1e-4, warmup=False, joint=True)
        args = SimpleNamespace(seed=13, stage3_force_weight=100.0, two_pass_paired_atoms=threshold)
        with _check_force_passes(model, two_pass=bool(threshold)):
            metrics = _train_epoch(
                model,
                rows=[],
                parents=[force_pair],
                bank=None,
                args=args,
                profile=dict(graph_seconds=0.0, graphs=0),
                optimizer=optimizer,
                anchor=None,
                rng=random.Random(args.seed),
                cached=False,
            )
        assert model.training and not model.base.training
        assert {int(state["step"]) for state in optimizer.state.values()} == {1}
        return model, metrics["nims"]["delta_force_mae"]["value"]

    one, expected = step(0)
    two, actual = step(1)
    _assert_paired_gradients(one, two)
    assert abs(expected - actual) < 1e-13


def test_force_validation_releases_each_endpoint(force_pair):
    from train_variational_dielectric import _force_eval

    model = _model().train()
    with _check_force_passes(model, validation=True):
        _force_eval(model, [force_pair], SimpleNamespace(seed=13), dict(graph_seconds=0.0, graphs=0))


def test_dielectric_solver_defaults_and_checkpoint_overrides(tmp_path):
    from train_variational_dielectric import _arguments, _load

    path = tmp_path / "model.pt"

    def load(*flags):
        args = _arguments(["--base-ckpt", str(path), *flags])
        model, _ = _load(args, lineage={})
        cfg = model.scf_layer.config
        return cfg.max_scf_iters, cfg.scf_tol, cfg.max_pcg_iters, cfg.pcg_tol

    model = _model(heads=False).float()
    model.base.save_checkpoint(path)
    assert load() == (60, 2e-6, 120, 2e-6)
    assert load("--dtype", "float64") == (60, 1e-11, 120, 1e-12)

    # Upgrade the implicit FP32 tolerances and iteration limits of legacy runs.
    model.scf_layer.config = replace(model.scf_layer.config, scf_tol=None, pcg_tol=None)
    model.save_checkpoint(path)
    assert load() == (60, 2e-6, 120, 2e-6)

    model.scf_layer.config = replace(
        model.scf_layer.config, max_scf_iters=72, scf_tol=5e-6, max_pcg_iters=144, pcg_tol=4e-6,
    )
    model.save_checkpoint(path)
    assert load() == (72, 5e-6, 144, 4e-6)
    assert load("--scf-max-iters", "60", "--pcg-tol", "3e-6") == (60, 5e-6, 144, 3e-6)
    assert load("--dtype", "float64", "--scf-tol", "3e-11", "--pcg-max-iters", "120") == (
        72, 3e-11, 120, 4e-6,
    )


def test_three_stages_are_split_safe_and_reloadable(tmp_path, monkeypatch):
    from train_variational_dielectric import main

    # Distinguishable cell lengths let us audit actual forwards, independent
    # of the provenance written to the report by the training code.
    train = _nims_record(tmp_path, "fit", "train", 2.10)
    val = _nims_record(tmp_path, "select", "val", 2.13)
    test = _nims_record(tmp_path, "score", "test", 2.16)
    quarantine = _nims_record(tmp_path, "quarantine", "quarantine", 2.19)
    blocked = _nims_record(tmp_path, "blocked", "train", 2.22)
    blocked["matbench_test_folds"] = [1]
    # Neither excluded archive may even be opened.
    for row in (quarantine, blocked):
        row["source_path"] = "excluded.yaml.xz"
    second_val = dict(
        val,
        id="mace:val",
        parent_id="other",
        group_id="other",
        source="mace_mp",
        gap_eV=2.0,
        frame="vasp_task_cartesian",
        masks=dict(born=False, eps_inf=True),
        born=None,
        cell=(2.25 * torch.eye(3)).tolist(),
        positions=[[0.0] * 3, [1.125] * 3],
    )
    rows = [train, val, test, quarantine, blocked, second_val]
    manifest = tmp_path / "08_dielectric_response" / "manifest_dielectric.json"
    manifest.parent.mkdir()
    manifest.write_text(json.dumps(rows), encoding="utf8")
    base = tmp_path / "base.pt"
    _model(heads=False).base.save_checkpoint(base)
    initial = PxDWorldModel.from_checkpoint(base, allow_warm_start=True).base.state_dict()
    out, cache_dir = tmp_path / "run", tmp_path / "cache"
    tags = {round(r["cell"][0][0], 2): r["id"] for r in rows}
    training, built = [], []

    def monitor(name):
        original = getattr(PxDWorldModel, name)

        def observed(model, graph, *args, **kwargs):
            tag = tags[round(float(graph.cell[0, 0]), 2)]
            assert not model.base.training and not any(p.requires_grad for p in model.base.parameters())
            if name == "build_frozen_trial_cache":
                built.append(tag)
            elif model.training:
                assert tag == train["id"]
                training.append(name)
                if name == "linear_dielectric_response":
                    assert kwargs.get("precomputed_born_trial") is not None
                if name == "linear_dielectric_response_cached" and model.born_head is None:
                    assert model.eps_bg_head is None
                    assert {k for k, p in model.scf_layer.named_parameters() if p.requires_grad} == {
                        "w_p_field",
                        "field_bond.weight",
                        "field_bond.bias",
                    }
            elif name.startswith("linear_dielectric_response"):
                assert name == "linear_dielectric_response" and not kwargs.get("create_graph")
                if tag in {val["id"], second_val["id"]}:
                    assert kwargs.get("precomputed_born_trial") is not None
            return original(model, graph, *args, **kwargs)

        return observed

    cli = [
        "--manifest",
        str(manifest),
        "--matbench-fold",
        "1",
        "--device",
        "cpu",
        "--dtype",
        "float64",
        "--threads",
        "1",
        "--tol-k",
        "0.0001",
        "--nims-disps-per-compound",
        "1",
        "--hidden",
        "12",
    ]
    with monkeypatch.context() as mp:
        for method in (
            "build_frozen_trial_cache",
            "forward_graph",
            "linear_dielectric_response",
            "linear_dielectric_response_cached",
        ):
            mp.setattr(PxDWorldModel, method, monitor(method))
        main(
            cli
            + [
                "--base-ckpt",
                str(base),
                "--output-dir",
                str(out),
                "--cache-dir",
                str(cache_dir),
                "--stage",
                "all",
                "--stage1-epochs",
                "1",
                "--stage2a-epochs",
                "1",
                "--stage2b-cached-epochs",
                "1",
                "--stage2b-live-epochs",
                "1",
                "--stage3-epochs",
                "1",
                "--run-test-at-end",
            ]
        )
    expected_ids = {train["id"], val["id"], second_val["id"]}
    assert set(built) == expected_ids and len(built) == len(expected_ids)
    assert training.count("linear_dielectric_response_cached") == 2
    assert training.count("linear_dielectric_response") == 2
    assert training.count("forward_graph") >= 4

    def read(name):
        return json.loads((out / name).read_text(encoding="utf8"))

    first, second, third = [read(f"stage{i}.metrics.json") for i in (1, 2, 3)]
    final = read("final.test.json")
    for report in (first, second, third, final):
        assert (report["scf_max_iters"], report["scf_tol"]) == (60, 1e-11)
        assert (report["pcg_max_iters"], report["pcg_tol"]) == (120, 1e-12)
    assert [epoch["phase"] for epoch in second["epochs"]] == ["2a", "2b_cached", "2b_live"]
    assert set(second["profile"]["trunk_cache_ids"]) == expected_ids
    initial_loss = second["initial_val"]["summary"]["all"]["loss"]["value"]
    for report in (second, third):
        assert report["train_ids"] == [train["id"]]
        val_metrics = report["val"]["summary"]["all"]
        assert val_metrics["loss"]["value"] < initial_loss
        assert val_metrics["loss"]["groups"] == 2 and len(val_metrics["loss"]["bootstrap95"]) == 2
        assert val_metrics["eps_inf_scf_share"]["value"] > 0
    assert final["test"]["summary"]["all"]["eps_inf_scf_share"]["value"] > 0
    assert [r["id"] for r in final["test"]["records"]] == [test["id"]]
    for report, row in ((third, val), (final, test)):
        (record,) = report["nims"]["records"]
        assert record["id"] == row["id"]
        gamma = record["meta"]["gamma"]
        assert gamma["phi_ref"]["born_ref"]["eps_ref"]["eps_static"] is not None
        assert len(gamma["phi_pred"]["born_pred"]["eps_pred"]["lo_k"]) == 3
    assert final["selected_sha256"] == hashlib.sha256((out / "stage3_best.pt").read_bytes()).hexdigest()
    if third["selected_score"] and (
        third["val"]["summary"]["all"]["loss"]["value"]
        < second["val"]["summary"]["all"]["loss"]["value"]
    ):
        assert (out / "stage3_best_dielectric.pt").is_file()

    def load(name):
        m = PxDWorldModel.from_checkpoint(out / name).requires_grad_(False).eval()
        for key, value in m.base.state_dict().items():
            assert torch.equal(value, initial[key]), key
        return m

    stage1 = load("stage1_curvature.pt")
    args = SimpleNamespace(manifest=manifest, split="split", nims_disps_per_compound=1)
    (parent,) = load_nims([val], args, split="val")

    def residual(sample):
        graph = build_crystal_graph(sample.atoms, cutoff=stage1.config.cutoff, dtype=D)
        return stage1.forward_graph(graph)["forces"] - torch.as_tensor(sample.forces)

    mae = (residual(parent.frames[0]) - residual(parent.reference)).abs().mean()
    assert float(mae) == pytest.approx(first["val"]["summary"]["all"]["delta_force_mae"]["value"])
    for checkpoint, row, result in (
        ("stage2_best.pt", val, second["val"]),
        ("stage3_best.pt", test, final["test"]),
    ):
        model = load(checkpoint)
        graph = build_crystal_graph(_atoms(row), cutoff=model.config.cutoff, dtype=D)
        pred = model.linear_dielectric_response(graph)
        record = next(r for r in result["records"] if r["id"] == row["id"])
        for key in ("eps_inf", "born"):
            assert (pred[key] - torch.tensor(record["prediction"][key], dtype=D)).abs().max() < 1e-14

    # A new process starting at stage III must reuse the same frozen cache
    # and penalize drift from stage I, not from the fitted stage II weights.
    restart = tmp_path / "restart"
    resume = cli + [
        "--stage",
        "3",
        "--stage3-epochs",
        "1",
        "--base-ckpt",
        str(out / "stage2_best.pt"),
        "--output-dir",
        str(restart),
        "--cache-dir",
        str(cache_dir),
    ]
    with pytest.raises(ValueError, match="lineage"):
        main(resume + ["--matbench-fold", "2"])
    with patch.object(
        PxDWorldModel, "build_frozen_trial_cache", side_effect=AssertionError("cache miss")
    ):
        report = main(resume)
    assert report["profile"]["trunk_cache_hits"] == len(expected_ids)
    assert not (restart / "final.test.json").exists()
    saved = torch.load(restart / "stage3_best.pt", map_location="cpu", weights_only=True)
    anchor = saved["variational_training"]["scf_anchor"]
    assert {"w_q", "w_p", "factor.weight", "drive_edge.bias"} <= anchor.keys()
    assert "w_p_field" not in anchor
    for k, v in anchor.items():
        assert torch.equal(v, stage1.scf_layer.state_dict()[k]), k
