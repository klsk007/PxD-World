"""FP64 representation, derivative, checkpoint and legacy-route release tests."""

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from ase import Atoms


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pxd_epc import (
    BornChargeHead,
    EpsInfHead,
    PxDEPCConfig,
    PxDEPCModel,
    PxDUniResponseModel,
    WannierBasisSpec,
    atomic_polarizability,
    axial_skew,
    build_crystal_graph,
    compute_epw_tc_and_conductivity,
    cyclic_stf,
    matrix_log_loss,
    matrix_log_spd,
    project_born_asr,
    relative_frobenius,
    tensor_sectors,
    validate_insulator,
)

from e3nn import o3

D = torch.float64
EYE = torch.eye(3, dtype=D)


@pytest.fixture(autouse=True)
def reproducible():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(93)
        yield


def atoms():
    return Atoms(
        "MgO2",
        cell=[[4.5, 0, 0.15], [0.05, 4.21, -0.1], [0.03, 0.12, 4.4]],
        positions=[[0.1, 0.1, 0.2], [2, 0.3, 0.1], [1.2, 1.82, 1.8]],
        pbc=True,
    )


def graph(a=None):
    return build_crystal_graph(atoms() if a is None else a, dtype=D)


def transforms():
    r, _ = torch.linalg.qr(torch.randn(3, 3, dtype=D))
    return [r * r.det().sign(), torch.diag(EYE.new_tensor([-1, 1, 1])), -EYE, -r]


def close(a, b, tol=1e-13):
    assert (a - b).abs().max().item() < tol


def test_physical_intertwiners_and_site_asr():
    x = torch.nn.functional.normalize(torch.randn(40, 3, dtype=D))
    q = o3.spherical_harmonics(2, x[:, [1, 2, 0]], normalize=True, normalization="component")
    close(cyclic_stf(q), (15 / 2) ** 0.5 * (x[:, :, None] @ x[:, None, :] - EYE / 3))
    close(q.norm(dim=1), cyclic_stf(q).flatten(1).norm(dim=1))
    close(axial_skew(EYE[2]), EYE.new_tensor([[0, 0, 0], [0, 0, 1], [0, -1, 0]]))
    v = axial_skew(x[:, [1, 2, 0]])
    for r in transforms():
        close(axial_skew((r.det() * x @ r.T)[:, [1, 2, 0]]), r @ v @ r.T)
    raw = torch.randn(5, 3, 3)
    batch = torch.tensor([0, 2, 0, 2, 0])
    projected = project_born_asr(raw, batch)
    assert projected.dtype == D
    for group in (0, 2):
        close(projected[batch == group].sum(0), EYE * 0)
    close(sum(tensor_sectors(projected)), projected)


def _base(dos=True):
    # Construct constants in FP64 *before* initializing CG buffers. Do not
    # overwrite any loaded trunk constants with different Clebsch-Gordans.
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(D)
        base = PxDEPCModel(PxDEPCConfig(flow_steps=1, enable_dos_head=dos)).double().eval()
    finally:
        torch.set_default_dtype(original)
    refiner = base.bridge.flow_refiner
    with torch.no_grad():
        for mod in (
            refiner.phi_to_ctx,
            refiner.field_to_1o,
            refiner.hartree.q_proj,
            refiner.hartree.p_proj,
            base.epc_head.onsite_out,
            base.epc_head.bond_out,
        ):
            mod.weight.normal_(std=0.1)
    return base


def test_active_bond_head_full_o3_and_native_density_shells():
    base = _base()
    born = BornChargeHead(bond=True, tensor_product=True).double()
    eps = EpsInfHead(gamma_lf=0.2).double()
    g = graph()
    probes = torch.randn(3, 3, dtype=D)
    index = torch.arange(3)

    def run(g, vectors):
        out = base.forward_graph(
            g, compute_forces=False, probe_tuple=(index, index, vectors[:, [1, 2, 0]], 3)
        )
        return {
            **born(g, out, return_details=True),
            **eps(g, out, return_details=True),
            "rho": out["probe_density"],
            "shells": cyclic_stf(out["coeff"][:, :, 4:9]),
        }

    ref = run(g, probes)
    assert ref["born_bond"].abs().max() > 1e-6
    assert tensor_sectors(ref["born_bond"])[1].norm() > 1e-9
    assert ref["asr_raw"] > 1e-6 and ref["asr_sum"] < 1e-13
    close(ref["born_bond"].sum(0), EYE * 0)
    assert torch.linalg.eigvalsh(ref["eps_inf"]).min() > 1
    for r in transforms():
        result = run(replace(g, pos=g.pos @ r.T, cell=g.cell @ r.T), probes @ r.T)
        for key in ("born", "born_bond", "eps_inf", "alpha", "shells"):
            close(result[key], r @ ref[key] @ r.T)
        close(result["rho"], ref["rho"])

    for a, order in [(atoms()[[2, 0, 1]], [2, 0, 1]), (atoms().repeat((2, 1, 1)), [0, 1, 2] * 2)]:
        result = run(graph(a), probes)
        for key in ("born", "born_bond", "alpha"):
            close(result[key], ref[key][order])
        close(result["eps_inf"], ref["eps_inf"])

    # Isolate the three decoder shell slots with zero neighbor messages.
    hidden = torch.randn(3, 842, dtype=D)
    coeff = base.decoder.coefficients(hidden, g.z, g.pos, g.edge_index[:, :0], g.pos[:0])
    close(coeff[:, :, 4:9], base.decoder.self_proj[2].weight @ hidden[:, 328:408].reshape(3, 16, 5))


@pytest.mark.parametrize("diag", [[4, 4, 4], [3, 3, 5], [3, 3 + 1e-12, 5]])
def test_repeated_eigenvalue_gradients(diag):
    x = torch.diag(EYE.new_tensor(diag)).requires_grad_()
    a = EYE.new_tensor(0.9).requires_grad_()
    target = x.detach() + EYE
    for f in (
        matrix_log_spd,
        lambda x: matrix_log_loss(x, target, 0.5),
        lambda x: relative_frobenius(x, target, 0.5),
    ):
        assert torch.autograd.gradcheck(f, x)
        assert torch.isfinite(torch.autograd.grad(f(x).sum(), x)[0]).all()
    assert torch.autograd.gradcheck(atomic_polarizability, (a, x))
    assert torch.autograd.gradgradcheck(atomic_polarizability, (a, x))
    assert torch.autograd.gradgradcheck(lambda x: relative_frobenius(x, target, 0.5), x)
    alpha = atomic_polarizability(a, x * 100, bound=2)
    iso = 1e-6 + torch.nn.functional.softplus(a)
    close(alpha.det(), iso**3)
    assert (torch.linalg.eigvalsh(alpha) / iso).log().abs().max() <= 2
    with pytest.raises(ValueError):
        matrix_log_spd(-x)


def test_abstention_geometry_control_and_scale_audit():
    base = _base()
    m = PxDUniResponseModel(base, variant="geometry")
    g = graph()
    out = m.response(g)
    assert "h_1" not in out
    for r in transforms():
        rotated = m.response(replace(g, pos=g.pos @ r.T, cell=g.cell @ r.T))
        for key in ("born", "eps_inf"):
            close(rotated[key], r @ out[key] @ r.T)
    with pytest.raises(ValueError, match="Abstain"):
        m(g, regime="auto")
    with pytest.raises(ValueError, match="Abstain"):
        validate_insulator(provenance="DFPT", gap_eV=0.02)
    with pytest.raises(ValueError, match="Abstain"):
        m.response(g, evidence={"provenance": "unknown", "insulating": None})
    base.bridge.branch.scale[190] *= 2
    with pytest.raises(ValueError, match="multiplets"):
        PxDUniResponseModel(base)


def _identical(before, after):
    if isinstance(before, dict):
        assert before.keys() == after.keys()
        for key in before:
            _identical(before[key], after[key])
    elif isinstance(before, torch.Tensor):
        assert before.dtype == after.dtype and torch.equal(before, after)
    elif isinstance(before, np.ndarray):
        np.testing.assert_array_equal(before, after)
    elif isinstance(before, (tuple, list)):
        assert len(before) == len(after)
        for a, b in zip(before, after):
            _identical(a, b)
    else:
        assert before == after


@pytest.mark.parametrize("optional", [False, True])
def test_frozen_training_serialization_and_metal_bitwise(tmp_path, optional):
    path = tmp_path / "base.pt"
    response = tmp_path / "head.pt"
    base = _base(dos=optional)
    if optional:
        head = base.attach_wannier_head(WannierBasisSpec({"Mg": (0,), "O": (0,)}), tb_cutoff=3.4)
        with torch.no_grad():
            for p in head.parameters():
                p.normal_(std=0.15)
    base.save_checkpoint(path)
    gold = PxDEPCModel.from_checkpoint(path).eval()
    g = graph()
    edge_order = g.edge_index.clone()
    args = dict(
        compute_stress=True,
        decompose_forces=True,
        probe_tuple=(torch.arange(3), torch.arange(3), torch.randn(3, 3, dtype=D), 3),
    )
    baseline = gold.forward_graph(g, **args)
    assert ("dos_ef" in baseline) == optional
    model = PxDUniResponseModel.from_base_checkpoint(path, variant="bond", tensor_product=True)
    _identical(baseline, model(g, regime="metal", **args))
    model.train()
    assert not any(m.training for m in model.base.modules())
    assert all(not p.requires_grad for p in model.base.parameters())
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.01)
    train_out = model.response(g)
    loss = (train_out["born"] - torch.randn(3, 3, 3, dtype=D)).square().mean()
    loss = loss + relative_frobenius(train_out["eps_inf"], 4 * EYE, delta=1.0)
    loss.backward()
    assert all(p.grad is None for p in model.base.parameters())
    optimizer.step()
    changed = model.response(g)
    assert not torch.equal(changed["born"], train_out["born"])
    assert not torch.equal(changed["eps_inf"], train_out["eps_inf"])
    model.save_checkpoint(response, metadata={"split": "fixture"})
    loaded = PxDUniResponseModel.from_checkpoint(response, path).eval()
    assert loaded.metadata["split"] == "fixture"
    for clone in [model, loaded]:
        _identical(baseline, clone(g, regime="metal", **args))
        _identical(gold.state_dict(), clone.base.state_dict())
        assert not any(m.training for m in clone.base.modules())
        assert clone.base.config == gold.config
        for key in ("born", "eps_inf"):
            _identical(changed[key], clone.response(g)[key])
    assert torch.equal(g.edge_index, edge_order)
    if optional:

        def bands(m):
            return m.predict_wannier_bands_and_fermi(atoms(), k_mesh=(2, 2, 2), nelect_wannier=3)

        def epw(m):
            return compute_epw_tc_and_conductivity(
                m,
                m.wannier_head,
                atoms(),
                k_mesh=(2, 2, 2),
                nelect_wannier=3,
                min_phonon_meV=0.0,
                fs_smearing_eV=0.3,
            )

        _identical(bands(gold), bands(loaded.metal))
        spectra = epw(gold)
        assert len(spectra["alpha2_F"]) and "superconductivity" in spectra
        _identical(spectra, epw(loaded.metal))
    bad = tmp_path / "different.pt"
    base.save_checkpoint(bad, extra={"different": True})
    with pytest.raises(ValueError, match="SHA-256"):
        PxDUniResponseModel.from_checkpoint(response, bad)
    with pytest.raises(ValueError, match="overwrite"):
        model.save_checkpoint(path)


def test_live_harmonic_force_hessian_strain_and_charge_derivatives(tmp_path):
    path = tmp_path / "base.pt"
    _base().save_checkpoint(path)
    model = PxDUniResponseModel.from_base_checkpoint(path, variant="bond", residual=True).eval()
    with torch.no_grad():
        model.residual.spring[-1].bias.copy_(EYE.new_tensor([0.5, 0.25]))
    ref = graph()
    u = 0.006 * torch.randn_like(ref.pos)
    g = replace(ref, pos=(ref.pos + u).requires_grad_())

    def evaluate(g, ref=ref, **options):
        return model(g, regime="insulator", reference=ref, **options)

    out = evaluate(g, compute_stress=True, create_graph=True)
    assert out["energy_lr"] > 0 and out["energy_residual"] > 0
    close(out["energy"], out["energy_frozen"] + out["energy_lr"] + out["energy_residual"])
    direction = torch.randn_like(g.pos)
    force_dot = (out["forces"] * direction).sum()
    hv = -torch.autograd.grad(force_dot, g.pos, retain_graph=True)[0]
    grad = torch.autograd.grad(out["born"][0, 0, 1], g.pos, retain_graph=True)[0]
    assert grad.norm() > 1e-9
    close(torch.autograd.grad(out["born"].sum(), g.pos)[0], EYE * 0)
    step = 1e-5
    plus, minus = [
        evaluate(replace(g, pos=(g.pos + sign * step * direction).detach())) for sign in (1, -1)
    ]
    close((plus["energy"] - minus["energy"]) / (2 * step), -force_dot, 1e-8)
    close((minus["forces"] - plus["forces"]) / (2 * step), hv, 1e-7)
    close((plus["born"] - minus["born"])[0, 0, 1] / (2 * step), (grad * direction).sum(), 1e-8)

    xx = torch.diag(EYE.new_tensor([1, 0, 0]))

    def strained(x):
        s = EYE + x * xx

        def deform(gr):
            return replace(gr, pos=gr.pos.detach() @ s, cell=gr.cell @ s)

        return evaluate(deform(g), deform(ref), compute_forces=False)

    stress = (strained(step)["energy"] - strained(-step)["energy"]) / (2 * step * g.cell.det())
    close(out["stress"][0], stress, 1e-8)
    x = torch.zeros((), dtype=D, requires_grad=True)
    dz = torch.autograd.grad(strained(x)["born_reference"][0, 0, 0], x)[0]
    close(
        dz,
        (strained(step)["born_reference"] - strained(-step)["born_reference"])[0, 0, 0] / (2 * step),
        1e-8,
    )
    with pytest.raises(ValueError, match="reference"):
        model(g, regime="insulator")
    model.save_checkpoint(tmp_path / "adapter.pt")
    loaded = PxDUniResponseModel.from_checkpoint(tmp_path / "adapter.pt", path).eval()
    _identical(out["forces"], loaded(g, regime="insulator", reference=ref)["forces"])


def test_independent_range_split_fresh_edges_and_fixed_reference():
    model = PxDUniResponseModel(
        _base(), variant="geometry", residual=True, independent_residual=True, g_cut=2.0
    ).eval()
    model.metadata["lr_tensors"] = "reference"
    ref = graph()
    z = project_born_asr(torch.stack([2 * EYE, -EYE, -EYE]))
    with torch.no_grad():
        model.residual.spring[-1].bias.fill_(0.5)
    with pytest.raises(ValueError, match="explicit tensors"):
        model(ref, regime="insulator", reference=ref)
    with pytest.raises(AttributeError):
        model.eta = 2.0
    pair = z, 4 * EYE
    u = model(ref, regime="insulator", reference=ref, tensors=pair)
    assert u["energy"].item() == 0 and u["forces"].norm().item() == 0
    assert "energy_screen" not in u
    checks = model.force_constants(atoms(), tensors=pair)
    assert [c["step"] for c in checks] == [0.005, 0.01, 0.015]
    assert all(c["change_from_first"] < 1e-12 for c in checks)
    assert all(c["diagnostics"]["row_sum"] < 1e-12 for c in checks)
    assert checks[0]["phi"].norm().item() > 0
