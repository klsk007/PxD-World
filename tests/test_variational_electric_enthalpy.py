"""FP64 fixed-field enthalpy, Sternheimer response and harmonic identities."""

from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

from ase import Atoms
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pxd_epc import (
    PxDEPCConfig,
    PxDEPCModel,
    PxDSCFModel,
    VariationalSCFConfig,
    _polar,
    build_crystal_graph,
    variational_scf,
)
from test_pxd_epc_physics import activate_epc_couplings

D = torch.float64
EYE = torch.eye(3, dtype=D)
FIELD = torch.tensor([0.04, -0.025, 0.03], dtype=D)


@pytest.fixture(scope="module", autouse=True)
def _small_matrix_threads():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(previous)


def _atoms():
    return Atoms(
        "MgO",
        cell=[[2.10, 0.01, 0.03], [-0.03, 2.09, 0], [0.02, -0.04, 2.13]],
        scaled_positions=[[0.025, -0.02, 0.01], [0.493, 0.511, 0.485]],
        pbc=True,
    )


def _graph(atoms=None):
    return build_crystal_graph(_atoms() if atoms is None else atoms, cutoff=2.5, dtype=D)


def _model(*, bond=True, heads=True):
    torch.manual_seed(11)
    cfg = PxDEPCConfig(width=12, cutoff=2.5, flow_steps=1, flow_channels=6, flow_solver="euler")
    scf = VariationalSCFConfig(
        drive_init_scale=0.06, scf_tol=1e-13, pcg_tol=1e-13, enable_bond_dipole=bond
    )
    model = PxDSCFModel(PxDEPCModel(cfg), scf).double()
    activate_epc_couplings(model, seed=99)
    # Keep all feedback paths live and the optical subspace stable for the
    # static response test. Small offsets also limit cancellation in energy FD.
    with torch.no_grad():
        model.backbone.energy_mlp[-1].weight.mul_(0.01)
        model.backbone.energy_mlp[-1].bias.zero_()
        model.epc_head.onsite_out.weight.mul_(0.01)
        model.epc_head.bond_out.weight.mul_(0.01)
        model.bridge.flow_refiner.hartree.q_proj.weight.mul_(0.02)
        model.bridge.flow_refiner.hartree.p_proj.weight.mul_(0.02)
    if heads:
        model.attach_dielectric_heads()
    return model.eval()


def _max(tensor):
    return tensor.detach().abs().max().item()


def test_hyd81_scf_v1_zero_field_identity(tmp_path):
    # The bundled production trunk requires external EqV3 and EdenGNN assets.
    # Use its actual saved SCF parameters and schema with the standalone trunk.
    saved = torch.load(ROOT / "checkpoints/PxD-SCF-Hyd81-SADL.pt", map_location="cpu", weights_only=True)
    payload = {k: saved[k] for k in ("scf_version", "scf_config", "scf_layer")}
    path = tmp_path / "legacy.pt"
    _model(bond=False, heads=False).base.save_checkpoint(path, extra=payload)
    model = PxDSCFModel.from_checkpoint(path, dtype=D).eval()
    assert model.eps_bg_head is None and model.born_head is None
    assert model.scf_layer.state_dict().keys() == saved["scf_layer"].keys()
    model.save_checkpoint(path)
    roundtrip = torch.load(path, map_location="cpu", weights_only=True)
    assert roundtrip["scf_version"] == "PxD-SCF-v1"
    assert roundtrip["scf_config"] == saved["scf_config"]
    for k, tensor in saved["scf_layer"].items():
        assert torch.equal(roundtrip["scf_layer"][k], tensor.double())

    model.scf_layer.config = replace(model.scf_layer.config, scf_tol=1e-13, pcg_tol=1e-13)
    g = _graph()
    default = model.forward_graph(g, compute_stress=True)
    for field in (None, torch.zeros_like(FIELD), torch.zeros_like(FIELD, requires_grad=True)):
        out = model.forward_graph(g, compute_stress=True, external_field=field)
        for key in ("energy", "coeff", "forces", "stress", "delta_coeff_scf"):
            assert torch.equal(out[key], default[key]), key
    resp = model.linear_dielectric_response(g)
    assert not resp["eps_inf_bg"].any() and not resp["born_bg"].any()
    assert torch.linalg.eigvalsh(resp["eps_inf"] - EYE).min() > 0
    assert _max(resp["zero_field_dipole"] - default["dipoles_cart"].sum(0)) < 1e-14
    assert _max(resp["born_raw"].sum(0)) < 1e-12
    finite = model.forward_graph(g, external_field=FIELD)
    assert _max(finite["macroscopic_dipole"] - finite["dipoles_cart"].sum(0)) < 1e-14


def test_field_reference_and_insulator_validation():
    model, g = _model(), _graph()
    for invalid in (FIELD[None], FIELD[:2], FIELD * float("nan"), FIELD * float("inf")):
        with pytest.raises(ValueError, match="external_field"):
            model.forward_graph(g, external_field=invalid)
    for ref in (None, g.pos[:1], g.pos * float("nan")):
        with pytest.raises(ValueError, match="field_ref_pos"):
            model.forward_graph(g, external_field=FIELD, field_ref_pos=ref)
    with pytest.raises(ValueError, match="Abstain"):
        model.linear_dielectric_response(g, check_insulator=True, gap_eV=0.04)
    out = model.forward_graph(g, external_field=torch.zeros_like(FIELD))
    assert torch.equal(out["energy"], model.forward_graph(g)["energy"])


def test_finite_field_forces_stress_and_legendre_transform():
    model, g = _model(), _graph()
    # Nonzero displacements probe both affine deformation of the reference and
    # the reference charge tensor's dependence on strain.
    ref = g.pos + g.pos.new_tensor([[0.03, -0.02, 0.01], [-0.07, 0.05, 0.02]])
    options = dict(compute_stress=True, external_field=FIELD, field_ref_pos=ref)
    with patch.object(variational_scf, "_pcg_solve", wraps=variational_scf._pcg_solve) as solve:
        out = model.forward_graph(g, decompose_forces=True, **options)
        assert solve.call_count == 0
        live = replace(g, pos=g.pos.clone().requires_grad_())
        implicit = model.forward_graph(live, **options)
        assert solve.call_count == 1
    parts = ("base", "epc_direct", "coeff_feedback", "screen_feedback", "latent_electronic")
    assert _max(out["forces"] - sum(out["forces_" + key] for key in parts)) < 1e-13
    assert torch.equal(out["energy"], out["electric_enthalpy"])
    dipole = out["macroscopic_dipole"]
    volume = g.cell.det().abs()
    assert _max(dipole / volume - out["macroscopic_polarization"]) < 1e-14
    assert _max(out["legendre_energy"] - out["energy"] - FIELD @ dipole) < 1e-14
    bare = model.forward_graph(g, compute_forces=False, frozen_delta=out["delta_coeff_scf"])
    assert _max(out["internal_energy"] - bare["energy"]) < 1e-14

    def energy(pos=g.pos, field=FIELD, transform=EYE):
        strained = replace(g, pos=pos @ transform, cell=g.cell @ transform)
        result = model.forward_graph(
            strained, compute_forces=False, external_field=field, field_ref_pos=ref @ transform
        )
        assert result["scf_converged"]
        return result["energy"]

    h = 1e-6
    shifts = torch.eye(g.pos.numel(), dtype=D).reshape(-1, *g.pos.shape) * h
    forces_fd = torch.stack([(energy(g.pos - d) - energy(g.pos + d)) / (2 * h) for d in shifts])
    stress_fd = []
    for i, j in [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]:
        strain = torch.outer(EYE[i], EYE[j])
        d = (strain + strain.T) * (h / 2)
        stress_fd.append((energy(transform=EYE + d) - energy(transform=EYE - d)) / (2 * h * volume))
    for result in (out, implicit):
        assert _max(result["forces"] - forces_fd.view_as(g.pos)) < 5e-10
        assert _max(result["stress"] - torch.stack(stress_fd)) < 5e-11

    field = FIELD.clone().requires_grad_()
    (grad,) = torch.autograd.grad(energy(field=field), field)
    dipole_fd = torch.stack(
        [(energy(field=FIELD - d) - energy(field=FIELD + d)) / (2 * h) for d in h * EYE]
    )
    assert _max(dipole + grad) < 1e-10
    assert _max(dipole - dipole_fd) < 1e-10

    # The branch dipole at E=0 still includes the finite displacement.
    zero = torch.zeros_like(FIELD)
    constant = model.forward_graph(g, compute_forces=False, external_field=zero, field_ref_pos=ref)
    zero.requires_grad_()
    (grad0,) = torch.autograd.grad(energy(field=zero), zero)
    assert _max(constant["macroscopic_dipole"] + grad0) < 1e-10


def test_maxwell_reciprocity_and_harmonic_expansion():
    model, g = _model(), _graph()
    resp = model.linear_dielectric_response(g, check_insulator=True, gap_eV=1.2)
    assert resp["scf_converged"] and resp["scf_iters"] > 0 and resp["scf_residual_rms"] <= 1e-13
    eps, born = resp["eps_inf"], resp["born"]
    assert _max(eps - eps.T) < 1e-14
    for k in ("eps_inf_scf", "eps_inf_bg"):
        assert torch.linalg.eigvalsh(resp[k]).min() > 0
    assert torch.linalg.eigvalsh(eps - EYE).min() > 0
    assert _max(eps - EYE - resp["eps_inf_scf"] - resp["eps_inf_bg"]) < 1e-14
    parts = [resp[k] for k in ("born_bg", "born_trial_dipole", "born_scf")]
    assert all(_max(t) > 1e-8 for t in parts)
    assert _max(resp["born_raw"] - sum(parts)) < 1e-14
    assert _max(resp["born_raw"].sum(0)) < 1e-12
    assert _max(born.sum(0)) < 1e-14
    h = 1e-5
    polar, charges = [], []
    for d in h * EYE:
        plus, minus = [model.forward_graph(g, external_field=e, field_ref_pos=g.pos) for e in (d, -d)]
        assert plus["scf_converged"] and minus["scf_converged"]
        polar.append((plus["macroscopic_dipole"] - minus["macroscopic_dipole"]) / (2 * h))
        charges.append((plus["forces"] - minus["forces"]) / (2 * h))
    assert _polar.COULOMB_EV_A == 14.399645351950548
    c = 4 * torch.pi * _polar.COULOMB_EV_A / g.cell.det().abs()
    assert _max(eps - EYE - c * torch.stack(polar, dim=1)) < 1e-9
    for k in ("born", "born_raw"):
        assert _max(resp[k] - torch.stack(charges, dim=1)) < 5e-9

    # Mixed and pure field second derivatives of the live variational minimum.
    live = replace(g, pos=g.pos.clone().requires_grad_())
    zero = torch.zeros_like(FIELD, requires_grad=True)
    out = model.forward_graph(live, compute_forces=False, external_field=zero, field_ref_pos=g.pos)
    (dipole,) = torch.autograd.grad(-out["energy"], zero, create_graph=True)
    assert _max(dipole - resp["zero_field_dipole"]) < 1e-10
    for alpha, d in enumerate(dipole):
        z, chi = torch.autograd.grad(d, (live.pos, zero), retain_graph=alpha < 2)
        assert _max(z - born[:, alpha]) < 1e-10
        assert _max(EYE[alpha] + c * chi - eps[alpha]) < 1e-10

    u = 1e-4 * torch.stack((EYE[0], EYE[1] - EYE[2]))
    field = 1e-4 * FIELD / FIELD.norm()
    shifted = replace(g, pos=g.pos + u)
    on = model.forward_graph(shifted, compute_forces=False, external_field=field, field_ref_pos=g.pos)
    off = model.forward_graph(shifted, compute_forces=False)
    harmonic = _polar.harmonic_electric_enthalpy(
        u, g.cell, born, eps, field, dipole0=resp["zero_field_dipole"]
    )
    assert _max(on["energy"] - off["energy"] - harmonic) < 1e-10


def test_relaxed_ifc_static_and_nonanalytic_response():
    model, g = _model(), _graph()
    resp = model.linear_dielectric_response(g)
    eps, born = resp["eps_inf"], resp["born"]
    g.pos.requires_grad_()
    forces = model.forward_graph(g)["forces"]
    phi = torch.stack(
        [torch.autograd.grad(-f, g.pos, retain_graph=True)[0].flatten() for f in forces.flatten()]
    )
    assert _max(phi - phi.T) < 1e-12
    nac = _polar.nonanalytic_correction(born, eps, g.cell, FIELD)
    assert torch.linalg.matrix_rank(nac) == 1
    assert _polar.ifc_diagnostics(phi + nac)["row_sum"] < 1e-12
    ionic = _polar.projected_response(phi, g.cell, born)
    masses = torch.tensor(_atoms().get_masses(), dtype=D)
    modes = _polar.modal_response(phi, masses, g.cell, born, tol_k=1e-10)
    assert modes["stable"] and _max(ionic - modes["eps_ion"]) < 1e-12
    static = eps + ionic
    assert torch.linalg.eigvalsh(static - eps).min() > 0
    assert _max(static - _polar.ir_permittivity(modes, eps, omega=0.0, gamma=0.0)) < 1e-12


def test_sternheimer_count_o3_and_supercell():
    from test_pxd_epc_physics import random_rotation_matrix

    model = _model()
    # Rattled eight-site crystal, including bonds across all three cell faces.
    atoms = Atoms(
        "SHHHSHHH",
        scaled_positions=[
            [0.02, -0.01, 0.03], [0.53, 0.01, 0.02], [0.03, 0.48, -0.01], [-0.01, 0.02, 0.51],
            [0.48, 0.49, 0.51], [-0.01, 0.52, 0.47], [0.47, -0.02, 0.49], [0.51, 0.49, 0.01],
        ],
        cell=[[3.4, 0.1, 0.0], [-0.08, 3.3, 0.1], [0.1, 0.0, 3.2]],
        pbc=True,
    )
    u = 0.02 * torch.randn(8, 3, dtype=D, generator=torch.Generator().manual_seed(17))

    def run(at, displacement, field):
        g = _graph(at)
        with patch.object(variational_scf, "_pcg_solve", wraps=variational_scf._pcg_solve) as solve:
            r = model.linear_dielectric_response(g)
            assert solve.call_count == 3
        out = model.forward_graph(
            g, compute_forces=False, external_field=field, field_ref_pos=g.pos - displacement
        )
        return out["electric_enthalpy"], r["eps_inf"], r["born"], out["macroscopic_dipole"]

    energy, eps, born, dipole = run(atoms, u, FIELD)
    rot = torch.from_numpy(random_rotation_matrix(seed=2026))
    for q in (rot, -rot):
        rotated = atoms.copy()
        rotated.set_cell(atoms.cell.array @ q.T.numpy())
        rotated.set_positions(atoms.positions @ q.T.numpy())
        e, dielectric, z, d = run(rotated, u @ q.T, q @ FIELD)
        assert _max(e - energy) < 1e-13
        assert _max(dielectric - q @ eps @ q.T) < 1e-12
        assert _max(z - q @ born @ q.T) < 1e-12
        assert _max(d - q @ dipole) < 1e-12

    e, dielectric, z, d = run(atoms.repeat((2, 1, 1)), u.repeat(2, 1), FIELD)
    assert _max(e / 16 - energy / 8) < 1e-13
    assert _max(dielectric - eps) < 1e-12
    assert _max(z - born.repeat(2, 1, 1)) < 1e-12
    assert _max(d - 2 * dipole) < 1e-12


def test_bond_dipole_reversal_contraction_and_cutoff_curvature():
    model = _model(heads=False)
    layer = model.scf_layer
    with torch.no_grad():
        layer.field_bond.weight.zero_()
        layer.field_bond.bias.copy_(torch.linspace(-0.2, 0.3, 21, dtype=D))
    x = 0.1 * torch.randn(2, 3, 49, dtype=D, generator=torch.Generator().manual_seed(27))

    def pair(r):
        return _graph(Atoms("HS", positions=[[0, 0, 0], [r, 0, 0]], cell=[7] * 3, pbc=True))

    g = pair(1.3)
    out = model.forward_graph(
        g, compute_forces=False, external_field=FIELD, frozen_delta=x, return_functional=True
    )
    _, minus = out["scf_functional"]._bonds(x)
    assert _max(minus[0] + minus[1]) < 1e-14
    vec = g.deformed_geometry()[2]
    weight = variational_scf._envelope(vec.norm(dim=1) / layer.cutoff)
    dq = (minus.flatten(1) @ layer.field_bond.bias) * weight
    bond = 0.5 * dq @ vec
    assert bond.norm() > 1e-5
    assert _max(out["macroscopic_dipole"] - out["dipoles_cart"].sum(0) - bond) < 1e-13

    # At a topology change the dipole, its slope and its curvature must agree.
    # A clamped arbitrary shift keeps every angular channel active at cutoff.
    values = []
    for r in (layer.cutoff - 1e-12, layer.cutoff + 1e-12):
        g = pair(r)
        g.pos.requires_grad_()
        out = model.forward_graph(g, compute_forces=False, external_field=FIELD, frozen_delta=x)
        d = out["macroscopic_dipole"][0]
        slope = torch.autograd.grad(d, g.pos, create_graph=True)[0]
        curvature = torch.autograd.grad(slope[1, 0], g.pos)[0]
        values.append((d, slope, curvature))
    for left, right in zip(*values):
        assert _max(left - right) < 1e-8


def test_dielectric_training_and_outer_geometry_derivatives():
    from pxd_epc.dielectric import matrix_log_loss

    model, g = _model().train(), _graph()
    g.pos.requires_grad_()
    g.cell.requires_grad_()
    target_eps = torch.diag(EYE.new_tensor([1.7, 2.3, 1.9]))
    target_born = torch.randn(len(g.z), 3, 3, dtype=D, generator=torch.Generator().manual_seed(51))

    def loss(graph):
        r = model.linear_dielectric_response(graph)
        return matrix_log_loss(r["eps_inf"], target_eps) + torch.nn.functional.mse_loss(
            r["born"], target_born
        )

    with patch.object(variational_scf, "_pcg_solve", wraps=variational_scf._pcg_solve) as solve:
        objective = loss(g)
        assert solve.call_count == 3
    objective.backward()
    model.eval()
    probe = replace(g, pos=g.pos.detach(), cell=g.cell.detach())
    layer = model.scf_layer
    checks = {
        "w_p": layer.w_p,
        "field_bond": layer.field_bond.weight,
        "factor": layer.factor.weight,
        "bond": layer.bond.weight,
        "trial": model.bridge.flow_refiner.hartree.p_proj.weight,
        "eps_bg": model.eps_bg_head.gates[-1].weight,
        "born_bg": model.born_head.gates.weight,
        "pos": g.pos,
        "cell": g.cell,
    }
    # Check a sensitive entry in each independent pathway, re-solving both
    # the nonlinear root and all three Sternheimer equations on each side.
    h = 5e-6
    for name, param in checks.items():
        grad = param.grad
        assert grad is not None and torch.isfinite(grad).all() and _max(grad) > 1e-12, name
        idx = int(grad.abs().argmax())
        value = param.detach().view(-1)
        original = value[idx].clone()
        try:
            value[idx] = original + h
            plus = loss(probe)
            value[idx] = original - h
            minus = loss(probe)
        finally:
            value[idx] = original
        assert _max(grad.flatten()[idx] - (plus - minus) / (2 * h)) < 1e-7, name


def test_field_checkpoint_roundtrip_and_finiteness(tmp_path):
    model, g = _model(), _graph()
    path = tmp_path / "field.pt"
    model.save_checkpoint(path)
    clone = PxDSCFModel.from_checkpoint(path).eval()
    assert clone.scf_layer.config.enable_bond_dipole
    assert clone.born_head is not None and clone.eps_bg_head is not None
    state = clone.state_dict()
    assert model.state_dict().keys() == state.keys()
    for name, value in model.state_dict().items():
        assert torch.equal(value, state[name]), name

    def predict(m):
        r = m.linear_dielectric_response(g)
        out = m.forward_graph(g, external_field=FIELD, field_ref_pos=g.pos + 0.01 * g.pos.sin())
        return out["electric_enthalpy"], out["forces"], r["eps_inf"], r["born"]

    expected = predict(model)
    assert all(torch.equal(a, b) for a, b in zip(expected, predict(clone)))
    with torch.no_grad():
        clone.born_head.gates.bias[0] = torch.nan
    with pytest.raises(ValueError, match="finite"):
        clone.save_checkpoint(tmp_path / "invalid.pt")
    clone.load_epc_checkpoint(path)
    assert all(torch.equal(a, b) for a, b in zip(expected, predict(clone)))


def test_modular_heads_and_v1_upgrade(tmp_path):
    model, g = _model(bond=False, heads=False), _graph()
    legacy, enhanced = tmp_path / "v1.pt", tmp_path / "enhanced.pt"
    model.save_checkpoint(legacy)
    config = replace(model.scf_layer.config, enable_bond_dipole=True)
    upgraded = PxDSCFModel.from_checkpoint(legacy, scf_config=config).eval()
    assert torch.equal(model.forward_graph(g)["energy"], upgraded.forward_graph(g)["energy"])
    upgraded.attach_dielectric_heads(born=False, hidden=12, alpha_min=0.0)
    with torch.no_grad():
        pred = upgraded.linear_dielectric_response(g)
    assert not pred["born_bg"].any() and pred["eps_inf_bg"].trace() > 0
    expected = upgraded.forward_graph(g, external_field=FIELD)
    upgraded.save_checkpoint(enhanced)
    model.load_epc_checkpoint(enhanced)
    assert torch.equal(model.forward_graph(g, external_field=FIELD)["forces"], expected["forces"])
    model.load_epc_checkpoint(legacy)
    assert model.scf_layer.field_bond is None and model.eps_bg_head is None
    model.attach_dielectric_heads(eps_bg=False, hidden=16, bond=True, tensor_product=True)
    pred = model.linear_dielectric_response(g, create_graph=True)
    assert not pred["eps_inf_bg"].any() and pred["born_bg"].norm() > 0
    assert pred["eps_inf"].requires_grad and pred["born"].requires_grad
    model.save_checkpoint(enhanced)
    loaded = PxDSCFModel.from_checkpoint(enhanced).eval()
    assert torch.equal(pred["born"], loaded.linear_dielectric_response(g)["born"])
