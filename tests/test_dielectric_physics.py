"""Physics and numerical checks for the harmonic bulk dielectric solver."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pxd_epc._polar import (
    cartesian_wavevector, force_constants_fd, harmonic_electric_enthalpy,
    ifc_diagnostics, ir_permittivity, long_range_energy, long_range_forces,
    long_range_ifc, modal_response, neutral_coulomb, nonanalytic_correction,
    projected_response, response_swaps, site_group_response, write_phonopy_born,
)
from pxd_epc._response_residual import NimsHarmonic
from pxd_epc.screening import COULOMB_EV_A
from pxd_epc.wannier_epw import _project_force_constants


ROOT = Path(__file__).resolve().parents[1]
D = torch.float64
EYE = torch.eye(3, dtype=D)
PAIR = torch.tensor([[1., -1.], [-1., 1.]], dtype=D)
Z = torch.stack([3 * EYE, -3 * EYE])


@pytest.fixture(scope="module", autouse=True)
def single_thread_for_small_matrices():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def _pair():
    return torch.kron(PAIR, 2 * EYE), torch.tensor([16., 48.], dtype=D), 4 * EYE


def _asymmetric():
    rng = torch.Generator().manual_seed(272)
    masses = torch.tensor([137.327, 47.867, 15.999, 15.999, 15.999], dtype=D)
    x = torch.randn(15, 15, dtype=D, generator=rng)
    phi = _project_force_constants(x.T @ x + 3 * torch.eye(15, dtype=D))
    born = torch.randn(5, 3, 3, dtype=D, generator=rng)
    eps = torch.tensor([[5., .4, -.2], [.4, 4., .1], [-.2, .1, 2.]], dtype=D)
    return phi, masses, 4 * EYE, born - born.mean(0), eps


def test_asymmetric_born_isotopes_and_generalized_lst():
    phi, masses, cell, born, eps = _asymmetric()
    modes = modal_response(phi, masses, cell, born, tol_k=1e-9)
    ionic = projected_response(phi, cell, born)
    assert (ionic - projected_response(phi, cell, born.mT)).abs().max() > 1
    assert (modes["meV"] < 18).any()  # Weak modes must be retained.
    for m in (masses, masses.flip(0), 2 * masses):
        r = modal_response(phi, m, cell, born, tol_k=1e-9)
        torch.testing.assert_close(r["eps_ion"], ionic, rtol=0, atol=1e-13)
        torch.testing.assert_close(r["p"], born.permute(1, 0, 2).reshape(3, -1) @ r["vectors"])
    rng = torch.Generator().manual_seed(765)
    for n in torch.randn(32, 3, dtype=D, generator=rng):
        correction = nonanalytic_correction(born, eps, cell, n)
        dyn = nonanalytic_correction(born, eps, cell, -n, masses=masses)
        m = masses.sqrt().repeat_interleave(3)
        torch.testing.assert_close(correction, dyn * torch.outer(m, m), atol=1e-13, rtol=0)
        assert torch.linalg.matrix_rank(correction, atol=1e-12) == 1
        assert torch.linalg.eigvalsh(correction)[0] > -1e-13
        assert (dyn @ (m[:, None] * EYE.repeat(5, 1))).abs().max() < 1e-13
        lo = modal_response(phi + correction, masses, cell, born, tol_k=1e-9)
        ratio = (lo["k"] / modes["k"]).prod()
        torch.testing.assert_close(ratio, (n @ (eps + ionic) @ n) / (n @ eps @ n),
                                   rtol=0, atol=1e-13)
    with pytest.raises(ValueError, match="zero"):
        nonanalytic_correction(born, eps, cell, 0 * EYE[0])


def test_stability_cutoff_mass_scale_and_empty_optical():
    phi, masses, cell = _pair()
    result = modal_response(phi, masses, cell, Z, tol_k=.02)
    assert result["near_soft"].all() and result["stable"]
    assert float(result["meV"][0]) == pytest.approx(26.3949, abs=.0001)
    assert float(result["eps_ion"][0, 0]) == pytest.approx(12.723137, abs=1e-6)
    # Mode labels are signed, even for an entirely nonpolar instability.
    bad = torch.kron(PAIR, torch.diag(torch.tensor([-1., .001, .2], dtype=D)))
    m = modal_response(bad, masses, cell, 0 * Z, tol_k=.001)
    assert m["meV"][0] < 0 and m["unstable"].sum() == 1 and m["unresolved"].sum() == 1
    assert m["eps_ion"] is None and not m["stable"]
    with pytest.raises(ValueError, match="Unstable"):
        ir_permittivity(m, 5 * EYE, 0., 0.)
    for k in (bad, phi * 0, phi * 1e-12):
        with pytest.raises(ValueError, match="Unstable"):
            projected_response(k, cell, Z, tol_k=1e-9)
    with pytest.raises(ValueError, match="positive"):
        modal_response(phi, -masses, cell, Z, tol_k=0.)
    with pytest.raises(ValueError, match="ASR"):
        projected_response(phi, cell, Z + 1e-4)
    only = torch.zeros((1, 3, 3), dtype=D)
    empty = modal_response(EYE, masses[:1], cell, only, tol_k=.01)
    assert not empty["k"].numel()
    assert torch.equal(empty["eps_ion"], 0 * EYE)
    assert torch.equal(projected_response(EYE, cell, only), 0 * EYE)
    # Gradient of the static response at a triply degenerate optical mode.
    def solve(h, c, z):
        return projected_response(h, c, z - z.mean(0))

    assert torch.autograd.gradcheck(solve, tuple(t.clone().requires_grad_() for t in (phi, cell, Z)))


def test_ir_group_attribution_and_factor_swaps():
    phi, masses, cell, born, eps = _asymmetric()
    m = modal_response(phi, masses, cell, born, tol_k=1e-7)
    groups = torch.tensor([0, 1, 2, 2, 2])
    values = site_group_response(m, born, groups)
    torch.testing.assert_close(values, values.mT, atol=1e-14, rtol=0)
    torch.testing.assert_close(values.sum(0), m["eps_ion"], atol=1e-14, rtol=0)
    omega = torch.tensor([0., 1.e13, -1.e13, 3e13], dtype=D)
    response = ir_permittivity(m, eps, omega, 2.e12)
    torch.testing.assert_close(response[0].real, eps + m["eps_ion"], atol=1e-13, rtol=0)
    assert (response[0].imag == 0).all()
    torch.testing.assert_close(response[1], response[2].conj())
    assert torch.linalg.eigvalsh(response[[1, 3]].imag).min() > 0
    with pytest.raises(ValueError, match="nonnegative"):
        ir_permittivity(m, eps, omega, -1.)
    swaps = response_swaps(phi, -phi, masses, cell, born, born * 2, eps, eps * 3, tol_k=1e-7)
    json.dumps(swaps, allow_nan=False)
    assert swaps["phi_pred"]["born_pred"]["eps_ion"] is None
    assert all(swaps["phi_pred"]["unstable"])
    pred = swaps["phi_ref"]["born_pred"]
    np.testing.assert_allclose(pred["eps_pred"]["eps_static"], 4 * m["eps_ion"] + 3 * eps)
    osc = np.sum([entry["strength"] for entry in pred["oscillators"]], axis=0)
    np.testing.assert_allclose(osc, 4 * m["p"] @ m["p"].T)
    lo = modal_response(phi + nonanalytic_correction(2 * born, eps, cell, EYE[1]),
                        masses, cell, born, tol_k=1e-7)
    np.testing.assert_allclose(pred["eps_ref"]["lo_k"][1], lo["k"])


def test_harmonic_enthalpy_branch_and_mixed_derivatives():
    _, _, cell, born, eps = _asymmetric()
    u = torch.linspace(-.1, .1, 15, dtype=D).reshape(5, 3)
    field = torch.tensor([.02, -.03, .01], dtype=D)
    d0 = EYE[1] * .5

    def correction(u, field):
        return harmonic_electric_enthalpy(u, cell, born, eps, field, dipole0=d0)

    assert correction(u, field * 0) == 0
    assert torch.allclose(correction(u, field) - correction(u, -field),
                          -2 * field @ (d0 + torch.einsum("iab,ib->a", born, u)))
    blocks = torch.autograd.functional.hessian(correction, (u, field))
    torch.testing.assert_close(-blocks[0][1], born.mT)
    torch.testing.assert_close(-blocks[1][0], born.transpose(0, 1))
    torch.testing.assert_close(-blocks[1][1], (eps - EYE) * 64 / (4 * math.pi * COULOMB_EV_A))
    assert blocks[0][0].abs().max() == 0


def test_force_only_fd_diagnostics_and_live_hessian():
    phi, _, _ = _pair()
    pos = (EYE[:2] * .2).clone().requires_grad_()

    def forces(p):
        assert p.requires_grad
        d = (p - pos.detach()).flatten()
        energy = .5 * d @ phi @ d + d[0]**3 + d[1]**4
        return -torch.autograd.grad(energy, p, create_graph=True)[0]

    hessian = -torch.autograd.functional.jacobian(forces, pos).reshape(6, 6)
    records = force_constants_fd(forces, pos)
    assert len(records) == 3
    for record in records:
        h = record["step"]
        assert record["one_sided_max"] == pytest.approx(6 * h)
        assert record["diagnostics"]["row_sum"] == pytest.approx(4 * h**2)
        assert record["diagnostics"]["projected_row_sum"] < 1e-14
        assert record["residual_forces"].abs().max() == 0
        assert (record["phi"] - hessian).abs().max() == pytest.approx(h**2)
    with pytest.raises(ValueError, match="FP64"):
        force_constants_fd(lambda p: p.float(), pos)


def test_nims_mgo_primitive_gamma_and_512_atom_folded_modes():
    path = (ROOT.parent / "public_epc_databases/03_nims_phonondb_vasp/raw"
            / "rocksalt-MgO_phono3py_params.yaml.xz")
    if not path.is_file():
        pytest.skip("Local NIMS data unavailable")
    h = NimsHarmonic(path)
    assert h.u.shape == h.forces.shape == (2, 512, 3)
    phi = _project_force_constants(h.raw_ifc())
    gamma = h.gamma(phi)
    assert float(gamma[0, 0]) == pytest.approx(4.94513, abs=1e-5)
    to = modal_response(gamma, h.masses, h.cell, h.born, tol_k=1e-6)
    corr = nonanalytic_correction(h.born, h.eps_inf, h.cell, EYE[0])
    lo = modal_response(gamma + corr, h.masses, h.cell, h.born, tol_k=1e-6)
    torch.testing.assert_close(to["meV"], torch.full((3,), 46.29, dtype=D), atol=.005, rtol=0)
    assert float(lo["meV"][-1]) == pytest.approx(84.47, abs=.005)
    torch.testing.assert_close(to["eps_ion"], 7.54 * EYE, rtol=0, atol=.005)
    torch.testing.assert_close(h.eps_inf + projected_response(gamma, h.cell, h.born),
                               10.77 * EYE, rtol=0, atol=.005)
    # Compare raw single displacements and the independent full IFC contraction.
    pos, cell = torch.tensor(h.atoms.positions), torch.tensor(h.atoms.cell.array)
    for axis, target in zip(EYE[:2], [81.57, 47.17]):
        q = cartesian_wavevector(axis, cell)
        assert q.norm() == pytest.approx(.369108, abs=1e-6)
        k = torch.empty((2, 2), dtype=D)
        for u, f in zip(h.u, h.forces):
            j = u.abs().sum(1).argmax()
            wave = ((pos - pos[j]) @ q).cos()
            column = torch.zeros(2, dtype=D).index_add(0, h.s2p, -wave * f[:, 0] / u[j, 0])
            k[:, h.s2p[j]] = column
        pattern = torch.nn.functional.one_hot(h.s2p, 2) * (pos @ q).cos()[:, None]
        pattern = pattern / pattern.norm(dim=0)
        b = (pattern[:, None, :] * EYE[0, :, None]).reshape(-1, 2)
        assert (h.born[h.s2p].permute(1, 0, 2).reshape(3, -1) @ b).abs().max() < 1e-13
        for force_constants in [(k + k.T) / 2, b.T @ phi @ b]:
            dyn = force_constants / torch.outer(h.masses, h.masses).sqrt()
            energy = torch.linalg.eigvalsh(dyn)[-1].sqrt() * 64.6541513443
            assert float(energy) == pytest.approx(target, abs=.01)


def test_periodic_dipolar_split_double_projection_and_derivatives():
    _, _, _, born, eps = _asymmetric()
    generator = torch.Generator().manual_seed(63)
    tau = torch.randn(5, 3, dtype=D, generator=generator)
    u = .05 * torch.randn(5, 3, dtype=D, generator=generator)
    cell = torch.tensor([[4., .2, .3], [.1, 5., .5], [.5, .4, 4.2]], dtype=D)
    settings = dict(eta=1.1, chunk_size=13)
    inputs = tau, cell, born, eps

    def energy(x):
        return long_range_energy(x, *inputs, **settings)

    k = long_range_ifc(*inputs, **settings)
    assert ifc_diagnostics(k)["row_sum"] < 1e-13
    assert ifc_diagnostics(k)["column_sum"] < 1e-13
    assert torch.linalg.eigvalsh(k)[0] > -1.e-13
    e = energy(u)
    f = long_range_forces(u, *inputs, **settings)
    torch.testing.assert_close(energy(u + EYE[1]), e, rtol=0, atol=1e-14)
    torch.testing.assert_close(long_range_forces(u + EYE[0], *inputs, **settings), f,
                               rtol=0, atol=1e-14)
    assert float(energy(EYE[2].expand_as(u))) < 1e-27
    assert f.sum(0).abs().max() < 1e-13
    torch.testing.assert_close(f, -(k @ u.flatten()).reshape_as(u), atol=1e-14, rtol=0)
    torch.testing.assert_close(-.5 * (f * u).sum(), e, atol=1e-14, rtol=0)
    torch.testing.assert_close(-torch.autograd.functional.jacobian(energy, u), f,
                               atol=1e-14, rtol=0)
    torch.testing.assert_close(torch.autograd.functional.hessian(energy, u).reshape_as(k), k,
                               atol=1e-13, rtol=0)
    perm = [3, 1, 4, 0, 2]
    wrapped = tau + torch.arange(5, dtype=D)[:, None] * cell[0] + EYE[2]
    torch.testing.assert_close(long_range_energy(u[perm], wrapped[perm], cell, born[perm], eps,
                                                 eta=1.1), e, atol=1e-14, rtol=0)
    # A periodic rigid rotation includes the cell and all reference tensors.
    skew = EYE.roll(1, 0) - EYE.roll(1, 1)

    def rotate(angle):
        r = torch.matrix_exp(angle * skew)
        return long_range_energy(u @ r.T, tau @ r.T, cell @ r.T,
                                 r @ born @ r.T, r @ eps @ r.T, **settings)

    angle = tau.new_tensor(.3)
    assert torch.autograd.functional.jacobian(rotate, angle).abs() < 1e-14
    assert torch.autograd.functional.hessian(rotate, angle).abs() < 1e-13

    def strain(x):
        a = EYE + torch.outer(EYE[0], EYE[1]) * x
        return long_range_energy(u @ a, tau @ a, cell @ a, born, eps, **settings)

    assert torch.autograd.gradcheck(strain, angle.requires_grad_())
    assert torch.autograd.gradgradcheck(strain, angle)


@pytest.mark.parametrize("axis", [0, 1])
def test_standing_waves_mesh_limit_and_disrupted_repeat(axis):
    # Restrict support below the first primitive reciprocal vector. This leaves
    # only ±q for this pattern, so both optical and acoustic limits are analytic.
    cell = 3 * EYE
    tau = EYE[:2]
    eps = 5 * EYE
    n = EYE[axis]
    transverse = EYE[2]
    primitive = torch.stack([n, -n]).flatten() / math.sqrt(2.)
    target = primitive @ nonanalytic_correction(Z, eps, cell, n) @ primitive
    gap = math.inf
    for count in (4, 8, 16, 32):
        step = torch.arange(count, dtype=D)[:, None] * n
        sc = cell + (count - 1) * torch.outer(n, n) @ cell
        ref = (tau[None] + (step @ cell)[:, None, :]).reshape(-1, 3)
        z = Z.repeat(count, 1, 1)
        q = cartesian_wavevector(n, sc)
        phase = ((step @ cell) @ q).cos()
        settings = dict(g_cut=1., eta=1.2)
        for sign in [-1, 1]:
            s = (phase[:, None] * torch.tensor([1, sign], dtype=D)).reshape(-1, 1)
            u = s * n / s.norm()
            force = long_range_forces(u, ref, sc, z, eps, **settings)
            stiffness = -(force * u).sum()
            analytical = (target / 2 * (1 - sign * ((tau[1] - tau[0]) @ q).cos())
                          * torch.exp(-.5 * settings["eta"]**2 * (q @ q)))
            torch.testing.assert_close(stiffness, analytical, atol=1e-13, rtol=0)
            if sign == -1:
                assert abs(stiffness - target) < gap
                gap = abs(stiffness - target)
                assert long_range_energy(s * transverse, ref, sc, z, eps, **settings) < 1e-26
                # Homogeneous Γ cannot couple to this mode until symmetry is broken.
                sc_z = z.permute(1, 0, 2).reshape(3, -1)
                assert (sc_z @ u.flatten()).norm() < 1e-13
                disrupted = z.clone()
                disrupted[:2] *= .5
                assert torch.einsum("iab,ib->a", disrupted, u).norm() > .1
                assert not torch.isclose(long_range_energy(u, ref, sc, disrupted, eps, **settings),
                                         stiffness / 2)
            else:
                assert stiffness < q.square().sum() * target
    assert gap < .01 * target


def test_supercell_replication_intensive_ionic_and_extensive_split():
    phi, masses, cell = _pair()
    tau = 1.25 * EYE[:2]
    u = .03 * EYE[:2]
    eps = 5 * EYE
    ionic = projected_response(phi, cell, Z)
    primitive = long_range_energy(u, tau, cell, Z, eps)
    assert primitive > 0
    t = EYE.repeat(2, 1) / math.sqrt(2)
    for n in (2, 3, 5):
        repeated = Z.repeat(n, 1, 1)
        shift = torch.arange(n, dtype=D)[:, None] * cell[0]
        sites = (tau[None] + shift[:, None]).reshape(-1, 3)
        sc = cell.clone()
        sc[0] *= n
        eye = torch.eye(n, dtype=D)
        # Couple cell translations to stabilize the nonzero folded sectors.
        sc_phi = torch.kron(eye, phi) + torch.kron(eye - 1 / n, t @ t.T)
        result = modal_response(sc_phi, masses.repeat(n), sc, repeated, tol_k=1e-8)
        torch.testing.assert_close(result["eps_ion"], ionic, atol=1e-13, rtol=0)
        sc_energy = long_range_energy(u.repeat(n, 1), sites, sc, repeated, eps)
        torch.testing.assert_close(sc_energy, n * primitive, atol=1e-14, rtol=0)


@pytest.mark.parametrize("cutoff", [0., .1, 4.5])
def test_neutral_coulomb_and_second_derivatives(cutoff):
    q = torch.tensor([1., -1.], dtype=D, requires_grad=True)
    p = (.1 * EYE[:2]).requires_grad_()
    pos = (.72 * EYE[1:]).requires_grad_()
    cell = (4 * EYE).requires_grad_()
    args = q, p, pos, cell
    zero = neutral_coulomb(q, p * 0, pos, cell, g_cut=cutoff)
    assert all(torch.isfinite(x).all() for x in zero.values())
    result = neutral_coulomb(*args, g_cut=cutoff, chunk_size=3)
    first = torch.autograd.grad(result["energy"], args, create_graph=True)
    torch.testing.assert_close(result["phi"], first[0], rtol=0, atol=1e-13)
    torch.testing.assert_close(result["field_cart"], -first[1], rtol=0, atol=1e-13)
    assert first[2].sum(0).abs().max() < 1e-13
    if cutoff < 1:
        assert first[2].abs().max() == 0 and first[3].abs().max() == 0
    second = torch.autograd.grad(sum(x.square().sum() for x in first), args)
    assert all(torch.isfinite(x).all() for x in first + second)
    with pytest.raises(ValueError, match="neutral"):
        neutral_coulomb(q + .1, p, pos, cell, g_cut=cutoff)

    def energy(a, dipole, xyz, lattice):
        return neutral_coulomb(a - a.mean(), dipole, xyz, lattice, g_cut=cutoff)["energy"]

    assert torch.autograd.gradcheck(energy, args)
    assert torch.autograd.gradgradcheck(energy, args)


def test_phonopy_born_expansion_and_asymmetric_directional_spectrum(tmp_path):
    from phonopy import Phonopy
    from phonopy.file_IO import parse_BORN
    from phonopy.structure.atoms import PhonopyAtoms

    phi, masses, _, born, eps = _asymmetric()
    cell = torch.tensor([[4., .5, .2], [.1, 4.5, .4], [.3, .7, 4.2]], dtype=D)
    primitive = PhonopyAtoms(symbols=["Ba", "Ti", "O", "O", "O"],
                             scaled_positions=np.random.default_rng(2323).random((5, 3)),
                             cell=cell.numpy(), masses=masses.numpy())
    path = tmp_path / "BORN"
    write_phonopy_born(path, primitive, born, eps)
    params = parse_BORN(primitive, filename=path)
    assert params["factor"] == COULOMB_EV_A
    np.testing.assert_allclose(params["born"], born, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(params["dielectric"], eps)
    # Compare with Phonopy's separate implementation of the directional correction.
    ph = Phonopy(primitive, supercell_matrix=np.eye(3, dtype=int), primitive_matrix=np.eye(3))
    ph.force_constants = phi.reshape(5, 3, 5, 3).permute(0, 2, 1, 3).contiguous().numpy()
    ph.nac_params = {**params, "method": "wang"}
    q = torch.tensor([1., -.3, .4], dtype=D)
    qp = ph.run_qpoints([[0, 0, 0]], nac_q_direction=q.tolist(), with_dynamical_matrices=True)
    expected = np.linalg.eigvalsh(qp.dynamical_matrices[0])[3:]
    correction = nonanalytic_correction(born, eps, cell, cartesian_wavevector(q, cell))
    lo = modal_response(phi + correction, masses, cell, born, tol_k=1e-8)
    np.testing.assert_allclose(expected, lo["k"], rtol=0, atol=1e-13)
    # A centrosymmetric pair of equivalent oxygens requires one BORN line.
    p = [.31, .25, .21]
    symmetric = PhonopyAtoms(symbols=["Ti", "O", "O"], cell=cell.numpy(),
                              scaled_positions=[[0., 0., 0.], p, 1 - np.array(p)])
    z = torch.stack([4 * EYE, -2 * EYE, -2 * EYE])
    write_phonopy_born(path, symmetric, z, eps)
    assert len(path.read_text().splitlines()) == 4
    np.testing.assert_allclose(parse_BORN(symmetric, filename=path)["born"], z, atol=1e-13)
    z[1] += EYE
    z[2] -= EYE
    with pytest.raises(ValueError, match="expansion"):
        write_phonopy_born(path, symmetric, z, eps)



def test_interpolation_exact_supercell_recovery_and_directional_limit():
    from pxd_epc._polar import long_range_q_ifc, interpolate_polar_ifc

    shape = (3, 2, 1)
    repeats = math.prod(shape)
    cell = torch.tensor([[3., .3, .2], [.1, 3., .3], [.2, .4, 3.]], dtype=D)
    eps = 4 * EYE
    reference = EYE[:2] * .8
    grid = torch.cartesian_prod(*(torch.arange(n, dtype=D) for n in shape))
    sc = torch.tensor(shape, dtype=D)[:, None] * cell
    sites = (reference[None, :, :] + (grid @ cell)[:, None, :]).reshape(-1, 3)
    settings = dict(eta=.9, g_cut=3.8)
    sc_phi = long_range_ifc(sites, sc, Z.repeat(repeats, 1, 1), eps, **settings)
    args = reference, cell, Z, eps

    def local(q):
        phase = torch.exp(2j * math.pi * q[0])
        block = torch.stack([torch.stack([q.new_tensor(1.), -phase]),
                             torch.stack([-phase.conj(), q.new_tensor(1.)])])
        return torch.kron(block, EYE) + (1 - (2 * math.pi * q[1]).cos()) * torch.eye(6, dtype=D)

    mesh = []
    for q in grid / torch.tensor(shape):
        wave = torch.exp(2j * math.pi * (grid @ q)) / math.sqrt(repeats)
        b = torch.kron(wave[:, None], torch.eye(6, dtype=D))
        folded = b.mH @ sc_phi.to(torch.complex128) @ b
        torch.testing.assert_close(long_range_q_ifc(q, *args, **settings), folded,
                                   rtol=0, atol=1e-13)
        mesh.append(folded + local(q))
    mesh = torch.stack(mesh).reshape(*shape, 6, 6)
    for q in [*(grid / torch.tensor(shape)), torch.tensor([-.19, .32, .1], dtype=D)]:
        prediction = interpolate_polar_ifc(mesh, q, *args, **settings)
        expected = local(q) + long_range_q_ifc(q, *args, **settings)
        torch.testing.assert_close(prediction, expected, rtol=0, atol=1e-13)
    n = EYE[1]
    limit = interpolate_polar_ifc(mesh, n * 0, *args, direction=n, **settings)
    torch.testing.assert_close(limit, mesh[0, 0, 0] + nonanalytic_correction(Z, eps, cell, n),
                               rtol=0, atol=1e-13)
    with pytest.raises(ValueError, match="directional"):
        interpolate_polar_ifc(mesh, n * .1, *args, direction=n, **settings)

