"""Commensurate finite-displacement phonons and PxD-SCF relaxation curvature.

Rows of eigenvectors are unit mass-weighted modes, with the displacement
of atom a in image R proportional to exp(2πi q·R) e_a/sqrt(M_a).  In
particular the phase excludes the basis position. Energies are signed meV.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch
from ase import Atoms
from scipy.constants import atomic_mass, electron_volt, hbar

from .graph import build_crystal_graph
from .variational_scf import (
    _FrozenBackbonePass, _dipole_grad, _pcg_solve, solve_variational_scf,
)

MEV_PER_SQRT_EV_AMU_A2 = hbar * 1e3 / electron_volt * np.sqrt(
    electron_volt / atomic_mass / 1e-20
)


def frozen_backbone_forces(model, atoms: Atoms, seed=42) -> np.ndarray:
    """Differentiate the frozen OMat24 energy, excluding all PxD residual heads."""
    if model.training or any(p.requires_grad for p in model.backbone.parameters()):
        raise ValueError("Use a frozen evaluation model")
    graph = build_crystal_graph(atoms, device=model.dev)
    with torch.enable_grad(), torch.random.fork_rng(
        devices=[graph.pos.device] if graph.pos.is_cuda else []
    ):
        torch.manual_seed(seed)
        pos = graph.pos.requires_grad_()
        _, _, _, vec = graph.deformed_geometry()
        energy, _, _ = model.backbone(graph.z, pos, graph.cell, graph.edge_index, vec)
        force = -torch.autograd.grad(energy, pos)[0]
    return force.detach().cpu().double().numpy()


def commensurate_modes(phi, masses, site, images, repeats):
    """Project a supercell Hessian in eV/Å² onto all commensurate modes.

    site and images map each atom to its primitive index and lattice shift.
    Average over all possible origins and project rigid translations at Γ.
    """
    masses = np.asarray(masses)
    site, images, repeats = map(np.asarray, (site, images, repeats))
    n = len(masses)
    nc = int(np.prod(repeats))
    if len(site) != n * nc or phi.shape != (3 * n * nc,) * 2 or np.any(masses <= 0):
        raise ValueError("Inconsistent cell dimensions or masses")
    if len(np.unique(np.c_[site, images % repeats], axis=0)) != n * nc:
        raise ValueError("Supercell mapping is not one to one")
    phi = (phi + phi.T) / 2
    qpoints = np.array(list(np.ndindex(*repeats))) / repeats
    maps = np.eye(n)[site] / np.sqrt(nc * masses[site, None])
    rigid = np.kron(np.sqrt(masses[:, None] / masses.sum()), np.eye(3))
    internal = np.eye(3 * n) - rigid @ rigid.T
    eig, modes = [], []
    for iq, q in enumerate(qpoints):
        phase = np.real_if_close(np.exp(2j * np.pi * (images @ q)))
        basis = np.kron(maps * phase[:, None], np.eye(3))
        dyn = basis.conj().T @ phi @ basis
        if iq == 0:
            dyn = internal @ dyn @ internal
        w2, u = np.linalg.eigh(dyn)
        w2[np.abs(w2) < 1e-12] = 0
        eig.append(np.sign(w2) * np.sqrt(np.abs(w2)) * MEV_PER_SQRT_EV_AMU_A2)
        modes.append(u.T.reshape(3 * n, n, 3))
    return dict(qpoints=qpoints, energies_meV=np.array(eig),
                eigenvectors=np.array(modes), masses=masses)


def finite_displacement_phonons(atoms, force, repeats=(2, 2, 2), step=0.01):
    """Symmetry-reduced central differences from an ASE force callback."""
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms

    unit = PhonopyAtoms(symbols=atoms.get_chemical_symbols(), cell=atoms.cell.array,
                        scaled_positions=atoms.get_scaled_positions(wrap=False),
                        masses=atoms.get_masses())
    ph = Phonopy(unit, supercell_matrix=np.diag(repeats), primitive_matrix=np.eye(3))
    ph.generate_displacements(distance=step, is_plusminus=True)
    forces = []
    for displaced in ph.supercells_with_displacements:
        supercell = Atoms(symbols=displaced.symbols, positions=displaced.positions,
                          cell=displaced.cell, pbc=True, masses=displaced.masses)
        f = np.asarray(force(supercell), dtype=float)
        if f.shape != (len(supercell), 3) or not np.all(np.isfinite(f)):
            raise ValueError("Invalid forces")
        forces.append(f)
    forces = np.array(forces)
    drift = forces.mean(1, keepdims=True)
    ph.forces = forces - drift
    ph.produce_force_constants(calculate_full_force_constants=True,
                               fc_calculator="traditional", show_drift=False)
    sc = ph.supercell
    site = np.array([ph.primitive.p2p_map[s] for s in ph.primitive.s2p_map])
    shifts = (sc.positions - atoms.positions[site]) @ np.linalg.inv(atoms.cell.array)
    if not np.allclose(shifts, shifts.round(), atol=1e-6):
        raise ValueError("Unexpected primitive cell mapping")
    images = shifts.round().astype(int)
    phi = ph.force_constants.transpose(0, 2, 1, 3).reshape(3 * len(sc), -1)
    modes = commensurate_modes(phi, atoms.get_masses(), site, images, repeats)
    return dict(**modes, displacements=np.asarray(ph.displacements), forces=forces,
                site=site, images=images, phi=phi, max_force_drift=np.abs(drift).max())


def scf_relaxation_form(model, graph):
    """Build v -> (Cv)^T H^-1 (Cv) for the checkpoint's variational shift.

    Differentiate grad_x E(x*,R) at fixed x* using a dummy cotangent,
    then differentiate the contraction with v with respect to the cotangent.
    The EqV3 derivative uses replayed random frames and forward AD. No
    geometry difference enters C, and the solver applies the analytical
    projected Hessian in double precision at the stationary point.
    """
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("Use a frozen evaluation model")
    bb = _FrozenBackbonePass(model.backbone, graph, stress=False)
    pos = graph.pos.detach().clone().requires_grad_()
    r, cell, _, vec = graph.deformed_geometry(pos=pos)
    h, flow = model.bridge(*bb.leaves, graph.z, r, cell, graph.edge_index, vec,
                           physical_basis=model.decoder)
    f = model.scf_layer.functional(h, flow["s_1"], graph.z, graph.edge_index, vec,
                                   r, cell, flow["screening"], model.bridge.flow_refiner.hartree)
    f = type(f)(*(t.double() if t.is_floating_point() else t for t in f))
    wq, wp = model.decoder.moment_weights(graph.z, torch.float64)
    f = f._replace(wq=wq, wp=wp)
    f = f._replace(drive=f.project(f.drive))
    cfg = replace(model.scf_layer.config, scf_tol=1e-11, pcg_tol=1e-11)
    x, diag = solve_variational_scf(f, cfg)
    if not diag["scf_converged"]:
        raise RuntimeError(f"SCF failed: {diag}")
    probe = torch.randn_like(x, requires_grad=True)
    mixed, = _dipole_grad((f.gradient(x) * probe).sum(), pos, higher=True,
                          retain_graph=False, bb=bb)
    stats = dict(scf_iters=diag["scf_iters"], scf_rms=float(diag["scf_residual_rms"]),
                 max_pcg_relative_residual=0., max_adjoint_abs_error=0.)

    def form(direction):
        v = torch.as_tensor(direction, dtype=pos.dtype, device=pos.device)
        rhs, = torch.autograd.grad(mixed, probe, v, retain_graph=True)
        with torch.no_grad():
            adj = (mixed.double() * v.double()).sum() - (rhs * probe).sum()
            stats["max_adjoint_abs_error"] = max(stats["max_adjoint_abs_error"], abs(float(adj)))
            response = _pcg_solve(f, x, rhs, cfg)
            err = (f.hvp(x, response) - rhs).norm() / rhs.norm().clamp_min(1e-30)
            stats["max_pcg_relative_residual"] = max(stats["max_pcg_relative_residual"], float(err))
            value = float((response * rhs).sum())
            if not np.isfinite(value) or value < 0 or not err < 1e-8:
                raise RuntimeError("Invalid SCF relaxation curvature")
            return value

    return form, stats


def mode_softening(model, atoms, modes, repeats=(2, 2, 2)):
    """Project onto modes of a repeated cell. Zero-frequency ratios are undefined."""
    images = np.array(list(np.ndindex(*repeats)))
    graph = build_crystal_graph(atoms.repeat(repeats), device=model.dev)
    form, stats = scf_relaxation_form(model, graph)
    energies = modes["energies_meV"]
    curvature = np.zeros_like(energies)
    for iq, q in enumerate(modes["qpoints"]):
        phase = np.exp(2j * np.pi * (images @ q)) / np.sqrt(len(images))
        for im, e in enumerate(modes["eigenvectors"][iq]):
            if energies[iq, im] == 0:
                continue
            v = (phase[:, None, None] * e / np.sqrt(modes["masses"][:, None])).reshape(-1, 3)
            curvature[iq, im] = form(v.real.copy())
            if np.max(np.abs(v.imag)) > 1e-12:
                curvature[iq, im] += form(v.imag.copy())
    w2 = energies * abs(energies) / MEV_PER_SQRT_EV_AMU_A2**2
    ratio = np.divide(curvature, w2, where=w2 != 0, out=np.full_like(w2, np.nan))
    return ratio, stats


def softening_correlation(energies_meV, softening, lambda_qnu, *, degeneracy_meV=1e-4):
    """Compare model softening with EPC using invariant multiplet averages.

    The first row is Gamma and each row must be sorted by signed energy. At
    finite q the upper 3N-3 modes are a rank selection. No character matching
    is inferred. Drop any multiplet straddling the acoustic/optical cutoff.
    """
    from scipy.stats import rankdata

    energy, ratio, lam = (np.asarray(a, float) for a in (energies_meV, softening, lambda_qnu))
    if (energy.ndim != 2 or len(energy) == 0 or energy.shape[1] < 4
            or ratio.shape != energy.shape or lam.shape != energy.shape
            or not np.isfinite(energy).all() or np.any(np.diff(energy, axis=1) < 0)
            or not np.isfinite(degeneracy_meV) or degeneracy_meV < 0):
        raise ValueError("Expected sorted (nq, 3N) arrays and a nonnegative degeneracy tolerance")
    samples = []
    skipped = []
    for iq, values in enumerate(energy):
        start = 0
        while start < len(values):
            end = start + 1
            while end < len(values) and values[end] - values[start] <= degeneracy_meV:
                end += 1
            if end > 3:
                idx = (iq, slice(start, end))
                label = dict(iq=iq, ranks_1based=[start + 1, end])
                if start < 3:
                    skipped.append(dict(**label, reason="crosses rank cutoff"))
                elif (values[start] <= 0 or not np.isfinite(ratio[idx]).all()
                      or not np.isfinite(lam[idx]).all()):
                    skipped.append(dict(**label, reason="nonpositive energy or undefined response"))
                else:
                    samples.append(dict(**label, energy_meV=float(energy[idx].mean()),
                                        softening=float(ratio[idx].mean()),
                                        lambda_qnu=float(lam[idx].mean())))
            start = end

    def correlation(x, y):
        if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
            return None
        return float(np.corrcoef(x, y)[0, 1])

    def summarize(rows):
        x = np.array([s["softening"] for s in rows])
        y = np.array([s["lambda_qnu"] for s in rows])
        return dict(n_multiplets=len(rows), pearson=correlation(x, y),
                    spearman=correlation(rankdata(x), rankdata(y)))

    return dict(
        gamma=summarize([s for s in samples if s["iq"] == 0]),
        optical=summarize(samples),
        degeneracy_meV=degeneracy_meV, multiplets=samples, excluded=skipped,
        caveats=[
            "Unweighted means within each degenerate set; each set counts once per q.",
            "Optical means ranks 4 and above including Gamma. At branch crossings the mode character may change.",
            "Small Gamma samples and symmetry-related q points preclude independent-sample inference. "
            "Correlations are descriptive; null means fewer than three sets or zero variance.",
        ],
    )
