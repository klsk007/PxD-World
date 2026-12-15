"""PxD-SCF-v1. Variational relaxation of three natural-parity multipole shells.

The independent electronic variable is the *shift* from the trial state.
Only tensors defining the functional and its stationary point are saved for
backward. Neither nonlinear iterations nor Krylov iterates enter autograd.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from e3nn import o3

from .backbone import StandaloneDualParityBackbone
from .flow_epc import GROUPS, NATURAL_GROUP_FOR_ELL, project_channels
from .graph import DifferentiableCrystalGraph
from .model import PxDEPCConfig, PxDEPCModel, sym_tensor_to_voigt
from .screening import COULOMB_EV_A, ScreenedHartreeLayer


@dataclass
class VariationalSCFConfig:
    eta_min: float = 0.25
    drive_init_scale: float = 1e-3
    scf_tol: float | None = None  # absolute RMS, 1e-7 in float32, 1e-11 in float64
    max_scf_iters: int = 30  # zero selects the frozen trial counterfactual
    pcg_tol: float | None = None  # relative residual
    max_pcg_iters: int = 80
    hidden_dim: int = 48
    require_convergence: bool = True

    def __post_init__(self):
        for name in ("eta_min", "scf_tol", "pcg_tol"):
            value = getattr(self, name)
            if name != "eta_min" and value is None:
                continue
            if not 0 < value < math.inf:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 <= self.drive_init_scale < math.inf:
            raise ValueError("drive_init_scale must be finite and nonnegative")
        for name in ("max_scf_iters", "max_pcg_iters", "hidden_dim"):
            value = getattr(self, name)
            if type(value) is not int or value < int(name != "max_scf_iters"):
                raise ValueError(f"Invalid {name}={value!r}")


def _dot(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum()


def _moments(x: Tensor, wq: Tensor, wp: Tensor) -> tuple[Tensor, Tensor]:
    q = x[:, :, 0] @ wq
    p = (x[:, :, 1:4].transpose(1, 2) @ wp)[:, [2, 0, 1]]
    return q - q.mean(), p


def _adjoint(phi: Tensor, field: Tensor, wq: Tensor, wp: Tensor) -> Tensor:
    """Transpose of the neutral moment map, acting on (Phi, -E)."""
    dq = (phi - phi.mean())[:, None] * wq
    dp = -field[:, None, [1, 2, 0]] * wp[:, None]
    return F.pad(torch.cat((dq[..., None], dp), dim=-1), (0, 45))


def _apply_blocks(k: Tensor, x: Tensor, ell: Tensor) -> Tensor:
    # Each 3x3 block acts independently on all m in the same irrep.
    return (k.index_select(1, ell) @ x.mT.unsqueeze(-1)).squeeze(-1).mT


class SCFFunctional(NamedTuple):
    """Geometry-dependent tensors, with the linear Hartree term absorbed into drive.

    pool[m,l] is the incidence matrix from 49 components to seven degrees.
    All methods also work under no_grad. The Hessian is never assembled.
    """

    drive: Tensor
    hardness: Tensor
    u: Tensor
    kappa: Tensor
    y: Tensor
    edge: Tensor
    ell: Tensor
    pool: Tensor
    parity: Tensor
    multiplicity: Tensor
    wq: Tensor
    wp: Tensor
    g: Tensor
    kernel: Tensor
    pos: Tensor
    cosine: Tensor
    sine: Tensor

    def moments(self, x):
        return _moments(x, self.wq, self.wp)

    def _structure_factors(self, q, p):
        chunk = max(1, 2_000_000 // len(q))
        for start in range(0, len(self.g), chunk):
            sl = slice(start, start + chunk)
            g, k = self.g[sl], self.kernel[sl]
            if self.cosine.numel():
                c, s = self.cosine, self.sine
            else:
                angle = g @ self.pos.T
                c, s = angle.cos(), angle.sin()
            gp = g @ p.T
            re = (q * c - gp * s).sum(1)
            im = (-q * s - gp * c).sum(1)
            yield g, k, c, s, re, im

    def reciprocal_energy(self, x):
        """Positive sum of squares including G=0, with no self subtraction."""
        result = x.new_zeros(())
        for _, k, _, _, re, im in self._structure_factors(*self.moments(x)):
            result = result + 0.5 * _dot(k, re.square() + im.square())
        return result

    def _reciprocal(self, x):
        """Apply S^T diag(kernel) S to the neutral moment shift."""
        q, p = self.moments(x)
        phi, field = torch.zeros_like(q), torch.zeros_like(p)
        for g, k, c, s, re, im in self._structure_factors(q, p):
            re, im = k * re, k * im
            phi = phi + re @ c - im @ s
            field = field + (re[:, None] * s + im[:, None] * c).T @ g
        return _adjoint(phi, field, self.wq, self.wp)

    def _bonds(self, x):
        i, j = self.edge
        bj = (x[j] * self.y) @ self.pool
        bi = ((x[i] * self.y) @ self.pool) * self.parity
        return bj + bi, bj - bi

    def _quadratic(self, x):
        # Directed edge energy = (k+ b+^2 + k- b-^2)/4. Keep both
        # endpoints even for a periodic image of the same site.
        i, j = self.edge
        plus, minus = self._bonds(x)
        a, b = 0.5 * self.kappa[0] * plus, 0.5 * self.kappa[1] * minus
        aj = (a + b) @ self.pool.T
        ai = ((a - b) * self.parity) @ self.pool.T
        y = _apply_blocks(self.hardness, x, self.ell)
        y = y.index_add(0, j, self.y * aj).index_add(0, i, self.y * ai)
        return y + self._reciprocal(x)

    def _power(self, x):
        return (x.square() @ self.pool) / self.multiplicity

    def energy(self, x: Tensor) -> Tensor:
        onsite = _dot(x, _apply_blocks(self.hardness, x, self.ell))
        z = self._power(x)
        xc = _dot(self.u, (z / (1 + (1 + z).sqrt())).square())
        plus, minus = self._bonds(x)
        bond = _dot(self.kappa[0], plus.square()) + _dot(self.kappa[1], minus.square())
        return 0.5 * onsite + self.reciprocal_energy(x) + xc + 0.25 * bond - _dot(self.drive, x)

    def _xc_factors(self, x):
        # grad = a x, Hessian = a I + b x x^T in each shell/degree.
        d = self.multiplicity
        z = self._power(x)
        root = (1 + z).sqrt()
        a = (2 * self.u / d) * z / (root * (1 + root))
        b = 2 * self.u / (d.square() * root.pow(3))
        return a, b

    def gradient(self, x: Tensor) -> Tensor:
        a, _ = self._xc_factors(x)
        return self._quadratic(x) + x * (a @ self.pool.T) - self.drive

    def hvp(self, x: Tensor, v: Tensor) -> Tensor:
        a, b = self._xc_factors(x)
        xv = (x * v) @ self.pool
        return self._quadratic(v) + v * (a @ self.pool.T) + x * ((b * xv) @ self.pool.T)

    def inverse_blocks(self):
        return torch.cholesky_inverse(torch.linalg.cholesky(self.hardness))


@torch.no_grad()
def solve_variational_scf(f: SCFFunctional, config: VariationalSCFConfig):
    """Preconditioned Polak-Ribiere+ with curvature step and Armijo backtracking.

    Evaluate the energy *difference* without subtracting nearby energies.
    For Phi(z)=(sqrt(1+z)-1)^2 its exact Taylor remainder after the
    linear term is (sqrt(1+z_new)-sqrt(1+z))^2/sqrt(1+z).
    """
    tol = config.scf_tol or (1e-11 if f.drive.dtype == torch.float64 else 1e-7)
    x = torch.zeros_like(f.drive)
    grad = -f.drive
    energies = [x.new_zeros(())]
    if config.max_scf_iters:
        inv = f.inverse_blocks()
        pre = _apply_blocks(inv, grad, f.ell)
        direction = -pre
    for _ in range(config.max_scf_iters):
        if grad.square().mean() <= tol**2:
            break
        slope = _dot(grad, direction)
        if slope >= 0:
            direction = -pre
            slope = -_dot(grad, pre)
        curvature = _dot(direction, f._quadratic(direction))
        z, zz = f._power(x), f._power(direction)
        cross = 2 * ((x * direction) @ f.pool) / f.multiplicity
        root = (1 + z).sqrt()
        deriv = z / (root * (1 + root))
        quadratic = 0.5 * curvature + _dot(f.u * deriv, zz)
        step = -slope / (2 * quadratic + _dot(f.u, cross.square() / (2 * root.pow(3))))
        for _ in range(32):
            dz = step * (cross + step * zz)
            dr = dz / ((1 + z + dz).sqrt() + root)
            change = step * (slope + step * quadratic) + _dot(f.u, dr.square() / root)
            if change <= 1e-4 * step * slope:
                break
            step = 0.5 * step
        else:
            raise RuntimeError("SCF Armijo search failed to find a finite descent step")
        x = x + step * direction
        energies.append(energies[-1] + change)
        new_grad = f.gradient(x)
        new_pre = _apply_blocks(inv, new_grad, f.ell)
        beta = (_dot(new_pre, new_grad - grad) / _dot(grad, pre)).clamp_min(0)
        direction = -new_pre + beta * direction
        grad, pre = new_grad, new_pre
    rms = grad.square().mean().sqrt()
    return x, dict(
        scf_iters=len(energies) - 1,
        scf_residual_rms=rms,
        scf_residual_max=grad.abs().amax(),
        scf_converged=bool(rms <= tol),
        scf_energy_history=torch.stack(energies),
    )


@torch.no_grad()
def _pcg_solve(f: SCFFunctional, x: Tensor, rhs: Tensor, config: VariationalSCFConfig):
    """Solve the SPD Sternheimer equation at x by preconditioned CG."""
    tol = config.pcg_tol or (1e-12 if rhs.dtype == torch.float64 else 1e-6)
    sol = torch.zeros_like(rhs)
    r = rhs
    norm2 = _dot(r, r)
    if norm2 == 0:
        return sol
    inv = f.inverse_blocks()
    p = _apply_blocks(inv, r, f.ell)
    rz = _dot(r, p)
    for _ in range(config.max_pcg_iters):
        hp = f.hvp(x, p)
        alpha = rz / _dot(p, hp)
        sol = sol + alpha * p
        r = r - alpha * hp
        if _dot(r, r) <= tol**2 * norm2:
            return sol
        z = _apply_blocks(inv, r, f.ell)
        new_rz = _dot(r, z)
        p = z + (new_rz / rz) * p
        rz = new_rz
    raise RuntimeError(f"Sternheimer PCG did not converge in {config.max_pcg_iters} iterations")


def _partial_vjp(fn, inputs, cotangent):
    """Differentiate only the designated slots, keeping their higher derivatives.

    A view creates a separate node for each partial derivative. The stationary
    point and adjoint share upstream tensors but never depend on these views.
    Detaching them here would incorrectly drop their response in double backward.
    """
    higher = torch.is_grad_enabled()
    with torch.enable_grad():
        slots = [t.view_as(t) if t.requires_grad else t for t in inputs]
        active = [t for t in slots if t.requires_grad]
        if not active:
            return (None,) * len(slots)
        out = fn(*slots)
        if not out.requires_grad:
            return (None,) * len(slots)
        grads = iter(
            torch.autograd.grad(out, active, grad_outputs=cotangent, allow_unused=True, create_graph=higher)
        )
    return tuple(next(grads) if t.requires_grad else None for t in slots)


class ImplicitPCGSolve(torch.autograd.Function):
    """Linear implicit solve with d lambda = H^-1 (d rhs - dH lambda)."""

    @staticmethod
    def forward(ctx, config, rhs, x, *inputs):
        sol = _pcg_solve(SCFFunctional(*inputs), x, rhs, config)
        ctx.config = config
        ctx.save_for_backward(sol, x, *inputs)
        return sol

    @staticmethod
    def backward(ctx, grad_sol):
        sol, x, *inputs = ctx.saved_tensors
        adj = ImplicitPCGSolve.apply(ctx.config, grad_sol, x, *inputs)
        partials = _partial_vjp(
            lambda point, *args: SCFFunctional(*args).hvp(point, sol),
            (x, *inputs),
            -adj,
        )
        return None, adj, *partials


class ImplicitVariationalSCF(torch.autograd.Function):
    """Attach the derivative of the nonlinear root, including dH/d(delta).

    Saving the returned root (rather than its detached input) lets the
    adjoint itself traverse the implicit solution in second derivatives.
    """

    @staticmethod
    def forward(ctx, config, root, *inputs):
        out = root.clone()
        ctx.config = config
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(out, *inputs)
        return out

    @staticmethod
    def backward(ctx, grad_root):
        if grad_root is None:
            return (None,) * len(ctx.needs_input_grad)
        x, *inputs = ctx.saved_tensors
        adj = ImplicitPCGSolve.apply(ctx.config, grad_root, x, *inputs)
        partials = _partial_vjp(lambda *args: SCFFunctional(*args).gradient(x), inputs, -adj)
        return None, None, *partials


class _StationaryEnergy(torch.autograd.Function):
    """Envelope derivative at fixed delta, with live delta in force training."""

    @staticmethod
    def forward(ctx, x, *inputs):
        ctx.save_for_backward(x, *inputs)
        return SCFFunctional(*inputs).energy(x)

    @staticmethod
    def backward(ctx, grad_energy):
        x, *inputs = ctx.saved_tensors
        return None, *_partial_vjp(lambda *args: SCFFunctional(*args).energy(x), inputs, grad_energy)


def _envelope(t):
    t = t.clamp(max=1)
    return (1 - t).pow(3) * (1 + 3 * t + 6 * t.square())


def _reciprocal_factors(hartree, pos, cell, k_tf, disabled):
    if disabled or hartree.g_cutoff <= 0:
        empty = pos.new_empty(0)
        return pos.new_empty((0, 3)), empty, empty, empty
    g, norm, taper, volume = hartree._reciprocal_vectors(cell)
    g2 = norm.square()
    prefactor = 4 * math.pi * COULOMB_EV_A / volume
    kernel = prefactor * (-(hartree.smearing**2) * g2).exp() / (g2 + k_tf.square()) * taper
    g = F.pad(g, (0, 0, 0, 1))
    kernel = torch.cat((kernel, (prefactor / k_tf.square()).reshape(1)))
    # Reuse phases in every SCF and adjoint iteration for ordinary cells.
    if len(g) * len(pos) <= 2_000_000:
        angle = g @ pos.T
        return g, kernel, angle.cos(), angle.sin()
    return g, kernel, pos.new_empty(0), pos.new_empty(0)


class VariationalMultipoleSCF(nn.Module):
    """Predict a strictly convex functional and minimize it at each geometry."""

    def __init__(self, config: VariationalSCFConfig | None = None, *, cutoff: float = 4.0):
        super().__init__()
        self.config = config or VariationalSCFConfig()
        self.cutoff = cutoff
        width = self.config.hidden_dim
        self.species = nn.Embedding(100, 8)
        self.site_net = nn.Sequential(nn.Linear(64 + 8, width), nn.SiLU())
        self.factor = nn.Linear(width, 7 * 3 * 3)
        self.anharmonic = nn.Linear(width, 3 * 7)
        self.edge_net = nn.Sequential(nn.Linear(2 * width + 8, width), nn.SiLU())
        self.bond = nn.Linear(width, 2 * 3 * 7)
        self.drive_edge = nn.Linear(width, 3 * 7)
        self.drive_site = nn.ModuleList(
            nn.Linear(GROUPS[NATURAL_GROUP_FOR_ELL[degree]][0], 3, bias=False) for degree in range(7)
        )
        self.w_q = nn.Parameter(torch.tensor([0.012, -0.009, 0.006]))
        self.w_p = nn.Parameter(torch.tensor([0.010, 0.006, -0.008]))
        ell = torch.tensor([degree for degree in range(7) for _ in range(2 * degree + 1)])
        self.register_buffer("ell", ell, persistent=False)
        self.register_buffer("pool", F.one_hot(ell, 7).to(self.w_q), persistent=False)
        self.register_buffer("parity", torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]), persistent=False)
        self.register_buffer("multiplicity", torch.arange(1.0, 14.0, 2.0), persistent=False)
        self.register_buffer("identity", torch.eye(3), persistent=False)
        self.register_buffer("frequencies", torch.arange(1.0, 9.0), persistent=False)
        # Small positive edge stiffness keeps the site preconditioner effective
        # even for high coordination. Scale the initial weights, never the gradients.
        scale = self.config.drive_init_scale
        with torch.no_grad():
            self.bond.bias.fill_(-4.5)
            for proj in self.drive_site:
                proj.weight.mul_(scale)
            self.drive_edge.weight.mul_(0.1 * scale)
            self.drive_edge.bias.mul_(0.1 * scale)
            if scale == 0:
                # Preserve the zero shift even with a nonzero pretrained Phi0, E0.
                self.w_q.zero_()
                self.w_p.zero_()

    def functional(
        self,
        h_1: Tensor,
        s_1: Tensor,
        z: Tensor,
        edge: Tensor,
        vec_cyclic: Tensor,
        pos_def: Tensor,
        cell_def: Tensor,
        screening: dict,
        hartree: ScreenedHartreeLayer,
        *,
        disable_screening: bool = False,
    ) -> SCFFunctional:
        site = self.site_net(torch.cat((s_1, self.species(z)), dim=1))
        factor = self.identity + 0.1 * self.factor(site).reshape(-1, 7, 3, 3)
        k = self.config.eta_min * self.identity + factor @ factor.mT
        u = F.softplus(self.anharmonic(site)).reshape(-1, 3, 7)

        i, j = edge
        t = vec_cyclic.norm(dim=1) / self.cutoff
        env = _envelope(t)[:, None, None]
        rbf = (math.pi * t[:, None] * self.frequencies).sin()
        features = self.edge_net(torch.cat((site[i], site[j], rbf), dim=1))
        kappa = F.softplus(self.bond(features)).view(-1, 2, 3, 7).transpose(0, 1) * env
        sh = o3.spherical_harmonics(list(range(7)), vec_cyclic, normalize=True, normalization="component")[
            :, None, :
        ]
        y = sh * self.multiplicity.rsqrt()[self.ell]

        parts = []
        for degree, proj in enumerate(self.drive_site):
            n, _, _, sl = GROUPS[NATURAL_GROUP_FOR_ELL[degree]]
            parts.append(project_channels(proj, h_1[:, sl].reshape(len(z), n, 2 * degree + 1)))
        drive = torch.cat(parts, dim=2)
        radial = self.drive_edge(features).view(-1, 3, 7) * env
        drive = drive.index_add(0, i, (radial @ self.pool.T) * sh)

        wq, wp = self.w_q, self.w_p
        if disable_screening:
            wq, wp = torch.zeros_like(wq), torch.zeros_like(wp)
        # Delta E_screen + E_self_iso(delta) leaves this linear term
        # and the positive reciprocal quadratic form only.
        drive = drive - _adjoint(screening["phi"], screening["field_cart"], wq, wp)
        g, kernel, c, s = _reciprocal_factors(
            hartree, pos_def, cell_def, screening["k_tf"], disable_screening
        )
        return SCFFunctional(
            drive,
            k,
            u,
            kappa,
            y,
            edge,
            self.ell,
            self.pool,
            self.parity,
            self.multiplicity,
            wq,
            wp,
            g,
            kernel,
            pos_def,
            c,
            s,
        )

    def forward(
        self,
        f: SCFFunctional,
        *,
        caller_pos_grad: bool = False,
        scf_max_iters: int | None = None,
        frozen_delta: Tensor | None = None,
    ):
        config = self.config if scf_max_iters is None else replace(self.config, max_scf_iters=scf_max_iters)
        if frozen_delta is not None:
            if frozen_delta.shape != f.drive.shape:
                raise ValueError("frozen_delta must have shape (N, 3, 49)")
            x = frozen_delta.detach()
            with torch.no_grad():
                grad = f.gradient(x)
                info = dict(
                    scf_iters=0,
                    scf_converged=False,
                    scf_residual_rms=grad.square().mean().sqrt(),
                    scf_residual_max=grad.abs().amax(),
                    scf_energy_history=f.energy(x).reshape(1),
                )
        else:
            x, info = solve_variational_scf(f, config)
            if config.max_scf_iters and config.require_convergence and not info["scf_converged"]:
                raise RuntimeError(
                    f"SCF did not converge in {config.max_scf_iters} iterations "
                    f"(residual RMS {float(info['scf_residual_rms']):.3e})"
                )

        response = (self.training or caller_pos_grad) and config.max_scf_iters > 0 and frozen_delta is None
        if response:
            x = ImplicitVariationalSCF.apply(config, x, *f)
        if response and not caller_pos_grad:
            energy = _StationaryEnergy.apply(x, *f)
        else:
            energy = f.energy(x)
        return dict(delta_coeff_scf=x, energy_scf_relax=energy, **info)


class PxDSCFModel(nn.Module):
    """Take ownership of the trial model and enable C2 cutoff tails for SCF.

    Energy components and flow_info["screening"] refer to the trial state.
    Top-level coefficients, moments, potentials, DOS and probes are relaxed.
    """

    def __init__(
        self,
        base: PxDEPCModel | None = None,
        scf_config: VariationalSCFConfig | None = None,
        *,
        config: PxDEPCConfig | None = None,
        **model_kwargs,
    ):
        super().__init__()
        if isinstance(config, VariationalSCFConfig):
            if scf_config is not None:
                raise ValueError(
                    "Pass VariationalSCFConfig as `scf_config=` or `config=`, not both"
                )
            scf_config = config
            config = None
        if base is not None and (config is not None or model_kwargs):
            raise ValueError("Pass either a constructed base model or EPC construction arguments")
        self.base = base if base is not None else PxDEPCModel(config=config, **model_kwargs)
        # A smooth new bond term alone would still inherit the C1 edge
        # dependence of the trial features. Only the wrapped modules opt in.
        for module in (
            self.bridge.moments,
            self.bridge.branch,
            self.bridge.flow_refiner,
            self.decoder,
            self.epc_head,
        ):
            module.c2_cutoff = True
        if isinstance(self.backbone, StandaloneDualParityBackbone):
            for module in (self.backbone, *self.backbone.blocks):
                module.c2_cutoff = True
        self.bridge.flow_refiner.hartree.enable_c2_taper()
        self.scf_layer = VariationalMultipoleSCF(scf_config, cutoff=self.config.cutoff).to(
            device=self.dev, dtype=self._inference_dtype()
        )
        self.train(self.base.training)
        self._restore_angular_precision()

    @property
    def config(self):
        return self.base.config

    @property
    def dev(self):
        return self.base.dev

    @property
    def backbone(self):
        return self.base.backbone

    @property
    def bridge(self):
        return self.base.bridge

    @property
    def decoder(self):
        return self.base.decoder

    @property
    def epc_head(self):
        return self.base.epc_head

    @property
    def dos_head(self):
        return self.base.dos_head

    @property
    def wannier_head(self):
        return getattr(self.base, "wannier_head", None)

    def _inference_dtype(self, dtype=None):
        return self.base._inference_dtype(dtype)

    @torch.no_grad()
    def _restore_angular_precision(self):
        # .double() alone retains the FP32 rounding of e3nn constants.
        # Recompute only fixed CG tables and preserve the saved phase convention.
        if self._inference_dtype() != torch.float64:
            return
        for name, buf in self.base.named_buffers():
            if name.startswith("bridge.bridge.cg_") or (
                name.startswith("backbone.blocks.") and ".w3j_cross_" in name
            ):
                cg = o3.wigner_3j(*(n // 2 for n in buf.shape), dtype=buf.dtype, device=buf.device)
                cg = cg * math.sqrt(buf.shape[-1])
                buf.copy_(cg * _dot(buf, cg).sign())

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self._restore_angular_precision()
        return self

    def load_pxd_bridge_checkpoint(self, path):
        result = self.base.load_pxd_bridge_checkpoint(path)
        self._restore_angular_precision()
        return result

    def forward_graph(
        self,
        graph: DifferentiableCrystalGraph,
        compute_forces=True,
        compute_stress=False,
        decompose_forces=False,
        flow_steps=None,
        probe_tuple=None,
        *,
        disable_screening=False,
        scf_max_iters=None,
        frozen_delta=None,
        return_functional=False,
    ):
        """Solve SCF on the strained geometry. frozen_delta clamps a supplied shift for DFPT."""
        compute_forces = compute_forces or decompose_forces
        caller_pos_grad = bool(graph.pos.requires_grad or graph.cell.requires_grad)
        higher = self.training or caller_pos_grad
        mechanical = compute_forces or compute_stress
        pos = graph.pos
        if mechanical and not pos.requires_grad:
            pos = pos.detach().clone().requires_grad_(True)
        strain = pos.new_zeros(3, 3, requires_grad=True) if compute_stress else None
        with torch.set_grad_enabled(higher or mechanical):
            pos_def, cell_def, _, vec = graph.deformed_geometry(pos=pos, strain_raw=strain)
            trial_graph = replace(graph, pos=pos_def, cell=cell_def)
            if decompose_forces and not higher:
                # In inference mode without outer pos.requires_grad, base force decomposition
                # only needs first-order VJPs; passing pos_def.requires_grad=True would trigger
                # 5 redundant create_graph=True double-backward passes through 30M EqV3.
                base_decomp = self.base.forward_graph(
                    replace(graph, pos=pos_def.detach(), cell=cell_def.detach()),
                    compute_forces=True,
                    decompose_forces=True,
                    flow_steps=flow_steps,
                    disable_screening=disable_screening,
                )
                out = self.base.forward_graph(
                    trial_graph,
                    compute_forces=False,
                    decompose_forces=False,
                    flow_steps=flow_steps,
                    disable_screening=disable_screening,
                )
                for k_dec in (
                    "forces",
                    "forces_base",
                    "forces_epc_direct",
                    "forces_coeff_feedback",
                    "forces_screen_feedback",
                    "forces_latent_electronic",
                    "forces_electronic_joint",
                    "forces_density_feedback",
                ):
                    if k_dec in base_decomp:
                        out[k_dec] = base_decomp[k_dec]
                del base_decomp
            else:
                out = self.base.forward_graph(
                    trial_graph,
                    compute_forces=decompose_forces,
                    decompose_forces=decompose_forces,
                    flow_steps=flow_steps,
                    disable_screening=disable_screening,
                )
            flow = out["flow_info"]
            screening = flow["screening"]
            hartree = self.bridge.flow_refiner.hartree
            if decompose_forces:
                # Independent slots for the explicit geometry and trial screening
                # state let us attribute the extra force by the same VJP convention
                # as PxDEPCModel, including the cross term with the trial field.
                explicit = pos.clone()
                pos_def, cell_def, _, vec = graph.deformed_geometry(pos=explicit, strain_raw=strain)
                moments = [out[key].clone() for key in ("charges", "dipoles_cart", "k_tf")]
                if not disable_screening:
                    screening = hartree.solve_electrostatics(*moments, pos_def, cell_def)

            f = self.scf_layer.functional(
                out["h_1"],
                flow["s_1"],
                graph.z,
                graph.edge_index,
                vec,
                pos_def,
                cell_def,
                screening,
                hartree,
                disable_screening=disable_screening,
            )
            out.update(
                self.scf_layer(
                    f,
                    caller_pos_grad=caller_pos_grad,
                    scf_max_iters=scf_max_iters,
                    frozen_delta=frozen_delta,
                )
            )
            if return_functional:
                out["scf_functional"] = f
            x = out["delta_coeff_scf"]
            relax = out["energy_scf_relax"]
            out["energy"] = out["energy"] + relax
            out["coeff_trial"] = out["coeff"]
            out["coeff"] = coeff = out["coeff_trial"] + x
            if not disable_screening:
                dq, dp = f.moments(x)
                q, p = out["charges"] + dq, out["dipoles_cart"] + dp
                total = hartree.solve_electrostatics(q, p, out["k_tf"], pos_def, cell_def)
                out.update(charges=q, dipoles_cart=p, phi=total["phi"], field_cart=total["field_cart"])
            if self.dos_head is not None:
                out["dos_ef"] = self.dos_head(flow["s_1"], coeff, out["k_tf"], graph.z)
            if probe_tuple is not None:
                out["probe_density"] = self.decoder.field(coeff, graph.z, *probe_tuple)

            if mechanical:
                targets = [pos] + ([strain] if compute_stress else [])
                # Also handle isolated sites with no geometric dependence.
                energy = out["energy"] + 0.0 * sum(t.sum() for t in targets)
                grads = torch.autograd.grad(
                    energy,
                    targets,
                    create_graph=higher,
                    retain_graph=higher or decompose_forces,
                )
                if compute_forces:
                    forces = -grads[0]
                    if decompose_forces:
                        self._decompose(out, forces, pos, explicit, moments, higher)
                    out["forces"] = forces
                if compute_stress:
                    stress = grads[-1] / cell_def.det().abs()
                    out["stress_tensor"] = 0.5 * (stress + stress.T)
                    out["stress"] = sym_tensor_to_voigt(stress)
            return out

    @staticmethod
    def _decompose(out, forces, pos, explicit, moments, higher):
        active = [t for t in moments if t.requires_grad]
        direct, *grad = torch.autograd.grad(
            out["energy_scf_relax"] + explicit.sum() * 0,
            [explicit, *active],
            create_graph=higher,
            retain_graph=True,
            allow_unused=True,
        )
        out["forces_scf_relax"] = forces - out["forces"]
        out["forces_epc_direct"] = out["forces_epc_direct"] - direct
        pairs = [(v, g) for v, g in zip(active, grad) if g is not None]
        if pairs:
            variables, weights = zip(*pairs)
            (feedback,) = torch.autograd.grad(
                variables,
                pos,
                grad_outputs=weights,
                create_graph=higher,
                retain_graph=higher,
                allow_unused=True,
            )
            if feedback is not None:
                out["forces_screen_feedback"] = out["forces_screen_feedback"] - feedback
        joint = forces - out["forces_base"] - out["forces_epc_direct"]
        out["forces_electronic_joint"] = joint
        out["forces_latent_electronic"] = joint - out["forces_coeff_feedback"] - out["forces_screen_feedback"]

    @torch.no_grad()
    def predict_grid_density(self, atoms, grid_shape, coeff=None, chunk_size=32768, dtype=None):
        from .graph import build_crystal_graph

        self.eval()
        if coeff is None:
            graph = build_crystal_graph(
                atoms, self.config.cutoff, device=self.dev, dtype=self._inference_dtype(dtype)
            )
            coeff = self.forward_graph(graph, compute_forces=False)["coeff"]
        return self.base.predict_grid_density(atoms, grid_shape, coeff, chunk_size, dtype)

    def save_checkpoint(self, path, extra=None):
        state = self.scf_layer.state_dict()
        self._check_state(state)
        metadata = dict(scf_version="PxD-SCF-v1", scf_config=asdict(self.scf_layer.config), scf_layer=state)
        if extra and extra.keys() & metadata.keys():
            raise ValueError("Cannot override SCF checkpoint keys")
        self.base.save_checkpoint(path, extra={**metadata, **(extra or {})})

    @staticmethod
    def _check_state(state, dtype=None):
        for name, value in state.items():
            if not isinstance(value, Tensor) or not torch.isfinite(value.to(dtype=dtype)).all():
                raise ValueError(f"Invalid or non-finite SCF tensor {name}")

    @classmethod
    def _read_scf(cls, path, dtype):
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
        if not isinstance(state, dict):
            raise ValueError(f"Checkpoint {path} must contain a dictionary")
        if not any(k in state for k in ("scf_config", "scf_layer", "scf_version")):
            return None, None  # upstream EPC warm start
        if (
            state.get("scf_version") != "PxD-SCF-v1"
            or not isinstance(state.get("scf_config"), dict)
            or not isinstance(state.get("scf_layer"), dict)
        ):
            raise ValueError("Incomplete or incompatible PxD-SCF-v1 checkpoint")
        cls._check_state(state["scf_layer"], dtype)
        return VariationalSCFConfig(**state["scf_config"]), state["scf_layer"]

    @classmethod
    def from_checkpoint(cls, ckpt_path, *, scf_config=None, allow_warm_start: bool = False, **kwargs):
        saved, weights = cls._read_scf(ckpt_path, kwargs.get("dtype"))
        if saved is None and not allow_warm_start:
            raise ValueError(
                f"Checkpoint {ckpt_path} does not contain variational SCF state (PxD-SCF-v1). "
                "Load it with PxDEPCModel.from_checkpoint(), or pass allow_warm_start=True "
                "to initialize a fresh variational SCF layer on top of it."
            )
        base = PxDEPCModel.from_checkpoint(ckpt_path, _allow_scf_payload=True, **kwargs)
        model = cls(base, scf_config or saved)
        if saved is not None:
            model.scf_layer.load_state_dict(weights, strict=True)
        return model

    def load_epc_checkpoint(self, path, *, allow_epc_only: bool = False, **kwargs):
        saved, weights = self._read_scf(path, None)
        if saved is None and not allow_epc_only:
            raise ValueError(
                f"Checkpoint {path} does not contain variational SCF state (PxD-SCF-v1). "
                "Pass allow_epc_only=True to reload only the base EPC weights while keeping the current SCF layer."
            )
        if saved is not None and saved.hidden_dim != self.scf_layer.config.hidden_dim:
            raise ValueError("SCF hidden_dim differs from checkpoint. Use from_checkpoint().")
        self.base.load_epc_checkpoint(path, **kwargs)
        self._restore_angular_precision()
        self.scf_layer.to(dtype=self._inference_dtype())
        if saved is not None:
            self.scf_layer.load_state_dict(weights, strict=True)
            self.scf_layer.config = saved
