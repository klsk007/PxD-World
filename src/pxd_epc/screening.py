"""Differentiable Reciprocal-Space Thomas-Fermi / Yukawa Screened Electrostatics.

Models long-range charge transfer and metallic dielectric screening of phonon-induced
multipoles in compressed hydride superconductors:

    epsilon(G) = 1 + k_TF^2 / G^2
    K(G)       = (4 * pi / Omega) * exp(-eta^2 * G^2) / (G^2 + k_TF^2) * w_taper(G)

Features:
  1. Strict unit-cell charge neutrality projection: sum_I q_I == 0.
  2. Supercell-extensive continuous isolated single-source self-interaction subtraction
     (strictly invariant under arbitrary N1 x N2 x N3 supercell replication, with zero
     spurious self-force or lattice-anisotropy dipole self-torque).
  3. C^1-smooth raised-cosine reciprocal cutoff w_taper(G) -> machine-precision O(3)
     invariance AND smooth analytical virial stress dE_screen / d(strain).
  4. Closed-form differentiable site potential Phi_I (0e) and screened electric field
     E_I (1o) for feedback into each FlowRefiner SCF ODE velocity evaluation.
  5. Exact step-0 zero initialization (q_I = 0, p_I = 0 -> E_screen = 0) for seamless
     warm-start from pretrained PxD-Bridge / EqV3 checkpoints.
"""

from __future__ import annotations

from itertools import product
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

# Physical conversion: e^2 / (4 * pi * eps_0) = 14.39964547842567 eV * A,
# so 4 * pi * (e^2 / (4 * pi * eps_0)) = 4 * pi * 14.39964547842567 eV * A.
# With learned dimensionless charge/dipole scales initialized near 0, we keep standard
# atomic-like eV*A units scaled by COULOMB_EV_A = 14.39964547842567.
COULOMB_EV_A = 14.39964547842567


class ScreenedHartreeLayer(nn.Module):
    """Differentiable reciprocal-space Yukawa / Thomas-Fermi screened multipole solver."""

    def __init__(
        self,
        scalar_dim: int = 64,
        vector_channels: int = 20,
        g_cutoff: float = 4.5,
        smearing: float = 0.35,
        init_k_tf: float = 1.25,
    ):
        super().__init__()
        self.scalar_dim = scalar_dim
        self.vector_channels = vector_channels
        self.g_cutoff = float(g_cutoff)
        self.g_taper = 0.75 * float(g_cutoff)
        self.smearing = float(smearing)
        self.init_k_tf = float(init_k_tf)

        # Monopole charge readout from 64x0e (zero-initialized -> exact step-0 identity)
        self.q_proj = nn.Linear(scalar_dim, 1, bias=False)
        nn.init.zeros_(self.q_proj.weight)

        # Atomic dipole readout from 20x1o (channel-only linear preserving O(3) equivariance)
        self.p_proj = nn.Linear(vector_channels, 1, bias=False)
        nn.init.zeros_(self.p_proj.weight)

        # Cell-averaged metallic Thomas-Fermi screening wavevector k_TF (in A^-1)
        # k_TF^2 = 4 * pi * e^2 * N(E_F) physically couples Fermi-level DOS to screening.
        self.ktf_mlp = nn.Sequential(
            nn.Linear(scalar_dim, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.ktf_mlp[-1].weight)
        inv_sp = math.log(math.expm1(self.init_k_tf))
        nn.init.constant_(self.ktf_mlp[-1].bias, inv_sp)

        # Precompute cell-independent piecewise Gauss-Legendre radial quadrature on
        # [0, g_taper] (48 pts) and [g_taper, g_cutoff] (32 pts) for the continuous
        # isolated single-source Yukawa-Gaussian self-energy integrals C_q(k_TF), C_p(k_TF).
        # Using non-persistent buffers preserves exact state_dict compatibility with v0.1.0.
        gl_g, gl_w_base = self._build_isolated_self_quadrature()
        self.register_buffer("gl_g", gl_g, persistent=False)
        self.register_buffer("gl_w_base", gl_w_base, persistent=False)

    def _build_isolated_self_quadrature(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.g_cutoff <= 0.0:
            z = torch.zeros(1, dtype=torch.float64)
            return z, z
        segments: list[tuple[float, float, int]] = []
        if self.g_taper > 0.0:
            segments.append((0.0, self.g_taper, 48))
        if self.g_cutoff > self.g_taper:
            segments.append((self.g_taper, self.g_cutoff, 32))
        g_list, w_list = [], []
        for a, b, n_pts in segments:
            xi, wi = np.polynomial.legendre.leggauss(n_pts)
            mid = 0.5 * (a + b)
            half = 0.5 * (b - a)
            gi = mid + half * xi
            wi_scaled = half * wi
            t = np.clip((gi - self.g_taper) / max(self.g_cutoff - self.g_taper, 1e-6), 0.0, 1.0)
            w_taper = 0.5 * (1.0 + np.cos(math.pi * t))
            env = np.exp(-(self.smearing**2) * (gi**2)) * w_taper
            g_list.append(gi)
            w_list.append(wi_scaled * env)
        return (
            torch.tensor(np.concatenate(g_list), dtype=torch.float64),
            torch.tensor(np.concatenate(w_list), dtype=torch.float64),
        )

    def isolated_self_coefficients(
        self, k_tf: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cell-independent isolated single-source self-energy coefficients (C_q, C_p).

        Computes the continuous 3D Fourier self-interaction integrals:
            C_q(k_TF) = int_{|G| < G_c} d^3G / (2*pi)^3 * v_tilde(G; k_TF)
            C_p(k_TF) = (1/3) * int_{|G| < G_c} d^3G / (2*pi)^3 * G^2 * v_tilde(G; k_TF)
        so E_self_iso = 0.5 * C_q * sum_I q_I^2 + 0.5 * C_p * sum_I ||p_I||^2 scales
        strictly extensively across arbitrary supercell replications.
        """
        if self.g_cutoff <= 0.0:
            z = k_tf * 0.0
            return z, z
        g_q = self.gl_g.to(device=k_tf.device, dtype=k_tf.dtype)
        w_q = self.gl_w_base.to(device=k_tf.device, dtype=k_tf.dtype)
        g2_q = g_q.square()
        denom = g2_q + k_tf.square()
        c_q = (2.0 * COULOMB_EV_A / math.pi) * (w_q * g2_q / denom).sum()
        c_p = (2.0 * COULOMB_EV_A / (3.0 * math.pi)) * (w_q * g2_q.square() / denom).sum()
        return c_q, c_p

    def readout_multipoles(
        self, h: torch.Tensor, s_std: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract neutral monopoles q_I (N,), Cartesian dipoles p_I (N, 3), and k_TF.

        Parameters
        ----------
        h : (N, 842) latent state in PxD-Bridge IRREPS (20x1o at slice 128:188 in cyclic y,z,x)
        s_std : (N, 64) standardized 0e scalar features
        """
        n_atoms = h.shape[0]
        q_raw = self.q_proj(s_std).squeeze(-1)  # (N,)
        q = q_raw - q_raw.mean()  # strict unit-cell charge neutrality: sum(q) == 0

        # Slice 20x1o (after 64x0e + 64x0o = 128..188), shape (N, 20, 3) in cyclic (y, z, x)
        vec_1o = h[:, 128:188].reshape(n_atoms, self.vector_channels, 3)
        p_cyc = self.p_proj(vec_1o.transpose(1, 2)).squeeze(-1)  # (N, 3) cyclic (y, z, x)
        p_cart = p_cyc[:, [2, 0, 1]]  # (N, 3) Cartesian (x, y, z)

        s_mean = s_std.mean(dim=0, keepdim=True)
        k_tf = F.softplus(self.ktf_mlp(s_mean)).squeeze() + 1e-3  # strictly positive A^-1
        return q, p_cart, k_tf

    def _reciprocal_vectors(self, cell_def: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build differentiable G-vectors (G_count, 3), smooth weights w(G), and volume Omega."""
        omega = torch.abs(torch.linalg.det(cell_def))
        recip_lat = 2.0 * math.pi * torch.linalg.inv(cell_def).transpose(0, 1)  # rows b_1, b_2, b_3

        # Determine integer search box safely beyond g_cutoff using detached metric
        with torch.no_grad():
            inv_recip = torch.linalg.inv(recip_lat.detach())
            # Max integer index needed along each reciprocal basis vector: ||m_k|| <= g_cutoff * ||a_k|| / (2*pi)
            a_norms = cell_def.detach().norm(dim=1)
            extents = (
                torch.ceil(self.g_cutoff * a_norms / (2.0 * math.pi))
                .to(torch.int64)
                .cpu()
                .tolist()
            )
            extents = [max(1, min(int(n) + 1, 64)) for n in extents]
            _ = inv_recip  # unused guard

        m_list = [
            m
            for m in product(*(range(-n, n + 1) for n in extents))
            if not (m[0] == 0 and m[1] == 0 and m[2] == 0)
        ]
        m_tensor = torch.tensor(m_list, dtype=cell_def.dtype, device=cell_def.device)  # (M, 3)
        g_all = m_tensor @ recip_lat  # (M, 3) differentiable w.r.t. cell_def!
        g_norm_all = g_all.norm(dim=-1)

        # Prefilter strictly outside g_cutoff (where smooth taper and its derivative are 0)
        mask = g_norm_all < self.g_cutoff
        g_vecs = g_all[mask]
        g_norm = g_norm_all[mask]

        # C^1 raised-cosine window on [g_taper, g_cutoff]
        t = ((g_norm - self.g_taper) / max(self.g_cutoff - self.g_taper, 1e-6)).clamp(
            0.0, 1.0
        )
        w_taper = 0.5 * (1.0 + torch.cos(math.pi * t))
        return g_vecs, g_norm, w_taper, omega

    def solve_electrostatics(
        self,
        q: torch.Tensor,
        p_cart: torch.Tensor,
        k_tf: torch.Tensor,
        pos_def: torch.Tensor,
        cell_def: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute screened energy E_screen, site potential Phi_I (0e), and field E_I (1o)."""
        g_vecs, g_norm, w_taper, omega = self._reciprocal_vectors(cell_def)
        if g_vecs.shape[0] == 0:
            zero_e = (q.sum() + p_cart.sum() + k_tf) * 0.0
            return dict(
                energy=zero_e,
                phi=torch.zeros_like(q),
                field_cart=torch.zeros_like(p_cart),
                field_cyclic=torch.zeros_like(p_cart),
                k_tf=k_tf,
            )

        g2 = g_norm.square()
        prefac = (4.0 * math.pi * COULOMB_EV_A) / omega
        kernel = (
            prefac
            * torch.exp(-(self.smearing**2) * g2)
            / (g2 + k_tf.square())
            * w_taper
        )  # (G,)

        # Phase theta_{g, I} = G_g . R_I and dipole projection gamma_{g, I} = G_g . p_I
        theta = g_vecs @ pos_def.transpose(0, 1)  # (G, N)
        gamma = g_vecs @ p_cart.transpose(0, 1)  # (G, N)
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)

        # S(G) = sum_I (q_I - i * gamma_{g,I}) * (cos(theta) - i * sin(theta))
        re_s = (q[None, :] * cos_t - gamma * sin_t).sum(dim=1)  # (G,)
        im_s = (-q[None, :] * sin_t - gamma * cos_t).sum(dim=1)  # (G,)

        s_sq = re_s.square() + im_s.square()  # (G,)
        e_recip_nz = 0.5 * (kernel * s_sq).sum()

        # Finite Yukawa G=0 background term (identically 0 when sum_I q_I == 0, and
        # preserves exact supercell extensivity even for synthetic non-neutral inputs).
        q_tot = q.sum()
        k0 = prefac / k_tf.square()
        e_g0 = 0.5 * k0 * q_tot.square()

        # Subtract cell-independent continuous isolated single-source self-energy
        c_q, c_p = self.isolated_self_coefficients(k_tf)
        e_self_iso = 0.5 * c_q * q.square().sum() + 0.5 * c_p * p_cart.square().sum()
        e_screen = e_recip_nz + e_g0 - e_self_iso

        # Exact closed-form derivatives: Phi_I = dE_screen / dq_I, E_I = -dE_screen / dp_I
        phi = (
            kernel[:, None] * (re_s[:, None] * cos_t - im_s[:, None] * sin_t)
        ).sum(dim=0) + k0 * q_tot - c_q * q  # (N,)

        coeff_e = kernel[:, None] * (
            re_s[:, None] * sin_t + im_s[:, None] * cos_t
        )  # (G, N)
        field_cart = coeff_e.transpose(0, 1) @ g_vecs + c_p * p_cart  # (N, 3) Cartesian
        field_cyclic = field_cart[:, [1, 2, 0]]  # (N, 3) cyclic (y, z, x) for 20x1o

        return dict(
            energy=e_screen,
            phi=phi,
            field_cart=field_cart,
            field_cyclic=field_cyclic,
            k_tf=k_tf,
        )

    def forward(
        self,
        h: torch.Tensor,
        s_std: torch.Tensor,
        pos_def: torch.Tensor,
        cell_def: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        q, p_cart, k_tf = self.readout_multipoles(h, s_std)
        out = self.solve_electrostatics(q, p_cart, k_tf, pos_def, cell_def)
        out["charges"] = q
        out["dipoles_cart"] = p_cart
        return out
