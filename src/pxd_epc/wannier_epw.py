"""O(3)-Equivariant Wannier Hamiltonian Head & Pure-GPU `PxD-EPW` Tc / Conductivity Engine.

Extends closed-loop `PxD-EPC` into a full machine-learning `EPW` framework:
  1. `EquivariantWannierHead`: Predicts real-space atom-projected Wannier Hamiltonians
     `H(R_cell)` in Wannier90's exact Lowdin spherical-harmonic gauge (`num_iter = 0`),
     with strict O(3) rotation + spatial inversion equivariance and exact Hermiticity
     `H(+R_cell) == H(-R_cell)^T`.
  2. Differentiable Bloch Fourier solver `bloch_bands_and_velocities`: Enables hybrid
     supervision combining sparse `wannier90_hr.dat` gauge-anchoring with dense `EIGENVAL`
     band-spectrum backpropagation (`torch.linalg.eigh`), and analytical group velocities
     `v_{nk} = (1/hbar) <u_{nk} | dH(k)/dk_cart | u_{nk}>`.
  3. `compute_epw_tc_and_conductivity`: Pure-GPU calculation of phonon frequencies
     `omega_{q,nu}` (from `PxD-EPC` forces), Wannier electron-phonon matrix elements
     `g_{mn,nu}(k, q)` (from `dH/du`), Eliashberg `alpha^2 F(omega)`, strong-coupling
     Allen-Dynes `T_c`, and temperature-dependent EPC electrical conductivity `sigma(T)`
     (S/m) / resistivity `rho(T)` (uOhm*cm) via Boltzmann SERTA & Allen-Ziman theory.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math
from pathlib import Path
from typing import Any

from ase import Atoms
from ase.data import atomic_numbers, atomic_masses, chemical_symbols
import numpy as np
import torch
from torch import nn

if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([slice])

from e3nn import o3

from .flow_epc import GROUPS

# Physical constants (CODATA 2018)
KB_EV_PER_K = 8.617333262145e-5          # eV / K
HBAR_EV_S = 6.582119569e-16              # eV * s
E_CHARGE_C = 1.602176634e-19             # C
AMU_TO_EV_S2_A2 = 1.036426965e-28         # 1 amu in eV * s^2 / A^2 (conv_hw_ev = HBAR_EV_S / sqrt(AMU_TO_EV_S2_A2) = 0.064654147 eV)
# Check: M [amu] * AMU_TO_EV_S2_A2 = M [eV * s^2 / A^2].
# Multiply by omega [rad/s] = (hw_eV / HBAR_EV_S):
# hbar^2 / (2 * M * hw) [A^2]:
# (HBAR_EV_S)^2 / (2 * M_amu * 1.036426965e-4 * hw_eV) = 2.0900856e-3 / (M_amu * hw_eV) [A^2]!
ZERO_POINT_PREFAC_A2_EV_AMU = 2.0900856e-3  # hbar^2 / (2 * amu) in eV * A^2

# Map (L, parity) -> index inside PxD-EPC 842-d GROUPS
GROUP_BY_LP: dict[tuple[int, int], int] = {
    (ell, p): idx
    for idx, (_, ell, p, _) in enumerate(GROUPS)
    if not (ell == 0 and p == -1)
}


def _w90_real_harmonics_cartesian(cart_unit: torch.Tensor, ell: int) -> torch.Tensor:
    """Evaluate Wannier90 Table 3.1 Cartesian real spherical harmonics (component-normalized).

    Ordering in Wannier90:
      ell = 0 (s) : [1]
      ell = 1 (p) : [pz, px, py]
      ell = 2 (d) : [dz2, dxz, dyz, dx2-y2, dxy]
      ell = 3 (f) : [fz3, fxz2, fyz2, fz(x2-y2), fxyz, fx(x2-3y2), fy(3x2-y2)]
    """
    x, y, z = cart_unit[:, 0], cart_unit[:, 1], cart_unit[:, 2]
    if ell == 0:
        return torch.ones((cart_unit.shape[0], 1), dtype=cart_unit.dtype, device=cart_unit.device)
    if ell == 1:
        s3 = math.sqrt(3.0)
        return torch.stack([s3 * z, s3 * x, s3 * y], dim=-1)
    if ell == 2:
        s5_2 = 0.5 * math.sqrt(5.0)
        s15 = math.sqrt(15.0)
        s15_2 = 0.5 * math.sqrt(15.0)
        return torch.stack(
            [
                s5_2 * (2.0 * z * z - x * x - y * y),
                s15 * x * z,
                s15 * y * z,
                s15_2 * (x * x - y * y),
                s15 * x * y,
            ],
            dim=-1,
        )
    if ell == 3:
        c1 = 0.5 * math.sqrt(7.0)
        c2 = math.sqrt(21.0 / 8.0)
        c4 = 0.5 * math.sqrt(105.0)
        c5 = math.sqrt(105.0)
        c6 = math.sqrt(35.0 / 8.0)
        x2, y2, z2 = x * x, y * y, z * z
        return torch.stack(
            [
                c1 * z * (2.0 * z2 - 3.0 * x2 - 3.0 * y2),
                c2 * x * (4.0 * z2 - x2 - y2),
                c2 * y * (4.0 * z2 - x2 - y2),
                c4 * z * (x2 - y2),
                c5 * x * y * z,
                c6 * x * (x2 - 3.0 * y2),
                c6 * y * (3.0 * x2 - y2),
            ],
            dim=-1,
        )
    raise ValueError(f"Unsupported Wannier shell ell={ell} (expected 0, 1, 2, or 3)")


def compute_e3nn_to_w90_orthogonal_matrices(max_ell: int = 3) -> dict[int, torch.Tensor]:
    """Compute exact orthogonal matrices T_ell mapping e3nn cyclic-(y,z,x) irreps -> Wannier90 basis."""
    idx = torch.arange(128, dtype=torch.float64)
    phi = math.pi * (3.0 - math.sqrt(5.0)) * idx
    z = 1.0 - 2.0 * (idx + 0.5) / 128.0
    r_xy = torch.sqrt((1.0 - z * z).clamp(min=0.0))
    cart = torch.stack([r_xy * torch.cos(phi), r_xy * torch.sin(phi), z], dim=-1)
    cyc = cart[:, [1, 2, 0]]

    mats: dict[int, torch.Tensor] = {}
    for ell in range(max_ell + 1):
        y_e3nn = o3.spherical_harmonics(
            ell, cyc, normalize=True, normalization="component"
        )  # (P, 2l+1)
        y_w90 = _w90_real_harmonics_cartesian(cart, ell)  # (P, 2l+1)
        # Solve y_e3nn @ M = y_w90  =>  y_w90 = y_e3nn @ T^T  =>  T = M^T
        sol = torch.linalg.lstsq(y_e3nn, y_w90).solution
        t_mat = sol.transpose(0, 1).contiguous()
        ident_err = float((t_mat @ t_mat.transpose(0, 1) - torch.eye(2 * ell + 1, dtype=torch.float64)).abs().max())
        assert ident_err < 1e-12, f"Non-orthogonal W90 basis map for ell={ell}: err={ident_err}"
        mats[ell] = t_mat
    return mats


@dataclass
class AtomShellSlice:
    atom_idx: int
    z_num: int
    ell: int
    orb_start: int
    orb_end: int


class WannierBasisSpec:
    """Defines per-element spherical-harmonic shells matching `wannier90.win` projections."""

    def __init__(self, shells_by_symbol: dict[str, tuple[int, ...]]):
        self.shells_by_symbol = {str(k): tuple(int(l) for l in v) for k, v in shells_by_symbol.items()}
        self.shells_by_z = {
            atomic_numbers[sym]: shells for sym, shells in self.shells_by_symbol.items()
        }

    def to_dict(self) -> dict[str, list[int]]:
        return {k: list(v) for k, v in self.shells_by_symbol.items()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "WannierBasisSpec":
        return cls({k: tuple(v) for k, v in d.items()})

    def layout_for_z(self, z: torch.Tensor | np.ndarray) -> tuple[list[AtomShellSlice], int]:
        z_list = [int(x) for x in (z.detach().cpu().tolist() if isinstance(z, torch.Tensor) else z)]
        # Note: Wannier90 groups projections in the order of lines in `begin projections`.
        # When species in POSCAR are contiguous and `projections` lists species in POSCAR order,
        # iterating atoms in POSCAR order matches Wannier90 1-to-1!
        slices: list[AtomShellSlice] = []
        offset = 0
        for a_idx, z_val in enumerate(z_list):
            if z_val not in self.shells_by_z:
                raise KeyError(
                    f"Element Z={z_val} ({chemical_symbols[z_val]}) missing from WannierBasisSpec {self.shells_by_symbol}"
                )
            for ell in self.shells_by_z[z_val]:
                dim = 2 * ell + 1
                slices.append(AtomShellSlice(a_idx, z_val, ell, offset, offset + dim))
                offset += dim
        return slices, offset


def enumerate_lattice_r_vectors(
    cell: np.ndarray | torch.Tensor, cutoff: float = 5.8
) -> tuple[np.ndarray, np.ndarray]:
    """Enumerate symmetric integer lattice shifts R in Z^3 (including -R for every +R) within cutoff."""
    c_np = cell.detach().cpu().numpy() if isinstance(cell, torch.Tensor) else np.asarray(cell, dtype=np.float64)
    inv_c = np.linalg.inv(c_np)
    # Include extra +1 shell margin so off-center atom pairs within `cutoff` across cells are covered
    ext = np.ceil((float(cutoff) + float(np.linalg.norm(c_np, axis=1).max())) * np.linalg.norm(inv_c, axis=0)).astype(int)
    ext = np.clip(ext, 1, 6)
    r_list = [
        (ix, iy, iz)
        for ix in range(-ext[0], ext[0] + 1)
        for iy in range(-ext[1], ext[1] + 1)
        for iz in range(-ext[2], ext[2] + 1)
    ]
    r_arr = np.array(r_list, dtype=np.int64)
    deg = np.ones(len(r_arr), dtype=np.float64)
    return r_arr, deg


def read_wannier90_hr(hr_path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse `wannier90_hr.dat` -> (r_vectors (Nr, 3) int64, deg (Nr,) float64, h_r (Nr, Nw, Nw) float64)."""
    lines = Path(hr_path).read_text(encoding="ascii").splitlines()
    num_wann = int(lines[1].strip())
    nrpts = int(lines[2].strip())
    deg: list[int] = []
    idx = 3
    while len(deg) < nrpts:
        deg.extend(int(x) for x in lines[idx].split())
        idx += 1
    deg_arr = np.asarray(deg, dtype=np.float64)
    raw = np.loadtxt(lines[idx:], dtype=np.float64)
    n2 = num_wann * num_wann
    if raw.shape[0] != nrpts * n2:
        raise ValueError(f"Corrupt HR row count {raw.shape[0]} vs {nrpts}*{n2} in {hr_path}")

    r_vecs = raw[0::n2, 0:3].astype(np.int64)
    h_r = np.zeros((nrpts, num_wann, num_wann), dtype=np.float64)
    for r_i in range(nrpts):
        blk = raw[r_i * n2 : (r_i + 1) * n2]
        m_idx = blk[:, 3].astype(np.int64) - 1
        n_idx = blk[:, 4].astype(np.int64) - 1
        h_r[r_i, m_idx, n_idx] = blk[:, 5]
    return r_vecs, deg_arr, h_r


def write_wannier90_hr(
    hr_path: str | Path,
    r_vectors: np.ndarray,
    deg: np.ndarray,
    h_r: np.ndarray,
    comment: str = "PxD-EPW predicted O(3)-equivariant Wannier Hamiltonian",
):
    """Export real-space Hamiltonian (Nr, Nw, Nw) to standard Wannier90 `wannier90_hr.dat` format."""
    p = Path(hr_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    nrpts, nw, _ = h_r.shape
    with p.open("w", encoding="ascii", newline="\n") as f:
        f.write(f" {comment}\n")
        f.write(f"{nw:12d}\n")
        f.write(f"{nrpts:12d}\n")
        deg_ints = [int(round(x)) for x in deg]
        for start in range(0, nrpts, 15):
            f.write("".join(f"{d:5d}" for d in deg_ints[start : start + 15]) + "\n")
        for r_i in range(nrpts):
            rx, ry, rz = int(r_vectors[r_i, 0]), int(r_vectors[r_i, 1]), int(r_vectors[r_i, 2])
            for n_col in range(nw):
                for m_row in range(nw):
                    val = float(np.real(h_r[r_i, m_row, n_col]))
                    im = float(np.imag(h_r[r_i, m_row, n_col])) if np.iscomplexobj(h_r) else 0.0
                    f.write(
                        f"{rx:5d}{ry:5d}{rz:5d}{m_row + 1:5d}{n_col + 1:5d}"
                        f"{val:16.8f}{im:16.8f}\n"
                    )


def canonicalize_vasp_hr_to_poscar(
    atoms: Atoms,
    basis_spec: WannierBasisSpec,
    r_vectors: np.ndarray,
    deg: np.ndarray,
    h_r: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unwrap VASP `mlwf.F` `[-0.5, 0.5)` trial-center folding back to continuous POSCAR positions.

    VASP 6.x wraps each atom's fractional coordinate `s_i` into `s_vasp in [-0.5, 0.5)` (`s_vasp = s_i - L_i`,
    `L_i in Z^3`) when building `wannier90.amn` projections. When an atom near `s = 0.5` rattles across the
    half-cell boundary (`0.499 -> 0.501`), `L_i` jumps by `1`, shifting `H_{mn}(R)` by `L_i - L_j`.
    Mapping `H_canon(R + L_i - L_j)[m, n] = H_vasp(R)[m, n] / deg(R)` restores continuous POSCAR atom centers
    while preserving every Bloch eigenvalue `varepsilon_{nk}` identically (`U(k) H(k) U(k)^dagger`).
    """
    s_frac = atoms.get_scaled_positions(wrap=False)
    s_mod1 = np.mod(s_frac, 1.0)
    s_vasp = np.where(s_mod1 >= 0.5 - 1e-9, s_mod1 - 1.0, s_mod1)
    l_atom = np.rint(s_frac - s_vasp).astype(np.int64)  # (N_atoms, 3)

    layout, nw = basis_spec.layout_for_z(atoms.numbers)
    atom_of_orb = np.zeros(nw, dtype=np.int64)
    for sl in layout:
        atom_of_orb[sl.orb_start : sl.orb_end] = sl.atom_idx
    l_orb = l_atom[atom_of_orb]  # (Nw, 3)

    r_in = np.asarray(r_vectors, dtype=np.int64)
    max_shift = int(np.max(np.abs(l_orb[:, None, :] - l_orb[None, :, :]))) if nw > 0 else 0
    ext = np.max(np.abs(r_in), axis=0) + max(max_shift, 1)
    r_ext = np.array(
        [
            (ix, iy, iz)
            for ix in range(-int(ext[0]), int(ext[0]) + 1)
            for iy in range(-int(ext[1]), int(ext[1]) + 1)
            for iz in range(-int(ext[2]), int(ext[2]) + 1)
        ],
        dtype=np.int64,
    )
    strides = np.array(
        [(2 * ext[1] + 1) * (2 * ext[2] + 1), (2 * ext[2] + 1), 1], dtype=np.int64
    )
    offset = ext.astype(np.int64)

    hr_weighted = np.asarray(h_r, dtype=np.float64) / np.asarray(deg, dtype=np.float64)[:, None, None]
    hr_canon = np.zeros((len(r_ext), nw, nw), dtype=np.float64)

    # Vectorized shift per (m, n) orbital pair across all Nr input vectors
    dl = l_orb[:, None, :] - l_orb[None, :, :]  # (Nw, Nw, 3)
    shifted_r = r_in[:, None, None, :] + dl[None, :, :, :]  # (Nr, Nw, Nw, 3)
    r_idx_out = ((shifted_r + offset[None, None, None, :]) * strides[None, None, None, :]).sum(axis=-1)
    m_grid, n_grid = np.meshgrid(np.arange(nw), np.arange(nw), indexing="ij")
    np.add.at(
        hr_canon,
        (r_idx_out.ravel(), np.broadcast_to(m_grid, r_idx_out.shape).ravel(), np.broadcast_to(n_grid, r_idx_out.shape).ravel()),
        hr_weighted.ravel(),
    )
    deg_canon = np.ones(len(r_ext), dtype=np.float64)
    return r_ext, deg_canon, hr_canon


class EquivariantWannierHead(nn.Module):
    """Strictly O(3)-equivariant real-space Wannier Hamiltonian head on top of PxD-EPC `h_1`."""

    def __init__(
        self,
        basis_spec: WannierBasisSpec,
        tb_cutoff: float = 5.8,
        n_rbf: int = 12,
        edge_hidden: int = 96,
    ):
        super().__init__()
        self.basis_spec = basis_spec
        self.tb_cutoff = float(tb_cutoff)
        self.n_rbf = n_rbf
        self.max_ell = max(
            (ell for shells in basis_spec.shells_by_symbol.values() for ell in shells),
            default=2,
        )
        if self.max_ell > 3:
            raise ValueError(f"Unsupported max_ell={self.max_ell} > 3")

        self.register_buffer(
            "rbf_centers",
            torch.linspace(0.75, self.tb_cutoff, n_rbf, dtype=torch.float64),
        )
        rbf_width = (self.tb_cutoff - 0.75) / max(n_rbf - 1, 1)
        self.rbf_gamma = 1.0 / (rbf_width * rbf_width)
        t_mats = compute_e3nn_to_w90_orthogonal_matrices(max_ell=self.max_ell)
        for ell, t_mat in t_mats.items():
            self.register_buffer(f"t_w90_{ell}", t_mat.to(torch.float64))

        # Precompute Wigner-3j CG coupling tensors sqrt(2L+1) * (l1 l2 L; m1 m2 M) for l1, l2 in 0..max_ell
        self.cg_channels: list[tuple[int, int, int, int]] = []  # (l1, l2, L, parity)
        for l1 in range(self.max_ell + 1):
            for l2 in range(self.max_ell + 1):
                req_p = (-1) ** (l1 + l2)
                for cap_l in range(abs(l1 - l2), l1 + l2 + 1):
                    w3j = o3.wigner_3j(l1, l2, cap_l, dtype=torch.float64) * math.sqrt(2 * cap_l + 1)
                    self.register_buffer(f"w3j_{l1}_{l2}_{cap_l}", w3j)
                    self.cg_channels.append((l1, l2, cap_l, req_p))

        # Species & shell embeddings
        self.z_embed = nn.Embedding(100, 16)
        self.onsite_level = nn.Embedding(100, self.max_ell + 1)  # baseline atomic level for s, p, d[, f]
        nn.init.zeros_(self.onsite_level.weight)

        # Species-aware local coordination encoder (distinguishes H in H3S vs CaH6 vs LaH10!)
        self.coord_env_mlp = nn.Sequential(
            nn.Linear(n_rbf + 16, 32),
            nn.SiLU(),
            nn.Linear(32, 32),
        )
        # On-site node readout with species-aware coordination, intensive composition mean_z, & volume
        onsite_in_dim = 64 + 16 + 16 + 32 + 2
        self.onsite_scalar_mlp = nn.Sequential(
            nn.Linear(onsite_in_dim, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
        )
        self.onsite_diag_mlp = nn.Sequential(
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, self.max_ell + 1),
        )
        nn.init.zeros_(self.onsite_diag_mlp[-1].weight)
        nn.init.zeros_(self.onsite_diag_mlp[-1].bias)

        # Normalized O(3)-equivariant species-aware geometric crystal-field multipoles (scaled by 0.05!)
        # Used for on-site crystal-field splittings (e.g. cubic L=4 eg-t2g) and L=2 bond-axis anisotropy
        self.n_geom_ch = 8
        self.max_cap_l = max(2 * self.max_ell, 4)
        self.geom_cf_rad = nn.Linear(n_rbf + 16, self.n_geom_ch, bias=False)

        def _onsite_ch(cap_l: int, req_p: int) -> int:
            base_c = GROUPS[GROUP_BY_LP[(cap_l, req_p)]][0]
            if 1 <= cap_l <= self.max_cap_l and req_p == ((-1) ** cap_l):
                return base_c + self.n_geom_ch
            return base_c

        self.onsite_proj = nn.ModuleDict()
        for l1, l2, cap_l, req_p in self.cg_channels:
            if (cap_l, req_p) not in GROUP_BY_LP:
                continue
            key = f"{l1}_{l2}_{cap_l}"
            self.onsite_proj[key] = nn.Linear(_onsite_ch(cap_l, req_p), 1, bias=False)

        # Off-site hopping network: uses clean PxD-EPC h_1 irreps (smooth dH/du deformation potentials!)
        self.nat_hop_keys: list[tuple[int, int, int]] = []
        self.env_hop_proj = nn.ModuleDict()
        for l1, l2, cap_l, req_p in self.cg_channels:
            if ((-1) ** cap_l) == req_p:
                self.nat_hop_keys.append((l1, l2, cap_l))
            if (cap_l, req_p) in GROUP_BY_LP:
                base_c = GROUPS[GROUP_BY_LP[(cap_l, req_p)]][0]
                self.env_hop_proj[f"{l1}_{l2}_{cap_l}"] = nn.Linear(2 * base_c, 1, bias=False)

        # Directional O(3)-invariant scalar contractions <h_I,L, Y_L(r_IJ)> and <h_I,L, h_J,L> (L=1..4)
        # Includes normalized geometric L=2,4 crystal-field axes so colinear bridges (e.g. H-S-H) separate cleanly!
        self.dir_inv_ells = [ell for ell in (1, 2, 3, 4) if (ell, (-1) ** ell) in GROUP_BY_LP]
        self.dir_proj = nn.ModuleDict()
        for ell in self.dir_inv_ells:
            ch_e = _onsite_ch(ell, (-1) ** ell)
            self.dir_proj[str(ell)] = nn.Linear(3 * ch_e, 12, bias=False)
        dir_feat_dim = 12 * len(self.dir_inv_ells)

        # Pair context MLP -> Slater-Koster radial amplitudes + environment gates
        edge_in_dim = (n_rbf + 2) + dir_feat_dim + 64 + 64 + 16 + 16
        n_sk = len(self.nat_hop_keys)
        n_env = len(self.env_hop_proj)
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_in_dim, edge_hidden),
            nn.SiLU(),
            nn.Linear(edge_hidden, edge_hidden),
            nn.SiLU(),
            nn.Linear(edge_hidden, edge_hidden),
            nn.SiLU(),
            nn.Linear(edge_hidden, n_sk + n_env),
        )

    def _transform_to_w90(
        self, block_e3nn: torch.Tensor, l1: int, l2: int
    ) -> torch.Tensor:
        """Rotate (..., 2*l1+1, 2*l2+1) block from e3nn cyclic basis to Wannier90 Cartesian basis."""
        t1 = getattr(self, f"t_w90_{l1}").to(dtype=block_e3nn.dtype)
        t2 = getattr(self, f"t_w90_{l2}").to(dtype=block_e3nn.dtype)
        return torch.einsum("ab,...bc,dc->...ad", t1, block_e3nn, t2)

    def forward(
        self,
        h_1: torch.Tensor,
        s_1: torch.Tensor,
        z: torch.Tensor,
        pos_def: torch.Tensor,
        cell_def: torch.Tensor,
        r_vectors: np.ndarray | torch.Tensor,
    ) -> torch.Tensor:
        """Predict Hermitian real-space Wannier Hamiltonian H(R_cell) of shape (N_R, N_wann, N_wann)."""
        dtype = h_1.dtype
        device = h_1.device
        n_atoms = len(z)

        layout, n_wann = self.basis_spec.layout_for_z(z)
        r_int = (
            r_vectors.detach().cpu().numpy().astype(np.int64)
            if isinstance(r_vectors, torch.Tensor)
            else np.asarray(r_vectors, dtype=np.int64)
        )
        r_tensor = torch.as_tensor(r_int, dtype=dtype, device=device)  # (Nr, 3)
        n_r = r_tensor.shape[0]

        # Map each R_cell tuple -> index and conjugate (-R_cell) index for exact Hermiticity
        r_map = {(int(r[0]), int(r[1]), int(r[2])): idx for idx, r in enumerate(r_int)}
        neg_indices = []
        has_all_neg = True
        for r in r_int:
            key_neg = (-int(r[0]), -int(r[1]), -int(r[2]))
            if key_neg in r_map:
                neg_indices.append(r_map[key_neg])
            else:
                has_all_neg = False
                neg_indices.append(-1)

        # Build (N_atoms, max_ell + 1) orbital start lookup table (-1 if shell absent)
        orb_table_cpu = np.full((n_atoms, self.max_ell + 1), -1, dtype=np.int64)
        for sl in layout:
            orb_table_cpu[sl.atom_idx, sl.ell] = sl.orb_start
        orb_table = torch.as_tensor(orb_table_cpu, dtype=torch.long, device=device)

        h_flat = h_1.new_zeros((n_r * n_wann * n_wann,))
        z_emb = self.z_embed(z).to(dtype)

        # Evaluate all inter-atomic / periodic displacements within tb_cutoff first
        # so local coordination RBF density feeds into O(3)-invariant on-site level shift!
        shift_cart = r_tensor @ cell_def  # (Nr, 3)
        disp_all = (
            pos_def[None, None, :, :]
            + shift_cart[:, None, None, :]
            - pos_def[None, :, None, :]
        )  # (Nr, N, N, 3)
        dist_all = (disp_all.square().sum(dim=-1) + 1e-24).sqrt()  # (Nr, N, N)

        with torch.no_grad():
            valid_mask = (dist_all.detach() > 1e-8) & (dist_all.detach() < self.tb_cutoff)
            r_ids, i_ids, j_ids = torch.where(valid_mask)

        coord_env = h_1.new_zeros((n_atoms, 32))
        geom_cf: dict[int, torch.Tensor] = {
            cap_l: h_1.new_zeros((n_atoms, self.n_geom_ch, 2 * cap_l + 1))
            for cap_l in range(1, self.max_cap_l + 1)
        }
        sh = None
        if r_ids.numel() > 0:
            cart_vec = disp_all[r_ids, i_ids, j_ids]  # (P, 3) live autograd wrt pos_def & cell_def!
            cyc_vec = cart_vec[:, [1, 2, 0]]
            dist = (cyc_vec.square().sum(dim=-1) + 1e-24).sqrt()

            env = 0.5 * (1.0 + torch.cos(math.pi * (dist / self.tb_cutoff).clamp(max=1.0)))
            env = env * (dist < self.tb_cutoff).to(dtype)
            centers = self.rbf_centers.to(dtype)
            rbf = torch.exp(-self.rbf_gamma * (dist[:, None] - centers[None, :]) ** 2) * env[:, None]

            rz_pair = torch.cat([rbf, z_emb[j_ids] * env[:, None]], dim=-1)
            coord_env.index_add_(0, i_ids, self.coord_env_mlp(rz_pair) * (0.1 * env[:, None]))

            sh = o3.spherical_harmonics(
                list(range(self.max_cap_l + 1)), cyc_vec, normalize=True, normalization="component"
            )  # (P, (max_cap_l + 1)^2)
            # Normalized by 0.05 so summed multipoles stay O(0.5) and preserve smooth dH/du slopes!
            cf_w = 0.05 * self.geom_cf_rad(rz_pair) * env[:, None]  # (P, n_geom_ch)
            for cap_l in range(1, self.max_cap_l + 1):
                sh_l = sh[:, cap_l * cap_l : (cap_l + 1) ** 2]  # (P, 2L+1)
                geom_cf[cap_l].index_add_(0, i_ids, cf_w[:, :, None] * sh_l[:, None, :])

        # O(3)- and supercell-invariant intensive composition & atomic volume features
        vol_atom = (torch.abs(torch.linalg.det(cell_def)) / float(n_atoms)).clamp(min=0.5)
        inv_vol = 4.0 / vol_atom
        vol_feat = torch.stack([0.2 * vol_atom, inv_vol]).unsqueeze(0).expand(n_atoms, 2)
        mean_z_emb = z_emb.mean(dim=0, keepdim=True).expand(n_atoms, -1)

        onsite_s = self.onsite_scalar_mlp(
            torch.cat([s_1, z_emb, mean_z_emb, coord_env, vol_feat], dim=-1)
        )
        delta_lvls = self.onsite_diag_mlp(onsite_s)  # (N, max_ell + 1)

        node_irreps_hop: dict[tuple[int, int], torch.Tensor] = {}
        node_irreps_on: dict[tuple[int, int], torch.Tensor] = {}
        for (cap_l, p), g_idx in GROUP_BY_LP.items():
            n_ch, _, _, sl = GROUPS[g_idx]
            if cap_l == 0 and p == 1:
                node_irreps_hop[(0, 1)] = onsite_s.unsqueeze(-1)
                node_irreps_on[(0, 1)] = onsite_s.unsqueeze(-1)
            else:
                base_ir = h_1[:, sl].reshape(n_atoms, n_ch, 2 * cap_l + 1)
                node_irreps_hop[(cap_l, p)] = base_ir
                if 1 <= cap_l <= self.max_cap_l and p == ((-1) ** cap_l):
                    node_irreps_on[(cap_l, p)] = torch.cat([base_ir, geom_cf[cap_l]], dim=1)
                else:
                    node_irreps_on[(cap_l, p)] = base_ir

        # 1. Fully vectorized On-site blocks at R = (0, 0, 0) grouped by (l1, l2)
        if (0, 0, 0) in r_map:
            r0_offset = r_map[(0, 0, 0)] * (n_wann * n_wann)
            base_lvls = self.onsite_level(z).to(dtype) + delta_lvls  # (N, max_ell + 1)
            for l1 in range(self.max_ell + 1):
                d1 = 2 * l1 + 1
                ar1 = torch.arange(d1, dtype=torch.long, device=device)
                for l2 in range(self.max_ell + 1):
                    d2 = 2 * l2 + 1
                    ar2 = torch.arange(d2, dtype=torch.long, device=device)
                    valid_a = (orb_table_cpu[:, l1] >= 0) & (orb_table_cpu[:, l2] >= 0)
                    if not np.any(valid_a):
                        continue
                    a_ids = torch.as_tensor(np.nonzero(valid_a)[0], dtype=torch.long, device=device)
                    req_p = (-1) ** (l1 + l2)
                    blk_e3 = h_1.new_zeros((len(a_ids), d1, d2))
                    for cap_l in range(abs(l1 - l2), l1 + l2 + 1):
                        if (cap_l, req_p) not in node_irreps_on:
                            continue
                        key = f"{l1}_{l2}_{cap_l}"
                        feat_l = node_irreps_on[(cap_l, req_p)][a_ids]
                        coeff_m = self.onsite_proj[key](feat_l.transpose(1, 2)).squeeze(-1)
                        w3j = getattr(self, f"w3j_{l1}_{l2}_{cap_l}").to(dtype)
                        blk_e3 = blk_e3 + torch.einsum("ijk,ak->aij", w3j, coeff_m)
                    blk_w90 = self._transform_to_w90(blk_e3, l1, l2)
                    if l1 == l2:
                        eye = torch.eye(d1, dtype=dtype, device=device)
                        blk_w90 = blk_w90 + base_lvls[a_ids, l1][:, None, None] * eye[None, :, :]
                    o1 = orb_table[a_ids, l1][:, None, None] + ar1[None, :, None]
                    o2 = orb_table[a_ids, l2][:, None, None] + ar2[None, None, :]
                    flat_on = (r0_offset + o1 * n_wann + o2).reshape(-1)
                    h_flat.index_add_(0, flat_on, blk_w90.reshape(-1))

        # 2. Fully vectorized Off-site hopping blocks grouped by (l1, l2) via single index_add_
        if r_ids.numel() > 0 and sh is not None:

            dir_scalars = []
            for ell in self.dir_inv_ells:
                ni_l = node_irreps_on[(ell, (-1) ** ell)]  # (N, ch_e, 2*ell+1)
                sh_l = sh[:, ell * ell : (ell + 1) ** 2]  # (P, 2*ell+1)
                fi = ni_l[i_ids]
                fj = ni_l[j_ids]
                proj_i = torch.einsum("pcm,pm->pc", fi, sh_l)
                proj_j = torch.einsum("pcm,pm->pc", fj, sh_l)
                dot_ij = (fi * fj).sum(dim=-1) / math.sqrt(2 * ell + 1)
                dir_scalars.append(
                    self.dir_proj[str(ell)](torch.cat([proj_i, proj_j, dot_ij], dim=-1))
                )

            inv_r = (1.5 / dist.clamp(min=0.4)) * env
            rad_feat = torch.cat([rbf, env[:, None], inv_r[:, None], *dir_scalars], dim=-1)
            pair_in = torch.cat([rad_feat, s_1[i_ids], s_1[j_ids], z_emb[i_ids], z_emb[j_ids]], dim=-1)
            amps = self.edge_mlp(pair_in) * env[:, None]  # (P, n_sk + n_env)
            n_sk = len(self.nat_hop_keys)
            sk_amps = amps[:, :n_sk]
            env_amps = amps[:, n_sk:]

            sk_idx_map = {k: idx for idx, k in enumerate(self.nat_hop_keys)}
            env_idx_map = {k: idx for idx, k in enumerate(self.env_hop_proj.keys())}

            n2 = n_wann * n_wann
            for l1 in range(self.max_ell + 1):
                d1 = 2 * l1 + 1
                o1_all = orb_table[i_ids, l1]
                ar1 = torch.arange(d1, dtype=torch.long, device=device)
                for l2 in range(self.max_ell + 1):
                    d2 = 2 * l2 + 1
                    o2_all = orb_table[j_ids, l2]
                    p_sub = torch.where((o1_all >= 0) & (o2_all >= 0))[0]
                    if p_sub.numel() == 0:
                        continue
                    ar2 = torch.arange(d2, dtype=torch.long, device=device)
                    req_p = (-1) ** (l1 + l2)
                    blk_p = h_1.new_zeros((p_sub.numel(), d1, d2))
                    i_sub = i_ids[p_sub]
                    j_sub = j_ids[p_sub]
                    for cap_l in range(abs(l1 - l2), l1 + l2 + 1):
                        w3j = getattr(self, f"w3j_{l1}_{l2}_{cap_l}").to(dtype)
                        f_lm = h_1.new_zeros((p_sub.numel(), 2 * cap_l + 1))

                        if (l1, l2, cap_l) in sk_idx_map:
                            a_col = sk_amps[p_sub, sk_idx_map[(l1, l2, cap_l)], None]
                            sh_sl = sh[p_sub, cap_l * cap_l : (cap_l + 1) ** 2]
                            f_lm = f_lm + a_col * sh_sl

                        ekey = f"{l1}_{l2}_{cap_l}"
                        if ekey in env_idx_map:
                            ni = node_irreps_hop[(cap_l, req_p)]
                            cat_ij = torch.cat([ni[i_sub], ni[j_sub]], dim=1)
                            proj_ij = self.env_hop_proj[ekey](cat_ij.transpose(1, 2)).squeeze(-1)
                            g_col = env_amps[p_sub, env_idx_map[ekey], None]
                            f_lm = f_lm + g_col * proj_ij

                        blk_p = blk_p + torch.einsum("ijk,pk->pij", w3j, f_lm)
                    blk_w90 = self._transform_to_w90(blk_p, l1, l2)  # (Pv, d1, d2)

                    rows = o1_all[p_sub][:, None, None] + ar1[None, :, None]
                    cols = o2_all[p_sub][:, None, None] + ar2[None, None, :]
                    r_sub = r_ids[p_sub][:, None, None]
                    flat_off = (r_sub * n2 + rows * n_wann + cols).reshape(-1)
                    h_flat.index_add_(0, flat_off, blk_w90.reshape(-1))

        h_raw = h_flat.view(n_r, n_wann, n_wann)

        # 3. Exact Conjugate-R Hermitian symmetrization: H(+R) = 0.5 * (H_raw(+R) + H_raw(-R)^T)
        if has_all_neg:
            neg_t = torch.tensor(neg_indices, dtype=torch.long, device=device)
            h_sym = 0.5 * (h_raw + h_raw[neg_t].transpose(1, 2))
            return h_sym
        return h_raw


def bloch_eigvalsh_fast(
    h_r: torch.Tensor,
    r_vectors: torch.Tensor | np.ndarray,
    deg: torch.Tensor | np.ndarray,
    k_frac: torch.Tensor | np.ndarray,
) -> torch.Tensor:
    """Fast differentiable Bloch eigenvalues (uses CPU LAPACK for small matrices to avoid cuSOLVER sync)."""
    device = h_r.device
    real_dtype = torch.float64 if h_r.dtype == torch.float64 else torch.float32
    cdtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64

    r_t = torch.as_tensor(r_vectors, dtype=real_dtype, device=device)
    deg_t = torch.as_tensor(deg, dtype=real_dtype, device=device)
    k_t = torch.as_tensor(k_frac, dtype=real_dtype, device=device)

    angles = (2.0 * math.pi) * (k_t @ r_t.transpose(0, 1))
    phases = torch.complex(torch.cos(angles), torch.sin(angles)) / deg_t[None, :]
    h_k = torch.einsum("kr,rmn->kmn", phases, h_r.to(cdtype))
    h_k = 0.5 * (h_k + h_k.conj().transpose(1, 2))
    if h_k.is_cuda and h_k.shape[-1] <= 64:
        return torch.linalg.eigvalsh(h_k.to("cpu")).to(device)
    return torch.linalg.eigvalsh(h_k)


def bloch_bands_and_velocities(
    h_r: torch.Tensor,
    r_vectors: torch.Tensor | np.ndarray,
    deg: torch.Tensor | np.ndarray,
    k_frac: torch.Tensor | np.ndarray,
    cell: torch.Tensor | np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Diagonalize H(k) = sum_R exp(+2*pi*i * k.R) H(R)/deg(R) and compute group velocities.

    Returns
    -------
    eigs : (Nk, Nw) band energies in eV
    vecs : (Nk, Nw, Nw) complex unitary eigenvectors |u_{nk}> (columns: vecs[ik, :, n])
    vels_m_s : (Nk, Nw, 3) Cartesian band velocities in m/s
    """
    device = h_r.device
    real_dtype = torch.float64 if h_r.dtype == torch.float64 else torch.float32
    cdtype = torch.complex128 if real_dtype == torch.float64 else torch.complex64

    r_t = torch.as_tensor(r_vectors, dtype=real_dtype, device=device)  # (Nr, 3)
    deg_t = torch.as_tensor(deg, dtype=real_dtype, device=device)      # (Nr,)
    k_t = torch.as_tensor(k_frac, dtype=real_dtype, device=device)     # (Nk, 3)
    cell_t = torch.as_tensor(cell, dtype=real_dtype, device=device)    # (3, 3)

    angles = (2.0 * math.pi) * (k_t @ r_t.transpose(0, 1))  # (Nk, Nr)
    phases = torch.complex(torch.cos(angles), torch.sin(angles)) / deg_t[None, :]  # (Nk, Nr)
    h_c = h_r.to(cdtype)

    h_k = torch.einsum("kr,rmn->kmn", phases, h_c)
    h_k = 0.5 * (h_k + h_k.conj().transpose(1, 2))
    if h_k.is_cuda and h_k.shape[-1] <= 64:
        e_cpu, v_cpu = torch.linalg.eigh(h_k.to("cpu"))
        eigs, vecs = e_cpu.to(device), v_cpu.to(device)
    else:
        eigs, vecs = torch.linalg.eigh(h_k)

    # Analytical Cartesian derivative dH/dk_{cart, a} = sum_R (i * R_{cart, a}) exp(2*pi*i k.R) H(R)/deg(R)
    r_cart = r_t @ cell_t  # (Nr, 3) in Angstrom
    i_rcart_phases = (1j * phases[:, :, None]) * r_cart[None, :, :].to(cdtype)  # (Nk, Nr, 3)
    dh_dk = torch.einsum("kra,rmn->kamn", i_rcart_phases, h_c)  # (Nk, 3, Nw, Nw) in eV * A

    # Diagonal expectation <u_{nk} | dH/dk_a | u_{nk}> in eV * A -> divide by hbar [eV*s] and 1e-10 [m/A] -> m/s
    ev_a_to_m_s = 1.0e-10 / HBAR_EV_S
    v_ev_a = torch.einsum("kmn,kamp,kpn->kna", vecs.conj(), dh_dk, vecs).real  # (Nk, Nw, 3)
    vels_m_s = v_ev_a * ev_a_to_m_s
    return eigs, vecs, vels_m_s


def allen_dynes_tc(
    omega_mev: np.ndarray,
    alpha2_f: np.ndarray,
    mu_star: float = 0.10,
) -> dict[str, float]:
    """Integrate Eliashberg alpha^2 F(omega) and evaluate strong-coupling Allen-Dynes T_c."""
    valid = omega_mev > 0.5
    w = omega_mev[valid]
    a2f = np.maximum(alpha2_f[valid], 0.0)
    if len(w) < 2 or float(np.trapezoid(a2f, w)) <= 1e-10:
        return dict(lambda_epc=0.0, omega_log_meV=0.0, omega_log_K=0.0, omega_2_meV=0.0, tc_mcmillan_K=0.0, tc_allen_dynes_K=0.0)

    lam = float(2.0 * np.trapezoid(a2f / w, w))
    if lam <= 1e-6:
        return dict(lambda_epc=0.0, omega_log_meV=0.0, omega_log_K=0.0, omega_2_meV=0.0, tc_mcmillan_K=0.0, tc_allen_dynes_K=0.0)

    w_log_mev = float(math.exp((2.0 / lam) * np.trapezoid((a2f / w) * np.log(w), w)))
    w_2_mev = float(math.sqrt((2.0 / lam) * np.trapezoid(a2f * w, w)))
    w_log_k = (w_log_mev * 1e-3) / KB_EV_PER_K

    denom = lam - mu_star * (1.0 + 0.62 * lam)
    if denom <= 1e-4:
        tc_mc = 0.0
        tc_ad = 0.0
    else:
        expo = math.exp(-1.04 * (1.0 + lam) / denom)
        tc_mc = (w_log_k / 1.20) * expo
        # Allen-Dynes strong-coupling & shape correction factors f_1, f_2 (Phys. Rev. B 12, 905 (1975))
        lam_1 = 2.46 * (1.0 + 3.8 * mu_star)
        lam_2 = 1.82 * (1.0 + 6.3 * mu_star) * (w_2_mev / max(w_log_mev, 1e-6))
        f1 = (1.0 + (lam / lam_1) ** 1.5) ** (1.0 / 3.0)
        f2 = 1.0 + ((w_2_mev / max(w_log_mev, 1e-6) - 1.0) * (lam**2)) / (lam**2 + lam_2**2)
        tc_ad = f1 * f2 * tc_mc

    return dict(
        lambda_epc=lam,
        omega_log_meV=w_log_mev,
        omega_log_K=w_log_k,
        omega_2_meV=w_2_mev,
        tc_mcmillan_K=float(tc_mc),
        tc_allen_dynes_K=float(tc_ad),
    )


@torch.no_grad()
def compute_epw_tc_and_conductivity(
    epc_model,
    wannier_head: EquivariantWannierHead,
    atoms: Atoms,
    fermi_eV: float,
    k_mesh: tuple[int, int, int] = (16, 16, 16),
    supercell: tuple[int, int, int] = (1, 1, 1),
    temperatures_K: tuple[float, ...] = (100.0, 200.0, 250.0, 300.0),
    fs_smearing_eV: float = 0.25,
    mesh_broadening_eV: float = 0.08,
    disp_step_A: float = 0.008,
    min_phonon_meV: float = 18.0,
    mu_star_values: tuple[float, ...] = (0.10, 0.13),
    precomputed_dynamical: tuple[np.ndarray, torch.Tensor, torch.Tensor] | None = None,
    return_dynamical_cache: bool = False,
) -> dict[str, Any]:
    """Pure-GPU PxD-EPW calculation of superconducting T_c and EPC electrical conductivity sigma(T).

    Uses finite-displacement responses of BOTH `epc_model` forces (dynamical matrix -> phonon modes)
    and `wannier_head` real-space Hamiltonian `dH(R_e)/du_{K,alpha}` (electron-phonon matrix elements),
    then integrates Eliashberg `alpha^2 F(omega)` and Ziman / Boltzmann SERTA `sigma_{ij}(T)`.
    When `supercell != (1, 1, 1)`, unfolds finite-q phonon modes across the supercell Brillouin zone.
    """
    from .graph import build_crystal_graph

    if tuple(int(x) for x in supercell) != (1, 1, 1):
        atoms = atoms.repeat(tuple(int(x) for x in supercell))

    epc_model.eval()
    wannier_head.eval()
    dev = epc_model.dev

    n_atoms = len(atoms)
    masses_amu = np.array([atomic_masses[int(z)] for z in atoms.numbers], dtype=np.float64)
    vol_a3 = abs(float(np.linalg.det(atoms.cell.array)))
    vol_m3 = vol_a3 * 1e-30

    r_vecs, deg = enumerate_lattice_r_vectors(atoms.cell.array, cutoff=wannier_head.tb_cutoff)

    def eval_f_and_hr(at_cur: Atoms):
        g = build_crystal_graph(at_cur, cutoff=epc_model.config.cutoff, device=dev)
        res = epc_model.forward_graph(g, compute_forces=True, compute_stress=False)
        hr = wannier_head(
            res["h_1"],
            res["flow_info"]["s_1"],
            g.z,
            g.pos,
            g.cell,
            r_vecs,
        )
        return res["forces"].detach().cpu().numpy(), hr.detach()

    if precomputed_dynamical is not None:
        phi_mat, dh_du, hr_0 = precomputed_dynamical
        n_r, n_wann, _ = hr_0.shape
    else:
        _, hr_0 = eval_f_and_hr(atoms)
        n_r, n_wann, _ = hr_0.shape

        # 1. Central finite-difference force-constant matrix Phi (3N, 3N) & Wannier dH/du (3N, Nr, Nw, Nw on CPU to save VRAM!)
        phi_mat = np.zeros((3 * n_atoms, 3 * n_atoms), dtype=np.float64)
        dh_du = torch.zeros((3 * n_atoms, n_r, n_wann, n_wann), dtype=torch.float32, device="cpu")

        for a_i in range(n_atoms):
            for cart_a in range(3):
                dof = 3 * a_i + cart_a
                ap = atoms.copy()
                am = atoms.copy()
                ap.positions[a_i, cart_a] += disp_step_A
                am.positions[a_i, cart_a] -= disp_step_A

                fp, hr_p = eval_f_and_hr(ap)
                fm, hr_m = eval_f_and_hr(am)

                # Phi_{I a, J b} = - dF_{J b} / du_{I a}
                phi_mat[dof, :] = -(fp - fm).reshape(-1) / (2.0 * disp_step_A)
                dh_du[dof] = ((hr_p - hr_m) / (2.0 * disp_step_A)).detach().cpu()
                del hr_p, hr_m
            if n_atoms >= 24 and torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Symmetrize & project out 3 acoustic translational zero modes (acoustic sum rule)
        phi_mat = 0.5 * (phi_mat + phi_mat.T)
        for a in range(3):
            for b in range(3):
                drift = phi_mat[a::3, b::3].sum(axis=1, keepdims=True) / n_atoms
                phi_mat[a::3, b::3] -= drift
        phi_mat = 0.5 * (phi_mat + phi_mat.T)

    inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses_amu), 3)
    dyn_gamma = phi_mat * np.outer(inv_sqrt_m, inv_sqrt_m)  # eV / (A^2 * amu)
    eigvals_dyn, eigvecs_dyn = np.linalg.eigh(dyn_gamma)

    # Convert dynamical matrix eigenvalues [eV / (A^2 * amu)] -> phonon energy hbar*omega [eV]
    # omega^2 [s^-2] = eigval / AMU_TO_EV_S2_A2  =>  hw [eV] = HBAR_EV_S * sqrt(eigval / AMU_TO_EV_S2_A2)
    conv_hw_ev = HBAR_EV_S / math.sqrt(AMU_TO_EV_S2_A2)  # = 0.064654147 eV
    hw_signed_mev = np.sign(eigvals_dyn) * np.sqrt(np.abs(eigvals_dyn)) * conv_hw_ev * 1000.0

    # Drop the 3 acoustic translational modes (indices 0, 1, 2 closest to 0) and inspect optical/zone-folded modes
    acoustic_order = np.argsort(np.abs(hw_signed_mev))
    optical_mask = np.ones(3 * n_atoms, dtype=bool)
    optical_mask[acoustic_order[:3]] = False
    n_imag_optical = int(np.sum(hw_signed_mev[optical_mask] < -1.0))
    n_soft_excluded = int(np.sum((hw_signed_mev[optical_mask] >= -1.0) & (hw_signed_mev[optical_mask] < min_phonon_meV)))

    # Active dynamic modes above min_phonon_meV (soft/imaginary harmonic modes reported explicitly!)
    active_modes = [nu for nu in range(3 * n_atoms) if optical_mask[nu] and hw_signed_mev[nu] >= min_phonon_meV]
    hw_active_mev = np.array([hw_signed_mev[nu] for nu in active_modes], dtype=np.float64)

    # 2. Dense uniform k-grid Bloch eigenstates, velocities, and Fermi-surface DOS N(E_F)
    nx, ny, nz = k_mesh
    k_grid = np.array(
        [(i / nx, j / ny, l / nz) for i in range(nx) for j in range(ny) for l in range(nz)],
        dtype=np.float64,
    )
    nk = len(k_grid)
    eigs, vecs, vels_m_s = bloch_bands_and_velocities(
        hr_0, r_vecs, deg, k_grid, atoms.cell.array
    )  # eigs: (Nk, Nw) eV; vels: (Nk, Nw, 3) m/s

    # Gaussian Fermi-surface delta(E_{nk} - E_F) (per spin!)
    de_ef = eigs - float(fermi_eV)
    inv_s = 1.0 / float(fs_smearing_eV)
    delta_fs = (inv_s / math.sqrt(2.0 * math.pi)) * torch.exp(-0.5 * (de_ef * inv_s) ** 2)  # (Nk, Nw) eV^-1
    n_ef_per_spin = float(delta_fs.sum().item() / nk)  # states / eV / spin / cell
    n_ef_total = 2.0 * n_ef_per_spin

    # Fermi-surface mean squared velocity <v_a v_b>_FS
    w_fs = delta_fs / delta_fs.sum().clamp(min=1e-12)
    v2_fs_tensor = torch.einsum("kn,kna,knb->ab", w_fs, vels_m_s, vels_m_s).cpu().numpy()

    # 3. Mode-resolved deformation potential dH_nu(k) and EPC matrix elements g_{mn,nu}(k, q=0 / zone-folded)
    # Displacement amplitude l_{nu, K a} = sqrt(hbar^2 / (2 * M_K * hw_nu)) * e_{nu, K a} [in Angstrom!]
    cdtype = vecs.dtype
    r_t = torch.as_tensor(r_vecs, dtype=eigs.dtype, device=dev)
    deg_t = torch.as_tensor(deg, dtype=eigs.dtype, device=dev)
    k_t = torch.as_tensor(k_grid, dtype=eigs.dtype, device=dev)
    angles = (2.0 * math.pi) * (k_t @ r_t.transpose(0, 1))
    phases = torch.complex(torch.cos(angles), torch.sin(angles)) / deg_t[None, :]  # (Nk, Nr)

    mode_lambdas = []
    mode_g2_mev2 = []
    mode_tr_weights = []

    # Transport velocity-difference normalization < (v_n - v_m)^2 >_FS / (2 <v^2>_FS)
    v_norm_sq = max(float(np.trace(v2_fs_tensor)) / 3.0, 1e8)

    for idx_m, nu in enumerate(active_modes):
        hw_ev = hw_active_mev[idx_m] * 1e-3
        pol = eigvecs_dyn[:, nu]  # (3N,) unit norm
        zpe_amp_a = np.sqrt(ZERO_POINT_PREFAC_A2_EV_AMU / ( np.repeat(masses_amu, 3) * hw_ev )) * pol  # (3N,) A
        zpe_t = torch.as_tensor(zpe_amp_a, dtype=dh_du.dtype, device=dh_du.device)

        # Real-space deformation Hamiltonian delta H_nu(R_e) [in eV]
        dh_nu_r = torch.einsum("d,drmn->rmn", zpe_t, dh_du).to(device=dev, dtype=cdtype)
        dh_nu_k = torch.einsum("kr,rmn->kmn", phases, dh_nu_r)  # (Nk, Nw, Nw)

        # g_{mn, nu}(k) = <u_{mk} | dh_nu_k | u_{nk}> [in eV]
        g_mat = torch.einsum("kpm,kpq,kqn->kmn", vecs.conj(), dh_nu_k, vecs)
        g2 = (g_mat.real.square() + g_mat.imag.square())  # (Nk, Nw, Nw) eV^2

        # Double-delta Fermi-surface average: gamma_nu / (pi * N_spin(E_F) * hw_nu^2) -> lambda_nu
        # sum_{k, m, n} |g_{mn,nu}|^2 delta(e_mk - EF) delta(e_nk - EF) / Nk = N_spin(EF) * <<|g|^2>>_FS * N_spin(EF)
        fs_pair = delta_fs[:, :, None] * delta_fs[:, None, :]  # (Nk, Nw, Nw)
        g2_fs_sum = float((g2 * fs_pair).sum().item() / nk)  # eV^2 * eV^-2 = dimensionless * N_spin(EF)
        lam_nu = (2.0 * g2_fs_sum) / max(n_ef_per_spin * hw_ev, 1e-9)
        mode_lambdas.append(lam_nu)
        mode_g2_mev2.append(1e6 * g2_fs_sum / max(n_ef_per_spin**2, 1e-9))

        # Transport efficiency weight |(v_{nk} - v_{mk})|^2 / (2 <v^2>_FS) for Allen-Ziman alpha_tr^2 F(omega)
        dv_sq = (vels_m_s[:, None, :, :] - vels_m_s[:, :, None, :]).square().sum(dim=-1) / 3.0  # (Nk, Nw, Nw)
        tr_fs_sum = float((g2 * fs_pair * (dv_sq / (2.0 * v_norm_sq))).sum().item() / nk)
        lam_tr_nu = (2.0 * tr_fs_sum) / max(n_ef_per_spin * hw_ev, 1e-9)
        mode_tr_weights.append(lam_tr_nu)

    # 4. Construct smooth spectral functions alpha^2 F(omega) and alpha_tr^2 F(omega) on [0, max_w + 30] meV
    w_max = max(float(hw_active_mev.max()) if len(hw_active_mev) else 100.0, 100.0) + 25.0
    w_grid = np.linspace(0.5, w_max, 500, dtype=np.float64)
    a2f_grid = np.zeros_like(w_grid)
    a2f_tr_grid = np.zeros_like(w_grid)
    ph_smear = 3.0  # 3 meV Gaussian phonon broadening

    for hw_m, lam_m, lam_tr_m in zip(hw_active_mev, mode_lambdas, mode_tr_weights):
        kern = (1.0 / (math.sqrt(2.0 * math.pi) * ph_smear)) * np.exp(
            -0.5 * ((w_grid - hw_m) / ph_smear) ** 2
        )
        # Ensure 2 * int (a2F / w) dw == lam_m => weight = 0.5 * lam_m * hw_m
        a2f_grid += (0.5 * lam_m * hw_m) * kern
        a2f_tr_grid += (0.5 * lam_tr_m * hw_m) * kern

    tc_by_mustar = {
        f"mu_star_{ms:.2f}": allen_dynes_tc(w_grid, a2f_grid, mu_star=ms)
        for ms in mu_star_values
    }

    # 5. Temperature-dependent EPC Electrical Conductivity Tensor sigma_{ij}(T) [S/m] & Resistivity [uOhm*cm]
    # Allen-Ziman / Boltzmann EPC scattering rate:
    #   hbar / tau_tr(T) = 2 * pi * k_B * T * int_0^inf (2 * alpha_tr^2 F(w) / w) * [ (x/2) / sinh(x/2) ]^2 dw,  x = hw / (k_B T)
    # Unbinned Boltzmann Fermi-surface plasma tensor:
    #   (sigma / tau)_{ij}(T) = (2 * e^2 / (Omega_m3 * Nk)) * sum_{n,k} v_{nk,i} v_{nk,j} (-df_0/dE)
    transport_by_T = []
    w_ev = w_grid * 1e-3
    de_np = de_ef.detach().cpu().numpy()
    vels_np = vels_m_s.detach().cpu().numpy()

    for temp_k in temperatures_K:
        kbt_ev = KB_EV_PER_K * float(temp_k)
        x = np.clip(w_ev / kbt_ev, 1e-4, 200.0)
        thermal_factor = ((0.5 * x) / np.sinh(0.5 * x)) ** 2
        # Scattering rate 1 / tau_tr(T) in s^-1
        hbar_inv_tau_ev = (
            2.0 * math.pi * kbt_ev * float(np.trapezoid((2.0 * a2f_tr_grid / w_grid) * thermal_factor, w_grid))
        )
        inv_tau_s = max(hbar_inv_tau_ev / HBAR_EV_S, 1e9)  # guard T->0 divergence
        tau_fs = 1e15 / inv_tau_s  # femtoseconds

        # Adaptive thermal + finite-mesh Fermi-Dirac derivative width kbt_eff = sqrt((k_B T)^2 + sigma_mesh^2)
        # Prevents low-T delta-function sparsity spikes while preserving exact 1/tau(T) temperature scaling!
        kbt_eff_ev = math.hypot(kbt_ev, float(mesh_broadening_eV))
        u = np.clip(de_np / (2.0 * kbt_eff_ev), -40.0, 40.0)
        minus_df_de_ev = 1.0 / (4.0 * kbt_eff_ev * (np.cosh(u) ** 2))
        minus_df_de_joule = minus_df_de_ev / E_CHARGE_C  # 1 / J

        prefac = (2.0 * (E_CHARGE_C**2)) / (vol_m3 * nk)
        sigma_over_tau = prefac * np.einsum("kn,kni,knj->ij", minus_df_de_joule, vels_np, vels_np)
        sigma_tensor_s_m = sigma_over_tau / inv_tau_s
        sigma_iso_s_m = float(np.trace(sigma_tensor_s_m) / 3.0)
        # 1 S/m = 1 / (1 Ohm * m); 1 Ohm * m = 1e8 uOhm * cm  =>  rho [uOhm * cm] = 1e8 / sigma [S/m]
        rho_uohm_cm = 1.0e8 / max(sigma_iso_s_m, 1e-12)

        transport_by_T.append(
            dict(
                temperature_K=float(temp_k),
                tau_epc_fs=float(tau_fs),
                hbar_inv_tau_meV=float(1000.0 * hbar_inv_tau_ev),
                sigma_isotropic_S_m=sigma_iso_s_m,
                resistivity_uOhm_cm=float(rho_uohm_cm),
                sigma_tensor_S_m=sigma_tensor_s_m.tolist(),
            )
        )

    out_dict: dict[str, Any] = dict(
        fermi_eV=float(fermi_eV),
        supercell=[int(x) for x in supercell],
        k_mesh=list(k_mesh),
        min_phonon_cutoff_meV=float(min_phonon_meV),
        N_EF_total_states_eV_cell=n_ef_total,
        N_EF_per_atom_states_eV=n_ef_total / n_atoms,
        phonon_frequencies_meV=hw_signed_mev.tolist(),
        n_imaginary_optical_modes=n_imag_optical,
        n_soft_optical_modes_below_cutoff=n_soft_excluded,
        superconductivity=tc_by_mustar,
        epc_conductivity_vs_T=transport_by_T,
        spectral_grid_meV=w_grid.tolist(),
        alpha2_F=a2f_grid.tolist(),
        alpha2_F_transport=a2f_tr_grid.tolist(),
    )
    if return_dynamical_cache:
        out_dict["_dynamical_cache"] = (phi_mat, dh_du, hr_0)
    return out_dict
