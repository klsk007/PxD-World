"""Unified Closed-Loop PxD-EPC Model & ASE Calculator.

Implements bidirectional electron-phonon coupling:
    R -> (X+, X-) -> ScreenedFlowBridge (SCF + Thomas-Fermi Screening) -> c_rho(R)
      -> E_tot(R) = E_base(R) + Delta E_epc(R, c_rho(R)) + E_screen(R, q(R), p(R))
      -> F_I = -dE_tot / dR_I,   stress = (1 / Omega) * dE_tot / d(strain)

Includes diagnostic Hellmann-Feynman / EPC force decomposition (`decompose_forces=True`)
that isolates the explicit density-redistribution force `-sum_J (dE/dc_J) * (dc_J/dR_I)`
from the frozen-density geometric restoring force `-dE/dR|_{c_rho fixed}`!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
import numpy as np
import torch
from torch import nn

from .backbone import EqV3DifferentiableBackbone, StandaloneDualParityBackbone
from .epc_functional import EPCFunctionalHead, FermiDOSHead
from .flow_epc import (
    EdenMultipoleDecoderWrapper,
    NativeMultipoleDecoder,
    ScreenedFlowBridge,
)
from .graph import DifferentiableCrystalGraph, ProbeMesh, build_crystal_graph

# 1 eV / A^3 = 160.21766208 GPa
EV_A3_TO_GPA = 160.21766208


@dataclass
class PxDEPCConfig:
    width: int = 64
    use_odd: bool = True
    cutoff: float = 4.0
    flow_steps: int = 2
    flow_channels: int = 24
    flow_solver: str = "heun"
    g_cutoff: float = 4.5
    smearing: float = 0.35
    init_k_tf: float = 1.25
    epc_hidden_dim: int = 96
    enable_dos_head: bool = True
    backbone_type: str = "standalone"  # "eqv3" or "standalone"
    eqv3_train_mode: str = "frozen"  # "frozen", "top_blocks", or "full"
    eqv3_unfreeze_top_k: int = 2
    decoder_type: str = "native"  # "native" or "edengnn"


def sym_tensor_to_voigt(stress_3x3: torch.Tensor) -> torch.Tensor:
    """Convert 3x3 symmetric stress tensor to ASE Voigt 6-vector (xx, yy, zz, yz, xz, xy)."""
    s = 0.5 * (stress_3x3 + stress_3x3.transpose(0, 1))
    return torch.stack([s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])


class PxDEPCModel(nn.Module):
    """Closed-loop O(3)-equivariant electron-phonon coupled potential & density model."""

    def __init__(
        self,
        config: PxDEPCConfig | None = None,
        eqv3_checkpoint: str | Path | None = None,
        eden_yaml_path: str | Path | None = None,
        strict_eqv3_sha256: bool = False,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        self.config = config or PxDEPCConfig()
        self.dev = torch.device(device)

        if self.config.backbone_type == "eqv3":
            if eqv3_checkpoint is None:
                raise ValueError("backbone_type='eqv3' requires `eqv3_checkpoint`")
            self.backbone = EqV3DifferentiableBackbone(
                checkpoint_path=eqv3_checkpoint,
                device=self.dev,
                strict_sha256=strict_eqv3_sha256,
                train_mode=self.config.eqv3_train_mode,
                unfreeze_top_k=self.config.eqv3_unfreeze_top_k,
            )
        else:
            self.backbone = StandaloneDualParityBackbone(
                channels=128, cutoff=self.config.cutoff
            )

        self.bridge = ScreenedFlowBridge(
            width=self.config.width,
            use_odd=self.config.use_odd,
            cutoff=self.config.cutoff,
            flow_steps=self.config.flow_steps,
            flow_channels=self.config.flow_channels,
            flow_solver=self.config.flow_solver,
            g_cutoff=self.config.g_cutoff,
            smearing=self.config.smearing,
            init_k_tf=self.config.init_k_tf,
        )

        if self.config.decoder_type == "edengnn":
            if eden_yaml_path is None:
                raise ValueError("decoder_type='edengnn' requires `eden_yaml_path`")
            self.decoder = EdenMultipoleDecoderWrapper(Path(eden_yaml_path))
        else:
            self.decoder = NativeMultipoleDecoder(
                n_shells=3, cutoff=self.config.cutoff, n_rbf=8
            )

        self.epc_head = EPCFunctionalHead(
            n_shells=3,
            l_max=6,
            cutoff=self.config.cutoff,
            n_rbf=8,
            hidden_dim=self.config.epc_hidden_dim,
        )
        self.dos_head = (
            FermiDOSHead(n_shells=3, l_max=6) if self.config.enable_dos_head else None
        )
        self.wannier_head: Any = None
        self.to(self.dev)

    def attach_wannier_head(
        self,
        basis_spec,
        tb_cutoff: float = 5.8,
        n_rbf: int = 12,
        edge_hidden: int = 96,
    ):
        """Attach an O(3)-equivariant Wannier Hamiltonian head to this `PxDEPCModel`."""
        from .wannier_epw import EquivariantWannierHead

        self.wannier_head = EquivariantWannierHead(
            basis_spec=basis_spec,
            tb_cutoff=tb_cutoff,
            n_rbf=n_rbf,
            edge_hidden=edge_hidden,
        ).to(self.dev)
        return self.wannier_head

    def load_pxd_bridge_checkpoint(self, ckpt_path: str | Path) -> dict[str, Any]:
        """Warm-start Bridge (and EdenGNN decoder if active) from a PxD-Bridge / Flow checkpoint.

        Because ScreenedHartreeLayer and EPCFunctionalHead output projections are initialized
        to zero, step-0 density predictions match PxD-Bridge identically AND step-0 forces
        match the pretrained EqV3 backbone identically!
        """
        state = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
        bridge_sd = state.get("bridge", state)
        missing_b, unexpected_b = self.bridge.load_state_dict(bridge_sd, strict=False)
        self.bridge.sync_flow_buffers()

        loaded_decoder = False
        if "student" in state and isinstance(self.decoder, EdenMultipoleDecoderWrapper):
            self.decoder.load_state_dict(state["student"], strict=True)
            loaded_decoder = True

        return dict(
            missing_bridge_keys=missing_b,
            unexpected_bridge_keys=unexpected_b,
            loaded_decoder=loaded_decoder,
        )

    def save_checkpoint(self, path: str | Path, extra: dict[str, Any] | None = None):
        payload: dict[str, Any] = dict(
            config=asdict(self.config),
            bridge=self.bridge.state_dict(),
            decoder=self.decoder.state_dict(),
            epc_head=self.epc_head.state_dict(),
        )
        if self.dos_head is not None:
            payload["dos_head"] = self.dos_head.state_dict()
        if self.wannier_head is not None:
            payload["wannier_head"] = self.wannier_head.state_dict()
            payload["wannier_meta"] = dict(
                basis_spec=self.wannier_head.basis_spec.to_dict(),
                tb_cutoff=self.wannier_head.tb_cutoff,
                n_rbf=self.wannier_head.n_rbf,
                edge_hidden=self.wannier_head.edge_mlp[0].out_features,
            )
        if isinstance(self.backbone, StandaloneDualParityBackbone):
            payload["standalone_backbone"] = self.backbone.state_dict()
        else:
            if hasattr(self.backbone, "potcar_ref"):
                payload["potcar_ref"] = self.backbone.potcar_ref.state_dict()
            if self.config.eqv3_train_mode != "frozen":
                trainable_names = {
                    name
                    for name, p in self.backbone.model.named_parameters()
                    if p.requires_grad
                }
                payload["eqv3_finetuned"] = {
                    k: v.detach().cpu()
                    for k, v in self.backbone.model.state_dict().items()
                    if k in trainable_names or self.config.eqv3_train_mode == "full"
                }
        if extra:
            payload.update(extra)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, Path(path))

    def load_epc_checkpoint(self, path: str | Path):
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
        self.bridge.load_state_dict(state["bridge"], strict=True)
        self.decoder.load_state_dict(state["decoder"], strict=True)
        self.epc_head.load_state_dict(state["epc_head"], strict=True)
        if self.dos_head is not None and "dos_head" in state:
            self.dos_head.load_state_dict(state["dos_head"], strict=True)
        if "wannier_head" in state and "wannier_meta" in state:
            from .wannier_epw import WannierBasisSpec

            wmeta = state["wannier_meta"]
            self.attach_wannier_head(
                basis_spec=WannierBasisSpec.from_dict(wmeta["basis_spec"]),
                tb_cutoff=float(wmeta.get("tb_cutoff", 5.8)),
                n_rbf=int(wmeta.get("n_rbf", 12)),
                edge_hidden=int(wmeta.get("edge_hidden", 96)),
            )
            self.wannier_head.load_state_dict(state["wannier_head"], strict=True)
        if (
            isinstance(self.backbone, StandaloneDualParityBackbone)
            and "standalone_backbone" in state
        ):
            self.backbone.load_state_dict(state["standalone_backbone"], strict=True)
        else:
            if "potcar_ref" in state and hasattr(self.backbone, "potcar_ref"):
                self.backbone.potcar_ref.load_state_dict(state["potcar_ref"], strict=True)
            if "eqv3_finetuned" in state and hasattr(self.backbone, "model"):
                self.backbone.model.load_state_dict(state["eqv3_finetuned"], strict=False)

    def forward_graph(
        self,
        graph: DifferentiableCrystalGraph,
        compute_forces: bool = True,
        compute_stress: bool = False,
        decompose_forces: bool = False,
        flow_steps: int | None = None,
        probe_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run closed-loop forward + conservative force/stress autograd on a crystal graph."""
        need_grad = compute_forces or compute_stress or decompose_forces
        pos = graph.pos
        cell = graph.cell
        if need_grad:
            pos = pos.clone().detach().requires_grad_(True)
        strain_raw = (
            torch.zeros((3, 3), dtype=pos.dtype, device=pos.device, requires_grad=True)
            if compute_stress
            else None
        )

        with torch.enable_grad() if need_grad else torch.no_grad():
            pos_def, cell_def, _, cyclic_vec = graph.deformed_geometry(
                pos=pos, cell=cell, strain_raw=strain_raw
            )
            e_base, (x2, x4, x7), (x2_odd, x4_odd, x7_odd) = self.backbone(
                graph.z, pos_def, cell_def, graph.edge_index, cyclic_vec
            )

            h_1, flow_info = self.bridge(
                x2,
                x4,
                x7,
                x2_odd,
                x4_odd,
                x7_odd,
                graph.z,
                pos_def,
                cell_def,
                graph.edge_index,
                cyclic_vec,
                flow_steps=flow_steps,
            )
            coeff = self.decoder.coefficients(
                h_1, graph.z, pos_def, graph.edge_index, cyclic_vec
            )

            e_epc, e_epc_atoms = self.epc_head(
                coeff=coeff,
                h_1=h_1,
                h_0=flow_info["h_0"],
                s_1=flow_info["s_1"],
                scale=flow_info["scale"],
                z=graph.z,
                edge=graph.edge_index,
                vec_cyclic=cyclic_vec,
            )
            screen_info = flow_info["screening"]
            e_screen = screen_info["energy"]
            e_tot = e_base + e_epc + e_screen

            out: dict[str, torch.Tensor] = dict(
                energy=e_tot,
                energy_base=e_base,
                energy_epc=e_epc,
                energy_epc_atoms=e_epc_atoms,
                energy_screen=e_screen,
                coeff=coeff,
                h_1=h_1,
                flow_info=flow_info,
                charges=screen_info["charges"],
                dipoles_cart=screen_info["dipoles_cart"],
                phi=screen_info["phi"],
                field_cart=screen_info["field_cart"],
                k_tf=screen_info["k_tf"],
            )

            if self.dos_head is not None:
                out["dos_ef"] = self.dos_head(
                    flow_info["s_1"], coeff, screen_info["k_tf"], graph.z
                )

            if probe_tuple is not None:
                pts, sites, p_vecs, count = probe_tuple
                out["probe_density"] = self.decoder.field(
                    coeff, graph.z, pts, sites, p_vecs, count
                )

            if compute_forces or compute_stress:
                grad_targets = [pos]
                if compute_stress and strain_raw is not None:
                    grad_targets.append(strain_raw)

                retain = self.training or decompose_forces
                grads = torch.autograd.grad(
                    e_tot,
                    grad_targets,
                    create_graph=self.training,
                    retain_graph=retain,
                )
                if compute_forces:
                    out["forces"] = -grads[0]
                if compute_stress and strain_raw is not None:
                    omega = torch.abs(torch.linalg.det(cell_def))
                    stress_3x3 = grads[-1] / omega
                    out["stress_tensor"] = 0.5 * (
                        stress_3x3 + stress_3x3.transpose(0, 1)
                    )
                    out["stress"] = sym_tensor_to_voigt(out["stress_tensor"])

            if decompose_forces:
                # Diagnostic decomposition:
                # 1. F_base = -dE_base / dR
                # 2. F_epc_frozen_rho = -d(E_epc + E_screen)/dR holding (coeff, h_1, q, p) fixed
                # 3. F_density_feedback = F_tot - F_base - F_epc_frozen_rho
                #    == -sum_J (dE / dc_rho_J) * (dc_rho_J / dR_I) !
                f_base = -torch.autograd.grad(
                    e_base, pos, retain_graph=True, allow_unused=True
                )[0]
                e_epc_frozen, _ = self.epc_head(
                    coeff=coeff.detach(),
                    h_1=h_1.detach(),
                    h_0=flow_info["h_0"].detach(),
                    s_1=flow_info["s_1"].detach(),
                    scale=flow_info["scale"].detach(),
                    z=graph.z,
                    edge=graph.edge_index,
                    vec_cyclic=cyclic_vec,
                )
                e_scr_frozen = self.bridge.flow_refiner.hartree.solve_electrostatics(
                    q=screen_info["charges"].detach(),
                    p_cart=screen_info["dipoles_cart"].detach(),
                    k_tf=screen_info["k_tf"].detach(),
                    pos_def=pos_def,
                    cell_def=cell_def,
                )["energy"]
                g_frozen = torch.autograd.grad(
                    e_epc_frozen + e_scr_frozen,
                    pos,
                    retain_graph=self.training,
                    allow_unused=True,
                )[0]
                f_epc_direct = (
                    -g_frozen if g_frozen is not None else torch.zeros_like(pos)
                )
                f_tot = out["forces"]
                out["forces_base"] = f_base
                out["forces_epc_direct"] = f_epc_direct
                out["forces_density_feedback"] = f_tot - f_base - f_epc_direct

        return out

    @torch.no_grad()
    def predict_wannier_hr(
        self,
        atoms: Atoms,
        r_vectors: np.ndarray | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
        """Predict real-space O(3)-equivariant Wannier Hamiltonian (r_vecs, deg, h_r)."""
        if self.wannier_head is None:
            raise RuntimeError("Call `attach_wannier_head(...)` or load a Wannier checkpoint first.")
        from .wannier_epw import enumerate_lattice_r_vectors

        self.eval()
        self.wannier_head.eval()
        if r_vectors is None:
            r_vecs, deg = enumerate_lattice_r_vectors(
                atoms.cell.array, cutoff=self.wannier_head.tb_cutoff
            )
        else:
            r_vecs = np.asarray(r_vectors, dtype=np.int64)
            deg = np.ones(len(r_vecs), dtype=np.float64)
        graph = build_crystal_graph(
            atoms, cutoff=self.config.cutoff, device=self.dev, dtype=dtype
        )
        res = self.forward_graph(graph, compute_forces=False, compute_stress=False)
        h_r = self.wannier_head(
            res["h_1"],
            res["flow_info"]["s_1"],
            graph.z,
            graph.pos,
            graph.cell,
            r_vecs,
        )
        return r_vecs, deg, h_r

    @torch.no_grad()
    def predict_grid_density(
        self,
        atoms: Atoms,
        grid_shape: tuple[int, int, int],
        coeff: torch.Tensor | None = None,
        chunk_size: int = 32768,
        dtype: torch.dtype = torch.float32,
    ) -> np.ndarray:
        """Evaluate real-space valence deformation density delta_rho(r) on an (Nx, Ny, Nz) FFT grid."""
        self.eval()
        if coeff is None:
            graph = build_crystal_graph(
                atoms, cutoff=self.config.cutoff, device=self.dev, dtype=dtype
            )
            res = self.forward_graph(
                graph, compute_forces=False, compute_stress=False
            )
            coeff = res["coeff"]
            z = graph.z
        else:
            z = torch.as_tensor(atoms.numbers.copy(), dtype=torch.long, device=self.dev)

        shape = tuple(int(s) for s in grid_shape)
        mesh = ProbeMesh(atoms, shape=shape, cutoff=self.config.cutoff)
        out_grid = np.empty(shape, dtype=np.float32)
        total_voxels = out_grid.size

        for start in range(0, total_voxels, chunk_size):
            stop = min(start + chunk_size, total_voxels)
            flat_idx = np.arange(start, stop, dtype=np.int64)
            pts, sites, vec_cyc = mesh.query_flat_indices(flat_idx)
            vals = self.decoder.field(
                coeff,
                z,
                torch.as_tensor(pts, dtype=torch.long, device=self.dev),
                torch.as_tensor(sites, dtype=torch.long, device=self.dev),
                torch.as_tensor(vec_cyc, dtype=coeff.dtype, device=self.dev),
                stop - start,
            )
            out_grid.flat[start:stop] = vals.detach().cpu().to(torch.float32).numpy()

        return out_grid


class PxDEPCCalculator(Calculator):
    """ASE Calculator interface for PxD-EPC (compatible with Phonopy, SSCHA, and MD).

    simultaneously exposes `energy`, `forces`, `stress` AND electron-density / EPC properties:
      - `calc.results["charges"]`, `calc.results["dipoles"]`, `calc.results["k_tf"]`
      - `calc.results["dos_ef"]`, `calc.results["coeff"]`
      - `calc.get_deformation_density(grid_shape)`
    """

    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def __init__(
        self,
        model: PxDEPCModel,
        decompose_forces: bool = False,
        dtype: torch.dtype = torch.float32,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model = model
        self.decompose_forces = decompose_forces
        self.dtype = dtype

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ):
        if properties is None:
            properties = self.implemented_properties
        super().calculate(atoms, properties, system_changes)

        self.model.eval()
        graph = build_crystal_graph(
            self.atoms,
            cutoff=self.model.config.cutoff,
            device=self.model.dev,
            dtype=self.dtype,
        )
        want_forces = ("forces" in properties) or self.decompose_forces
        want_stress = "stress" in properties
        out = self.model.forward_graph(
            graph,
            compute_forces=want_forces,
            compute_stress=want_stress,
            decompose_forces=self.decompose_forces,
        )

        e_val = float(out["energy"].detach().cpu().item())
        self.results["energy"] = e_val
        self.results["free_energy"] = e_val
        if want_forces:
            self.results["forces"] = (
                out["forces"].detach().cpu().to(torch.float64).numpy()
            )
        if want_stress:
            self.results["stress"] = (
                out["stress"].detach().cpu().to(torch.float64).numpy()
            )

        # Store electronic & EPC observables for downstream inspection
        self.results["energy_base"] = float(out["energy_base"].detach().cpu().item())
        self.results["energy_epc"] = float(out["energy_epc"].detach().cpu().item())
        self.results["energy_screen"] = float(
            out["energy_screen"].detach().cpu().item()
        )
        self.results["k_tf"] = float(out["k_tf"].detach().cpu().item())
        self.results["charges"] = out["charges"].detach().cpu().numpy()
        self.results["dipoles"] = out["dipoles_cart"].detach().cpu().numpy()
        self.results["coeff"] = out["coeff"].detach()
        if "dos_ef" in out:
            self.results["dos_ef"] = float(out["dos_ef"].detach().cpu().item())
        if self.decompose_forces:
            self.results["forces_base"] = out["forces_base"].detach().cpu().numpy()
            self.results["forces_epc_direct"] = (
                out["forces_epc_direct"].detach().cpu().numpy()
            )
            self.results["forces_density_feedback"] = (
                out["forces_density_feedback"].detach().cpu().numpy()
            )

    def get_deformation_density(self, grid_shape: tuple[int, int, int]) -> np.ndarray:
        if self.atoms is None:
            raise RuntimeError("Attach atoms and run a calculation first")
        coeff = self.results.get("coeff")
        return self.model.predict_grid_density(
            self.atoms, grid_shape=grid_shape, coeff=coeff, dtype=self.dtype
        )
