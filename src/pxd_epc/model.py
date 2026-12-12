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
import hashlib
import os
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
    epc_use_latent: bool = True
    enable_dos_head: bool = True
    backbone_type: str = "standalone"  # "eqv3" or "standalone"
    eqv3_train_mode: str = "frozen"  # "frozen", "top_blocks", or "full"
    eqv3_unfreeze_top_k: int = 2
    decoder_type: str = "native"  # "native" or "edengnn"


FORWARD_CONFIG_KEYS = (
    "width",
    "use_odd",
    "cutoff",
    "flow_steps",
    "flow_channels",
    "flow_solver",
    "g_cutoff",
    "smearing",
    "init_k_tf",
    "epc_hidden_dim",
    "epc_use_latent",
    "enable_dos_head",
    "backbone_type",
    "decoder_type",
)


def _sha256_file(path: str | Path | None) -> str | None:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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
        self._init_provenance: dict[str, Any] = dict(
            eqv3_sha256=_sha256_file(eqv3_checkpoint),
            eden_yaml_sha256=_sha256_file(eden_yaml_path),
        )
        self._config_overrides: dict[str, tuple[Any, Any]] = {}
        self._loaded_eqv3_finetuned_keys: set[str] = set()
        self._base_eqv3_state: dict[str, torch.Tensor] = {}
        self._base_potcar_ref_state: dict[str, torch.Tensor] = {}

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
            if hasattr(self.backbone, "model"):
                self._base_eqv3_state = {
                    k: v.detach().cpu().clone()
                    for k, v in self.backbone.model.state_dict().items()
                }
            if hasattr(self.backbone, "potcar_ref"):
                self._base_potcar_ref_state = {
                    k: v.detach().cpu().clone()
                    for k, v in self.backbone.potcar_ref.state_dict().items()
                }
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
            use_latent=self.config.epc_use_latent,
        )
        self.dos_head = (
            FermiDOSHead(n_shells=3, l_max=6) if self.config.enable_dos_head else None
        )
        self.to(self.dev)

    def load_pxd_bridge_checkpoint(self, ckpt_path: str | Path) -> dict[str, Any]:
        """Warm-start Bridge (and EdenGNN decoder if active) from a PxD-Bridge / Flow checkpoint.

        Because ScreenedHartreeLayer and EPCFunctionalHead output projections are initialized
        to zero, step-0 density predictions match PxD-Bridge identically AND step-0 forces
        match the pretrained EqV3 backbone identically!
        """
        state = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
        if isinstance(state, dict) and (
            "epc_head" in state or ("decoder" in state and "config" in state)
        ):
            raise ValueError(
                f"Checkpoint {ckpt_path} is a full PxD-EPC checkpoint (contains 'epc_head'/'decoder'), "
                "not an upstream PxD-Bridge checkpoint. Passing a full PxD-EPC checkpoint to "
                "`load_pxd_bridge_checkpoint` would skip 'decoder'/'epc_head' and overwrite screening "
                "field-injection receivers. Use `PxDEPCModel.from_checkpoint(..., reinit_dead_screening=True)` "
                "or `model.load_epc_checkpoint(...)` instead."
            )
        bridge_sd = state.get("bridge", state) if isinstance(state, dict) else state
        if isinstance(bridge_sd, dict) and any(
            k.startswith("flow_refiner.hartree.") for k in bridge_sd
        ):
            raise ValueError(
                f"Checkpoint {ckpt_path} contains PxD-EPC ScreenedHartreeLayer weights rather than "
                "upstream PxD-Bridge weights; load it via `PxDEPCModel.from_checkpoint` or `load_epc_checkpoint`."
            )
        if not isinstance(bridge_sd, dict) or not bridge_sd:
            raise ValueError(f"Checkpoint {ckpt_path} does not contain valid PxD-Bridge state_dict tensors.")
        missing_b, unexpected_b = self.bridge.load_state_dict(bridge_sd, strict=False)
        if unexpected_b:
            raise ValueError(
                f"Unexpected keys when loading PxD-Bridge checkpoint {ckpt_path}: {unexpected_b[:5]}"
            )
        core_missing = [k for k in missing_b if not k.startswith("flow_refiner.")]
        if core_missing:
            raise ValueError(
                f"Checkpoint {ckpt_path} is missing core DualParityBridge parameters: {core_missing[:5]}"
            )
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

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        eqv3_checkpoint: str | Path | None = None,
        eden_yaml_path: str | Path | None = None,
        strict_eqv3_sha256: bool = False,
        reinit_dead_screening: bool = False,
        verify_provenance: bool = True,
        config_overrides: dict[str, Any] | None = None,
        device: str | torch.device = "cpu",
    ) -> "PxDEPCModel":
        """Construct a `PxDEPCModel` with the exact saved `PxDEPCConfig` and load weights."""
        state = torch.load(Path(ckpt_path), map_location="cpu", weights_only=True)
        if "config" not in state:
            raise ValueError(f"Checkpoint {ckpt_path} does not contain a 'config' dictionary")
        cfg_dict = dict(state["config"])
        if config_overrides:
            cfg_dict.update(config_overrides)
        cfg = PxDEPCConfig(**cfg_dict)
        model = cls(
            config=cfg,
            eqv3_checkpoint=eqv3_checkpoint,
            eden_yaml_path=eden_yaml_path,
            strict_eqv3_sha256=strict_eqv3_sha256,
            device=device,
        )
        model.load_epc_checkpoint(
            ckpt_path,
            reinit_dead_screening=reinit_dead_screening,
            allow_config_override=bool(config_overrides),
            verify_provenance=verify_provenance,
        )
        return model

    def save_checkpoint(self, path: str | Path, extra: dict[str, Any] | None = None):
        payload: dict[str, Any] = dict(
            config=asdict(self.config),
            provenance=dict(self._init_provenance),
            bridge=self.bridge.state_dict(),
            decoder=self.decoder.state_dict(),
            epc_head=self.epc_head.state_dict(),
        )
        if self.dos_head is not None:
            payload["dos_head"] = self.dos_head.state_dict()
        if isinstance(self.backbone, StandaloneDualParityBackbone):
            payload["standalone_backbone"] = self.backbone.state_dict()
        else:
            if hasattr(self.backbone, "potcar_ref"):
                payload["potcar_ref"] = self.backbone.potcar_ref.state_dict()
            if hasattr(self.backbone, "model"):
                trainable_names = {
                    name
                    for name, p in self.backbone.model.named_parameters()
                    if p.requires_grad
                }
                keep_keys = set(self._loaded_eqv3_finetuned_keys) | trainable_names
                if keep_keys or self.config.eqv3_train_mode == "full":
                    payload["eqv3_finetuned"] = {
                        k: v.detach().cpu()
                        for k, v in self.backbone.model.state_dict().items()
                        if k in keep_keys or self.config.eqv3_train_mode == "full"
                    }
        for mod_key in (
            "bridge",
            "decoder",
            "epc_head",
            "dos_head",
            "standalone_backbone",
            "potcar_ref",
            "eqv3_finetuned",
        ):
            mod_sd = payload.get(mod_key)
            if isinstance(mod_sd, dict):
                for t_key, t_val in mod_sd.items():
                    if (
                        isinstance(t_val, torch.Tensor)
                        and (t_val.is_floating_point() or t_val.is_complex())
                        and not bool(torch.isfinite(t_val).all().item())
                    ):
                        raise RuntimeError(
                            f"Refusing to save checkpoint {path}: non-finite tensor '{mod_key}.{t_key}'."
                        )
        if extra:
            payload.update(extra)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_target = target.with_name(f".{target.name}.tmp.{os.getpid()}")
        try:
            torch.save(payload, tmp_target)
            os.replace(tmp_target, target)
        finally:
            if tmp_target.exists():
                tmp_target.unlink(missing_ok=True)

    def load_epc_checkpoint(
        self,
        path: str | Path,
        reinit_dead_screening: bool = False,
        allow_config_override: bool = False,
        verify_provenance: bool = True,
    ):
        state = torch.load(Path(path), map_location="cpu", weights_only=True)
        for req_mod in ("bridge", "decoder", "epc_head"):
            if req_mod not in state:
                raise ValueError(f"Checkpoint {path} is missing required '{req_mod}' state_dict.")
        saved_cfg = state.get("config")
        effective_saved_cfg: dict[str, Any] | None = None
        if isinstance(saved_cfg, dict):
            # Materialize full config with defaults so legacy v0.1.0 checkpoints (which omitted
            # newer fields like `epc_use_latent=True`) are still checked against model semantics!
            effective_saved_cfg = asdict(PxDEPCConfig(**saved_cfg))
            mismatches: dict[str, tuple[Any, Any]] = {}
            for key in FORWARD_CONFIG_KEYS:
                expected = effective_saved_cfg[key]
                actual = getattr(self.config, key, None)
                if expected != actual:
                    mismatches[key] = (expected, actual)
            # Architecture-structural keys can never be silently overridden
            for arch_key in ("backbone_type", "decoder_type", "width", "flow_channels", "epc_hidden_dim", "use_odd"):
                if arch_key in mismatches:
                    exp_v, act_v = mismatches[arch_key]
                    raise ValueError(
                        f"Checkpoint architecture mismatch on '{arch_key}': checkpoint requires "
                        f"{exp_v!r} (saved config: backbone_type={effective_saved_cfg.get('backbone_type')!r}, "
                        f"decoder_type={effective_saved_cfg.get('decoder_type')!r}), but model was initialized "
                        f"with {act_v!r}. Use `PxDEPCModel.from_checkpoint(path, eqv3_checkpoint=..., "
                        f"eden_yaml_path=...)` or supply a matching `PxDEPCConfig`."
                    )
            if mismatches:
                if not allow_config_override:
                    details = ", ".join(
                        f"{k}: saved={v[0]!r} vs model={v[1]!r}"
                        for k, v in mismatches.items()
                    )
                    raise ValueError(
                        f"Checkpoint forward-config mismatch ({details}). "
                        "Use `PxDEPCModel.from_checkpoint(path, ...)` to preserve exact forward semantics, "
                        "or pass `allow_config_override=True` to override intentionally."
                    )
                self._config_overrides.update(mismatches)

        saved_prov = state.get("provenance")
        if verify_provenance and isinstance(saved_prov, dict):
            for p_key in ("eqv3_sha256", "eden_yaml_sha256"):
                exp_sha = saved_prov.get(p_key)
                act_sha = self._init_provenance.get(p_key)
                if exp_sha is not None and act_sha is not None and exp_sha != act_sha:
                    raise ValueError(
                        f"Checkpoint provenance mismatch on '{p_key}': checkpoint was trained with "
                        f"{exp_sha}, but current model loaded {act_sha}. Pass `verify_provenance=False` "
                        "only if substituting base files intentionally."
                    )

        self.bridge.load_state_dict(state["bridge"], strict=True)
        if reinit_dead_screening:
            ref = self.bridge.flow_refiner
            if (
                int(torch.count_nonzero(ref.phi_to_ctx.weight)) == 0
                and int(torch.count_nonzero(ref.field_to_1o.weight)) == 0
            ):
                ref.reset_field_injection_parameters()
        self.decoder.load_state_dict(state["decoder"], strict=True)
        self.epc_head.load_state_dict(state["epc_head"], strict=True)
        saved_had_dos = (
            bool(effective_saved_cfg.get("enable_dos_head", True))
            if effective_saved_cfg is not None
            else True
        )
        if self.dos_head is not None:
            if "dos_head" in state:
                self.dos_head.load_state_dict(state["dos_head"], strict=True)
            elif saved_had_dos or not allow_config_override:
                raise ValueError(
                    f"Checkpoint {path} contains no 'dos_head' weights while model has enable_dos_head=True."
                )
        if isinstance(self.backbone, StandaloneDualParityBackbone):
            if "standalone_backbone" not in state:
                raise ValueError(
                    f"Checkpoint {path} is missing required 'standalone_backbone' weights "
                    "for backbone_type='standalone'."
                )
            self.backbone.load_state_dict(state["standalone_backbone"], strict=True)
        else:
            if hasattr(self.backbone, "potcar_ref"):
                if "potcar_ref" in state:
                    self.backbone.potcar_ref.load_state_dict(state["potcar_ref"], strict=True)
                elif self._base_potcar_ref_state:
                    self.backbone.potcar_ref.load_state_dict(self._base_potcar_ref_state, strict=True)
            if hasattr(self.backbone, "model"):
                if self._base_eqv3_state:
                    self.backbone.model.load_state_dict(self._base_eqv3_state, strict=True)
                self._loaded_eqv3_finetuned_keys.clear()
                if "eqv3_finetuned" in state:
                    _, unexpected_eq = self.backbone.model.load_state_dict(
                        state["eqv3_finetuned"], strict=False
                    )
                    if unexpected_eq:
                        raise ValueError(
                            f"Unexpected fine-tuned EqV3 parameter keys in {path}: {unexpected_eq[:5]}"
                        )
                    self._loaded_eqv3_finetuned_keys.update(state["eqv3_finetuned"].keys())

    def forward_graph(
        self,
        graph: DifferentiableCrystalGraph,
        compute_forces: bool = True,
        compute_stress: bool = False,
        decompose_forces: bool = False,
        flow_steps: int | None = None,
        probe_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None,
        *,
        disable_screening: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run closed-loop forward + conservative force/stress autograd on a crystal graph."""
        if decompose_forces:
            compute_forces = True
        pos = graph.pos
        cell = graph.cell
        caller_pos_grad = bool(pos.requires_grad)
        need_geom_grad = compute_forces or compute_stress or caller_pos_grad
        enable_grad = self.training or need_geom_grad
        keep_higher_grad = self.training or caller_pos_grad
        if need_geom_grad and not caller_pos_grad:
            pos = pos.clone().detach().requires_grad_(True)
        strain_raw = (
            torch.zeros((3, 3), dtype=pos.dtype, device=pos.device, requires_grad=True)
            if compute_stress
            else None
        )

        with torch.enable_grad() if enable_grad else torch.no_grad():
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
                disable_screening=disable_screening,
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

                retain = keep_higher_grad or decompose_forces
                grads = torch.autograd.grad(
                    e_tot,
                    grad_targets,
                    create_graph=keep_higher_grad,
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
                # Exact chain-rule force attribution:
                #   F_tot = F_base + F_epc_direct + F_coeff_feedback
                #           + F_screen_feedback + F_latent_electronic
                if e_base.requires_grad:
                    gb = torch.autograd.grad(
                        e_base,
                        pos,
                        retain_graph=True,
                        create_graph=keep_higher_grad,
                        allow_unused=True,
                    )[0]
                    f_base = -gb if gb is not None else torch.zeros_like(pos)
                else:
                    f_base = torch.zeros_like(pos)

                if e_tot.requires_grad and coeff.requires_grad:
                    dE_dc = torch.autograd.grad(
                        e_tot,
                        coeff,
                        retain_graph=True,
                        create_graph=keep_higher_grad,
                        allow_unused=True,
                    )[0]
                else:
                    dE_dc = None
                if dE_dc is not None:
                    gc = torch.autograd.grad(
                        coeff,
                        pos,
                        grad_outputs=dE_dc if keep_higher_grad else dE_dc.detach(),
                        retain_graph=True,
                        create_graph=keep_higher_grad,
                        allow_unused=True,
                    )[0]
                    f_coeff_fb = -gc if gc is not None else torch.zeros_like(pos)
                else:
                    f_coeff_fb = torch.zeros_like(pos)

                scr_vars = [
                    v
                    for v in (
                        screen_info["charges"],
                        screen_info["dipoles_cart"],
                        screen_info["k_tf"],
                    )
                    if v.requires_grad
                ]
                if not disable_screening and e_screen.requires_grad and scr_vars:
                    dE_dscr = torch.autograd.grad(
                        e_screen,
                        scr_vars,
                        retain_graph=True,
                        create_graph=keep_higher_grad,
                        allow_unused=True,
                    )
                    scr_active = [
                        (v, g if keep_higher_grad else g.detach())
                        for v, g in zip(scr_vars, dE_dscr)
                        if g is not None
                    ]
                else:
                    scr_active = []
                if scr_active:
                    gs = torch.autograd.grad(
                        [x[0] for x in scr_active],
                        pos,
                        grad_outputs=[x[1] for x in scr_active],
                        retain_graph=True,
                        create_graph=keep_higher_grad,
                        allow_unused=True,
                    )[0]
                    f_screen_fb = -gs if gs is not None else torch.zeros_like(pos)
                else:
                    f_screen_fb = torch.zeros_like(pos)

                # Use an attached intermediate coordinate node `pos_explicit = pos.clone()`!
                # Because `coeff` and `screen_info` were already computed upstream of `pos_explicit`,
                # differentiating w.r.t. `pos_explicit` takes the exact partial derivative w.r.t. the
                # explicit geometric slot ONLY, while keeping `pos_explicit` attached to `pos` AND `theta`
                # so second derivatives d(F_epc_direct)/d(pos) AND d(F_epc_direct)/d(theta) are BOTH exact!
                pos_explicit = pos.clone() if pos.requires_grad else pos.detach().clone().requires_grad_(True)
                pos_exp_def, cell_exp_def, _, cyclic_vec_exp = graph.deformed_geometry(
                    pos=pos_explicit, cell=cell, strain_raw=strain_raw
                )
                e_epc_explicit, _ = self.epc_head(
                    coeff=coeff,
                    h_1=h_1,
                    h_0=flow_info["h_0"],
                    s_1=flow_info["s_1"],
                    scale=flow_info["scale"],
                    z=graph.z,
                    edge=graph.edge_index,
                    vec_cyclic=cyclic_vec_exp,
                )
                if disable_screening:
                    e_scr_explicit = e_epc_explicit * 0.0
                else:
                    e_scr_explicit = self.bridge.flow_refiner.hartree.solve_electrostatics(
                        q=screen_info["charges"],
                        p_cart=screen_info["dipoles_cart"],
                        k_tf=screen_info["k_tf"],
                        pos_def=pos_exp_def,
                        cell_def=cell_exp_def,
                    )["energy"]
                e_exp_tot = e_epc_explicit + e_scr_explicit
                if e_exp_tot.requires_grad:
                    g_explicit = torch.autograd.grad(
                        e_exp_tot,
                        pos_explicit,
                        retain_graph=keep_higher_grad,
                        create_graph=keep_higher_grad,
                        allow_unused=True,
                    )[0]
                    f_epc_direct = (
                        -g_explicit if g_explicit is not None else torch.zeros_like(pos)
                    )
                else:
                    f_epc_direct = torch.zeros_like(pos)
                f_tot = out["forces"]
                f_joint_elec = f_tot - f_base - f_epc_direct
                f_latent_elec = f_joint_elec - f_coeff_fb - f_screen_fb

                out["forces_base"] = f_base
                out["forces_epc_direct"] = f_epc_direct
                out["forces_coeff_feedback"] = f_coeff_fb
                out["forces_density_feedback"] = f_coeff_fb
                out["forces_screen_feedback"] = f_screen_fb
                out["forces_latent_electronic"] = f_latent_elec
                out["forces_electronic_joint"] = f_joint_elec

        return out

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
        # Clear any stale properties (e.g. forces/stress from a previous geometry when only
        # energy/coeff is requested by `get_deformation_density`) so ASE never serves stale cache!
        self.results = {}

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
            self.results["forces_coeff_feedback"] = (
                out["forces_coeff_feedback"].detach().cpu().numpy()
            )
            self.results["forces_screen_feedback"] = (
                out["forces_screen_feedback"].detach().cpu().numpy()
            )
            self.results["forces_latent_electronic"] = (
                out["forces_latent_electronic"].detach().cpu().numpy()
            )
            self.results["forces_electronic_joint"] = (
                out["forces_electronic_joint"].detach().cpu().numpy()
            )

    def get_deformation_density(
        self, grid_shape: tuple[int, int, int], atoms: Atoms | None = None
    ) -> np.ndarray:
        target_atoms = atoms if atoms is not None else self.atoms
        if target_atoms is None:
            raise RuntimeError("Attach atoms (or pass `atoms=...`) before requesting deformation density")
        if self.check_state(target_atoms) or "coeff" not in self.results:
            self.reset()
            self.get_property("energy", target_atoms)
        coeff = self.results.get("coeff")
        return self.model.predict_grid_density(
            self.atoms, grid_shape=grid_shape, coeff=coeff, dtype=self.dtype
        )
