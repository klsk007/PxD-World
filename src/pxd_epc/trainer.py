"""Asymmetric Coupled Trainer for PxD-EPC on Hydride Superconductor Datasets.

Jointly trains / fine-tunes the bidirectional `R <-> rho <-> (E, F, stress)` loop across
heterogeneous VASP collections:
  - Force/Energy/Stress-only frames (e.g. thousands of AIMD / SSCHA high-pressure configurations)
  - Full electronic + mechanical frames (`CHGCAR` + `POTCAR` + `OUTCAR` + optional `DOSCAR`)
  - Paired phonon-displacement frames (`ref_id` linking R + u to R_0) with direct supervision
    on both charge redistribution `Delta rho(r)` and force response `Delta F` (dynamical matrix)!
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from ase import Atoms
from ase.io import read as ase_read
import numpy as np
import torch
import torch.nn.functional as F

from .graph import DifferentiableCrystalGraph, ProbeMesh, build_crystal_graph
from .model import PxDEPCModel
from .vasp_io import (
    compute_sad_from_potcar,
    read_chgcar,
    read_doscar_fermi_dos,
    read_vasp_trajectory_frames,
)


@dataclass
class HydrideSample:
    """Single structural / electronic training record (supports partial labels)."""

    sample_id: str
    atoms: Atoms
    energy: float | None = None  # eV
    forces: np.ndarray | None = None  # (N, 3) eV / A
    stress: np.ndarray | None = None  # (6,) Voigt eV / A^3
    deform_density: np.ndarray | None = None  # (Nx, Ny, Nz) e / A^3 (rho - SAD)
    nelect: float | None = None  # total valence electrons N_e
    dos_ef: float | None = None  # states / eV / unit cell
    ref_id: str | None = None  # optional equilibrium reference ID for paired Delta_rho / Delta_F
    split: str = "train"  # "train" or "val"

    @property
    def volume(self) -> float:
        return abs(float(np.linalg.det(self.atoms.cell.array)))


@dataclass
class EPCTrainConfig:
    epochs: int = 30
    probes_per_step: int = 1024
    importance_fraction: float = 0.5
    bridge_lr: float = 1e-4
    decoder_lr: float = 2e-5
    epc_lr: float = 2e-4
    backbone_lr: float = 1e-5
    anchor_weight: float = 1e-2
    energy_weight: float = 1.0
    force_weight: float = 10.0
    stress_weight: float = 2.0
    density_weight: float = 5.0
    delta_density_weight: float = 10.0
    delta_force_weight: float = 10.0
    dos_weight: float = 0.2
    flow_straight_weight: float = 0.05
    flow_ke_weight: float = 1e-3
    grad_clip: float = 1.0
    seed: int = 42


def load_samples_from_manifest(manifest_path: str | Path) -> list[HydrideSample]:
    """Load an asymmetric hydride dataset from a JSON manifest.

    Manifest format (list of dicts):
      [
        {
          "id": "LaH10_200GPa_eq",
          "outcar": "runs/eq/OUTCAR",          # or "poscar" + explicit energy/forces/stress
          "chgcar": "runs/eq/CHGCAR.gz",       # optional
          "potcar": "runs/POTCAR",             # required if chgcar is given (e.g. La + H_h)
          "doscar": "runs/eq/DOSCAR",          # optional
          "split": "train"
        },
        {
          "id": "LaH10_200GPa_phonon_mode12",
          "outcar": "runs/ph12/OUTCAR",
          "chgcar": "runs/ph12/CHGCAR.gz",
          "potcar": "runs/POTCAR",
          "ref_id": "LaH10_200GPa_eq",         # enables paired Delta_rho & Delta_F loss!
          "split": "train"
        }
      ]
    """
    mpath = Path(manifest_path)
    base_dir = mpath.parent
    entries = json.loads(mpath.read_text(encoding="utf-8"))
    samples: list[HydrideSample] = []

    for idx, item in enumerate(entries):
        sid = str(item.get("id", f"sample_{idx:04d}"))
        split = str(item.get("split", "train"))
        ref_id = item.get("ref_id")

        atoms: Atoms | None = None
        energy = item.get("energy")
        forces = (
            np.asarray(item["forces"], dtype=np.float32)
            if item.get("forces") is not None
            else None
        )
        stress = (
            np.asarray(item["stress"], dtype=np.float32)
            if item.get("stress") is not None
            else None
        )

        if item.get("outcar") or item.get("vasprun"):
            tpath = base_dir / (item.get("outcar") or item.get("vasprun"))
            frame_idx = str(item.get("frame", "-1"))
            frames = read_vasp_trajectory_frames(tpath, index=frame_idx)
            if len(frames) == 1:
                fr = frames[0]
                atoms = fr["atoms"]
                if energy is None:
                    energy = fr["energy"]
                if forces is None:
                    forces = fr["forces"]
                if stress is None:
                    stress = fr["stress"]
            else:
                for f_i, fr in enumerate(frames):
                    samples.append(
                        HydrideSample(
                            sample_id=f"{sid}_f{f_i:04d}",
                            atoms=fr["atoms"],
                            energy=fr["energy"],
                            forces=fr["forces"],
                            stress=fr["stress"],
                            split=split,
                        )
                    )
                continue

        deform_rho = None
        nelect = item.get("nelect")
        if item.get("chgcar"):
            cpath = base_dir / item["chgcar"]
            chg_atoms, total_rho = read_chgcar(cpath)
            if atoms is None:
                atoms = chg_atoms
            if item.get("potcar"):
                sad_rho, pot_nelect = compute_sad_from_potcar(
                    chg_atoms, total_rho.shape, base_dir / item["potcar"]
                )
                deform_rho = (total_rho - sad_rho).astype(np.float32)
                if nelect is None:
                    nelect = pot_nelect
            elif item.get("deform_npz"):
                deform_rho = np.load(base_dir / item["deform_npz"])[
                    "deformation_density"
                ].astype(np.float32)
            else:
                raise ValueError(
                    f"Sample {sid} specifies 'chgcar' without 'potcar' (needed for hard-PAW SAD)"
                )

        if atoms is None and item.get("structure"):
            atoms = ase_read(str(base_dir / item["structure"]))
        if atoms is None:
            raise ValueError(f"Sample {sid} did not provide any structure source")

        dos_ef = item.get("dos_ef")
        if dos_ef is None and item.get("doscar"):
            dos_ef = read_doscar_fermi_dos(base_dir / item["doscar"])

        samples.append(
            HydrideSample(
                sample_id=sid,
                atoms=atoms,
                energy=float(energy) if energy is not None else None,
                forces=forces,
                stress=stress,
                deform_density=deform_rho,
                nelect=float(nelect) if nelect is not None else float(len(atoms)),
                dos_ef=float(dos_ef) if dos_ef is not None else None,
                ref_id=ref_id,
                split=split,
            )
        )

    return samples


class _PreparedSample:
    """Precomputed crystal graph, ProbeMesh, and Horvitz-Thompson voxel importance weights."""

    def __init__(
        self,
        raw: HydrideSample,
        cutoff: float,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self.raw = raw
        self.graph: DifferentiableCrystalGraph = build_crystal_graph(
            raw.atoms, cutoff=cutoff, device=device, dtype=dtype
        )
        self.mesh: ProbeMesh | None = None
        self.flat_deform: np.ndarray | None = None
        self.imp_probs: np.ndarray | None = None
        self.grid_shape: tuple[int, int, int] | None = None

        if raw.deform_density is not None:
            self.grid_shape = tuple(int(s) for s in raw.deform_density.shape)
            self.mesh = ProbeMesh(raw.atoms, shape=self.grid_shape, cutoff=cutoff)
            self.flat_deform = raw.deform_density.ravel().astype(np.float32)
            abs_d = np.abs(self.flat_deform).astype(np.float64) + 1e-6
            self.imp_probs = abs_d / abs_d.sum()

    def sample_voxels(
        self,
        n_probes: int,
        imp_frac: float,
        rng: np.random.Generator,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[
        np.ndarray,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, int],
        torch.Tensor,
        torch.Tensor,
    ]:
        """Draw hybrid uniform + |Delta_rho|-importance voxels with unbiased HT weights."""
        assert self.mesh is not None and self.flat_deform is not None and self.imp_probs is not None
        n_tot = self.flat_deform.size
        k = min(int(n_probes), n_tot)

        if imp_frac <= 0.0:
            idx = rng.choice(n_tot, size=k, replace=False)
            weights = np.ones(k, dtype=np.float32)
        else:
            q_mix = (1.0 - imp_frac) * (1.0 / n_tot) + imp_frac * self.imp_probs
            idx = rng.choice(n_tot, size=k, replace=(k > n_tot // 2), p=q_mix)
            # Clipped Horvitz-Thompson inverse-probability weights for unbiased grid integral
            ht = 1.0 / (n_tot * q_mix[idx])
            weights = np.clip(ht, 0.1, 10.0).astype(np.float32)
            weights /= weights.mean()

        pts, sites, vec_cyc = self.mesh.query_flat_indices(idx)
        probe_tuple = (
            torch.as_tensor(pts, dtype=torch.long, device=device),
            torch.as_tensor(sites, dtype=torch.long, device=device),
            torch.as_tensor(vec_cyc, dtype=dtype, device=device),
            k,
        )
        targets = torch.as_tensor(self.flat_deform[idx], dtype=dtype, device=device)
        w_tensor = torch.as_tensor(weights, dtype=dtype, device=device)
        return idx, probe_tuple, targets, w_tensor

    def query_fixed_voxels(
        self, idx: np.ndarray, device: torch.device, dtype: torch.dtype
    ) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int], torch.Tensor]:
        assert self.mesh is not None and self.flat_deform is not None
        pts, sites, vec_cyc = self.mesh.query_flat_indices(idx)
        probe_tuple = (
            torch.as_tensor(pts, dtype=torch.long, device=device),
            torch.as_tensor(sites, dtype=torch.long, device=device),
            torch.as_tensor(vec_cyc, dtype=dtype, device=device),
            len(idx),
        )
        targets = torch.as_tensor(self.flat_deform[idx], dtype=dtype, device=device)
        return probe_tuple, targets


def flow_trajectory_loss(
    h_1: torch.Tensor,
    flow_info: dict[str, Any],
    straight_weight: float = 0.05,
    ke_weight: float = 1e-3,
) -> torch.Tensor:
    velocities = flow_info.get("velocities", [])
    if not velocities:
        return h_1.new_zeros(())
    h_0 = flow_info["h_0"]
    scale = flow_info["scale"]
    disp = ((h_1 - h_0) / scale).detach()

    s_sum = h_1.new_zeros(())
    k_sum = h_1.new_zeros(())
    for v in velocities:
        vn = v / scale
        s_sum = s_sum + (vn - disp).square().mean()
        k_sum = k_sum + vn.square().mean()
    n = float(len(velocities))
    return straight_weight * (s_sum / n) + ke_weight * (k_sum / n)


class AsymmetricEPCTrainer:
    """Trains PxD-EPC jointly on forces, energies, stresses, densities, and phonon responses."""

    def __init__(
        self,
        model: PxDEPCModel,
        samples: list[HydrideSample],
        config: EPCTrainConfig | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        self.model = model
        self.cfg = config or EPCTrainConfig()
        self.dtype = dtype
        self.dev = model.dev
        self.rng = np.random.default_rng(self.cfg.seed)

        self.prepared: dict[str, _PreparedSample] = {}
        self.train_ids: list[str] = []
        self.val_ids: list[str] = []

        for s in samples:
            prep = _PreparedSample(
                s, cutoff=model.config.cutoff, device=self.dev, dtype=dtype
            )
            self.prepared[s.sample_id] = prep
            if s.split == "val":
                self.val_ids.append(s.sample_id)
            else:
                self.train_ids.append(s.sample_id)

        if not self.train_ids:
            raise ValueError("Dataset contains zero training samples")

        # Snapshot initial Bridge & Decoder weights for L2-SP anchor regularization
        self.anchors: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
        for mod in (self.model.bridge, self.model.decoder):
            for name, p in mod.named_parameters():
                if p.requires_grad and not any(
                    tag in name for tag in ("hartree", "flow_refiner")
                ):
                    self.anchors.append((p, p.detach().clone()))

        param_groups = [
            dict(params=[p for p in self.model.bridge.parameters() if p.requires_grad], lr=self.cfg.bridge_lr),
            dict(params=[p for p in self.model.decoder.parameters() if p.requires_grad], lr=self.cfg.decoder_lr),
            dict(params=[p for p in self.model.epc_head.parameters() if p.requires_grad], lr=self.cfg.epc_lr),
        ]
        if self.model.dos_head is not None:
            param_groups.append(
                dict(params=[p for p in self.model.dos_head.parameters() if p.requires_grad], lr=self.cfg.epc_lr)
            )
        bb_params = [p for p in self.model.backbone.parameters() if p.requires_grad]
        if bb_params:
            param_groups.append(dict(params=bb_params, lr=self.cfg.backbone_lr))

        self.optimizer = torch.optim.AdamW(param_groups, weight_decay=0.0)
        total_steps = max(1, self.cfg.epochs * len(self.train_ids))
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=total_steps, eta_min=1e-6
        )
        self._epoch_ref_cache: dict[str, dict[str, torch.Tensor]] = {}

    def refresh_reference_cache(self):
        """Cache detached (forces, coeff) for the distinct equilibrium references once per half-epoch."""
        ref_ids = {
            self.prepared[sid].raw.ref_id
            for sid in self.train_ids
            if self.prepared[sid].raw.ref_id in self.prepared
        }
        self._epoch_ref_cache.clear()
        if not ref_ids:
            return
        self.model.eval()
        for rid in ref_ids:
            rprep = self.prepared[rid]
            need_f = rprep.raw.forces is not None
            rout = self.model.forward_graph(
                rprep.graph,
                compute_forces=need_f,
                compute_stress=False,
            )
            entry: dict[str, torch.Tensor] = dict(coeff=rout["coeff"].detach())
            if need_f:
                entry["forces"] = rout["forces"].detach()
            self._epoch_ref_cache[rid] = entry

    def _l2sp_loss(self) -> torch.Tensor:
        if not self.anchors or self.cfg.anchor_weight <= 0.0:
            return torch.zeros((), dtype=self.dtype, device=self.dev)
        acc = torch.zeros((), dtype=self.dtype, device=self.dev)
        for p, p0 in self.anchors:
            acc = acc + (p - p0).square().mean()
        return self.cfg.anchor_weight * (acc / len(self.anchors))

    def step_sample(self, sid: str) -> dict[str, float]:
        self.model.train()
        prep = self.prepared[sid]
        raw = prep.raw

        want_forces = raw.forces is not None
        want_stress = raw.stress is not None

        voxel_idx = None
        probe_tuple = None
        rho_target = None
        rho_weights = None
        if prep.mesh is not None:
            voxel_idx, probe_tuple, rho_target, rho_weights = prep.sample_voxels(
                n_probes=self.cfg.probes_per_step,
                imp_frac=self.cfg.importance_fraction,
                rng=self.rng,
                device=self.dev,
                dtype=self.dtype,
            )

        # Retrieve paired equilibrium reference from fast epoch cache (eliminates 72 redundant EqV3 passes/epoch!)
        ref_forces_detached = None
        ref_rho_pred_detached = None
        ref_rho_tgt = None
        ref_volume = 1.0
        if raw.ref_id is not None and raw.ref_id in self.prepared:
            ref_prep = self.prepared[raw.ref_id]
            ref_raw = ref_prep.raw
            ref_volume = ref_raw.volume
            cached_ref = self._epoch_ref_cache.get(raw.ref_id)
            if cached_ref is None:
                self.refresh_reference_cache()
                cached_ref = self._epoch_ref_cache.get(raw.ref_id, {})

            if (
                voxel_idx is not None
                and ref_prep.mesh is not None
                and ref_prep.grid_shape == prep.grid_shape
                and "coeff" in cached_ref
            ):
                ref_probe, ref_rho_tgt = ref_prep.query_fixed_voxels(
                    voxel_idx, device=self.dev, dtype=self.dtype
                )
                r_pts, r_sites, r_vecs, r_cnt = ref_probe
                with torch.no_grad():
                    ref_rho_pred_detached = self.model.decoder.field(
                        cached_ref["coeff"],
                        ref_prep.graph.z,
                        r_pts,
                        r_sites,
                        r_vecs,
                        r_cnt,
                    ).detach()

            if (
                raw.forces is not None
                and ref_raw.forces is not None
                and len(ref_raw.atoms) == len(raw.atoms)
            ):
                ref_forces_detached = cached_ref.get("forces")

        self.model.train()
        out = self.model.forward_graph(
            prep.graph,
            compute_forces=want_forces,
            compute_stress=want_stress,
            probe_tuple=probe_tuple,
        )

        loss = self._l2sp_loss() + flow_trajectory_loss(
            out["h_1"],
            out["flow_info"],
            straight_weight=self.cfg.flow_straight_weight,
            ke_weight=self.cfg.flow_ke_weight,
        )
        metrics: dict[str, float] = {}

        n_atoms = len(raw.atoms)
        if raw.energy is not None:
            e_tgt = torch.tensor(raw.energy, dtype=self.dtype, device=self.dev)
            l_e = F.smooth_l1_loss(out["energy"] / n_atoms, e_tgt / n_atoms, beta=0.02)
            loss = loss + self.cfg.energy_weight * l_e
            metrics["energy_mae_per_atom"] = float(
                (out["energy"] - e_tgt).abs().item() / n_atoms
            )

        if raw.forces is not None:
            f_tgt = torch.as_tensor(raw.forces, dtype=self.dtype, device=self.dev)
            l_f = F.smooth_l1_loss(out["forces"], f_tgt, beta=0.05)
            loss = loss + self.cfg.force_weight * l_f
            metrics["force_mae"] = float((out["forces"] - f_tgt).abs().mean().item())

        if raw.stress is not None:
            s_tgt = torch.as_tensor(raw.stress, dtype=self.dtype, device=self.dev)
            l_s = F.smooth_l1_loss(out["stress"], s_tgt, beta=0.01)
            loss = loss + self.cfg.stress_weight * l_s
            metrics["stress_mae"] = float((out["stress"] - s_tgt).abs().mean().item())

        if rho_target is not None and rho_weights is not None:
            nelect = max(float(raw.nelect or n_atoms), 1.0)
            vol = raw.volume
            err = (out["probe_density"] - rho_target).abs()
            # Percent of valence electron count N_e: 100 * V * mean(|delta_rho|) / N_e
            l_rho = (rho_weights * err).mean() * (vol / nelect)
            loss = loss + self.cfg.density_weight * l_rho
            metrics["density_pct"] = float(100.0 * l_rho.detach().item())

        if raw.dos_ef is not None and "dos_ef" in out:
            d_tgt = torch.tensor(raw.dos_ef, dtype=self.dtype, device=self.dev)
            l_dos = F.smooth_l1_loss(out["dos_ef"] / n_atoms, d_tgt / n_atoms, beta=0.05)
            loss = loss + self.cfg.dos_weight * l_dos
            metrics["dos_mae"] = float((out["dos_ef"] - d_tgt).abs().item())

        # Paired phonon-perturbation supervision (locks dc_rho/dR and dynamical matrix Delta F!)
        if raw.ref_id is not None and raw.ref_id in self.prepared:
            ref_raw = self.prepared[raw.ref_id].raw
            if (
                ref_rho_pred_detached is not None
                and ref_rho_tgt is not None
                and rho_target is not None
                and rho_weights is not None
            ):
                nelect = max(float(raw.nelect or n_atoms), 1.0)
                dq_pred = raw.volume * out["probe_density"] - ref_volume * ref_rho_pred_detached
                dq_dft = raw.volume * rho_target - ref_volume * ref_rho_tgt
                l_drho = (rho_weights * (dq_pred - dq_dft).abs()).mean() / nelect
                loss = loss + self.cfg.delta_density_weight * l_drho
                metrics["delta_density_pct"] = float(100.0 * l_drho.detach().item())

            if ref_forces_detached is not None and raw.forces is not None and ref_raw.forces is not None:
                f_tgt = torch.as_tensor(raw.forces, dtype=self.dtype, device=self.dev)
                f_ref_tgt = torch.as_tensor(
                    ref_raw.forces, dtype=self.dtype, device=self.dev
                )
                df_pred = out["forces"] - ref_forces_detached
                df_dft = f_tgt - f_ref_tgt
                l_df = F.smooth_l1_loss(df_pred, df_dft, beta=0.02)
                loss = loss + self.cfg.delta_force_weight * l_df
                metrics["delta_force_mae"] = float(
                    (df_pred - df_dft).abs().mean().item()
                )

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.cfg.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        self.optimizer.step()
        self.scheduler.step()

        metrics["loss"] = float(loss.detach().item())
        return metrics

    def evaluate_validation(self) -> dict[str, float]:
        eval_ids = self.val_ids if self.val_ids else self.train_ids
        self.model.eval()
        agg: dict[str, list[float]] = {}

        for sid in eval_ids:
            prep = self.prepared[sid]
            raw = prep.raw
            n_atoms = len(raw.atoms)
            probe_tuple = None
            rho_tgt = None
            if prep.mesh is not None:
                _, probe_tuple, rho_tgt, _ = prep.sample_voxels(
                    n_probes=min(4096, prep.flat_deform.size),
                    imp_frac=0.0,  # strictly uniform validation
                    rng=self.rng,
                    device=self.dev,
                    dtype=self.dtype,
                )
            out = self.model.forward_graph(
                prep.graph,
                compute_forces=(raw.forces is not None),
                compute_stress=(raw.stress is not None),
                probe_tuple=probe_tuple,
            )
            if raw.energy is not None:
                agg.setdefault("val_energy_mae_per_atom", []).append(
                    abs(float(out["energy"].detach().item()) - raw.energy) / n_atoms
                )
            if raw.forces is not None:
                f_t = torch.as_tensor(raw.forces, dtype=self.dtype, device=self.dev)
                agg.setdefault("val_force_mae", []).append(
                    float((out["forces"].detach() - f_t).abs().mean().item())
                )
            if raw.stress is not None:
                s_t = torch.as_tensor(raw.stress, dtype=self.dtype, device=self.dev)
                agg.setdefault("val_stress_mae", []).append(
                    float((out["stress"].detach() - s_t).abs().mean().item())
                )
            if rho_tgt is not None:
                nelect = max(float(raw.nelect or n_atoms), 1.0)
                err = (out["probe_density"].detach() - rho_tgt).abs().mean().item()
                agg.setdefault("val_density_pct", []).append(
                    100.0 * raw.volume * err / nelect
                )

        return {k: float(np.mean(v)) for k, v in agg.items()}

    def fit(self, save_path: str | Path | None = None) -> list[dict[str, float]]:
        history: list[dict[str, float]] = []
        best_score = float("inf")

        for ep in range(1, self.cfg.epochs + 1):
            self.refresh_reference_cache()
            order = self.rng.permutation(len(self.train_ids)).tolist()
            ep_stats: dict[str, list[float]] = {}
            half = max(1, len(order) // 2)
            for step_i, idx in enumerate(order):
                if step_i == half:
                    self.refresh_reference_cache()
                m = self.step_sample(self.train_ids[idx])
                for k, v in m.items():
                    ep_stats.setdefault(k, []).append(v)

            summary = {k: float(np.mean(v)) for k, v in ep_stats.items()}
            summary["epoch"] = float(ep)
            val_metrics = self.evaluate_validation()
            summary.update(val_metrics)
            history.append(summary)
            vf_mev = 1000.0 * val_metrics.get("val_force_mae", 0.0)
            vr_pct = val_metrics.get("val_density_pct", 0.0)
            print(
                f"  [Epoch {ep:02d}/{self.cfg.epochs:02d}] loss={summary['loss']:.4f} | "
                f"val_F={vf_mev:.2f} meV/A | val_rho={vr_pct:.3f}%",
                flush=True,
            )

            has_train_rho = (
                self.cfg.density_weight > 0.0 or self.cfg.delta_density_weight > 0.0
            ) and any(
                self.prepared[sid].mesh is not None for sid in self.train_ids
            )
            if "val_force_mae" in val_metrics:
                # Balance meV/A force MAE with density % error only when density supervision is active
                score = 1000.0 * val_metrics["val_force_mae"] + (
                    4.0 * val_metrics.get("val_density_pct", 0.0)
                    if has_train_rho
                    else 0.0
                )
            elif has_train_rho and "val_density_pct" in val_metrics:
                score = val_metrics["val_density_pct"]
            else:
                score = summary.get("loss", float("inf"))
            if save_path is not None and score <= best_score:
                best_score = score
                self.model.save_checkpoint(save_path, extra=dict(epoch=ep, metrics=summary))

        return history
