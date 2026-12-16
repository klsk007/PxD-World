"""Matched NIMS supercell pairs and live harmonic validation for PxD-SCF."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import lzma
from pathlib import Path

import numpy as np
import torch

import train_dielectric_response as baseline
from pxd_epc._polar import ifc_diagnostics, long_range_forces, response_swaps
from pxd_epc._response_residual import NimsHarmonic, _cell
from pxd_epc.dielectric import project_born_asr
from pxd_epc.trainer import HydrideSample
from pxd_epc.wannier_epw import _project_force_constants


@dataclass
class NimsParent:
    row: dict
    path: Path
    reference: HydrideSample
    frames: list[HydrideSample]
    equilibrium_source: str

    @cached_property
    def harmonic(self):
        """Only open the large phonon cell for parents undergoing harmonic evaluation."""
        _verify_source(self.row, self.path)
        return NimsHarmonic(self.path)


def _verify_source(row, path):
    if baseline._sha(path) != row["source_sha256"]:
        raise ValueError(f"Changed NIMS source (SHA-256 mismatch): {path}")


def _symmetry_forbids_forces(atoms, symprec):
    """Every site must have no invariant polar vector under its stabilizer."""
    import spglib

    xyz = atoms.get_scaled_positions()
    ds = spglib.get_symmetry_dataset((atoms.cell.array, xyz, atoms.numbers), symprec=symprec)
    if ds is None or not 195 <= ds.number <= 230:
        return False
    for site in np.unique(ds.equivalent_atoms):
        pos = xyz[site]
        delta = ds.rotations @ pos + ds.translations - pos
        fixed = np.linalg.norm((delta - np.rint(delta)) @ atoms.cell.array, axis=1) < symprec
        if np.linalg.matrix_rank((ds.rotations[fixed] - np.eye(3)).reshape(-1, 3)) < 3:
            return False
    return True


def _step(record, n):
    site = record["atom"] - 1
    u = np.asarray(record["displacement"], dtype=np.float64)
    if not (
        isinstance(site, int) and 0 <= site < n and u.shape == (3,) and np.isfinite(u).all() and u.any()
    ):
        raise ValueError("Invalid NIMS displacement")
    return site, u


def _forces(record, n):
    f = np.asarray(record["forces"], dtype=np.float64)
    if f.shape != (n, 3) or not np.isfinite(f).all():
        raise ValueError("Invalid NIMS supercell forces")
    return f


def _load_parent(row, path, split, limit):
    import yaml

    _verify_source(row, path)
    with lzma.open(path, "rt", encoding="utf8") as handle:
        data = yaml.load(handle.read(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    primitive = _cell(data["primitive_cell"])
    nac = data["nac"]
    eps = np.asarray(nac["dielectric_constant"])
    if not (
        primitive.get_chemical_symbols() == row["symbols"]
        and np.allclose(primitive.cell.array, row["cell"], atol=1e-8, rtol=0)
        and np.allclose(primitive.positions, row["positions"], atol=1e-8, rtol=0)
        and np.allclose(nac["born_effective_charge"], row["born"])
        and np.allclose((eps + eps.T) / 2, row["eps_inf"])
    ):
        raise ValueError(f"Mismatched primitive, NAC labels, or site order in {path}")

    # Small-cell singles and paired_with records share exactly one atom order.
    # The separate phonon_displacements array belongs to the large cell.
    atoms = _cell(data["supercell"])
    n = len(atoms)
    equilibrium, singles, pairs = [], [], []
    for i, first in enumerate(data["displacement_pairs"]):
        a, u = _step(first, n)
        singles.append((f"single-{i}", [(a, u)], first))
        for j, second in enumerate(first.get("paired_with", [])):
            if "forces" not in second:
                continue  # phono3py can omit symmetry-equivalent records
            b, v = _step(second, n)
            if a == b and np.linalg.norm(u + v) < 1e-9:
                # A DFT calculation performed at net displacement zero. An
                # average of two separate signed displacements has O(u²) bias.
                equilibrium.append(_forces(second, n))
            else:
                pairs.append((f"pair-{i}-{j}", [(a, u), (b, v)], second))
    if equilibrium:
        f0 = np.mean(equilibrium, axis=0)
        source = "same_atom_cancellation"
    elif _symmetry_forbids_forces(atoms, float(data["phono3py"]["symmetry_tolerance"])):
        f0 = np.zeros((n, 3))
        source = "cubic_site_symmetry"
    else:
        raise ValueError(f"No verified DFT equilibrium forces for {row['id']}")

    ref = HydrideSample(f"{row['id']}:eq", atoms, forces=f0, split=split)
    chosen = singles[:limit]
    # Spread the remaining budget over all displacement families.
    count = min(limit - len(chosen), len(pairs))
    chosen.extend(pairs[i] for i in np.linspace(0, len(pairs), count, endpoint=False, dtype=int))
    if not chosen:
        raise ValueError(f"No displaced training frames for {row['id']}")
    frames = []
    for tag, steps, record in chosen:
        displaced = atoms.copy()
        for site, du in steps:
            displaced.positions[site] += du
        frames.append(
            HydrideSample(
                f"{row['id']}:{tag}",
                displaced,
                forces=_forces(record, n),
                ref_id=ref.sample_id,
                split=split,
            )
        )
    return NimsParent(row, path, ref, frames, source)


def load_nims(rows, args, *, split):
    """Resolve only the selected manifest rows, with no raw-directory scan."""
    if split not in ("train", "val", "test"):
        raise ValueError(f"Invalid NIMS split {split}")
    if split == "test" and not (
        getattr(args, "evaluate", None) == "test" or getattr(args, "run_test_at_end", False)
    ):
        raise ValueError("The NIMS test split requires explicit test evaluation")
    parents = []
    for row in rows:
        if row["source"] != "nims":
            continue
        if row[args.split] != split or row["id"] != "nims:" + row["parent_id"]:
            raise ValueError(f"NIMS split or parent mismatch for {row['id']}")
        path = args.manifest.parent.parent / row["source_path"]
        suffix = "_phono3py_params.yaml.xz"
        if path.name.endswith(suffix) and path.name.removesuffix(suffix) != row["parent_id"]:
            raise ValueError(f"NIMS parent mismatch for {row['id']}: {path}")
        parents.append(_load_parent(row, path, split, args.nims_disps_per_compound))
    return parents


def harmonic_diagnostics(parent, model, pred, args, profile):
    """Compare total periodic IFCs and diagnose tensor substitutions at fixed cell."""
    h = parent.harmonic

    def forces(u):
        atoms = h.atoms.copy()
        atoms.positions += u.numpy()
        graph = baseline._graph(model, atoms, profile)
        return model.forward_graph(graph, compute_forces=True)["forces"].detach().cpu().double()

    f0 = forces(torch.zeros_like(h.u[0]))
    delta = torch.stack([forces(u) - f0 for u in h.u])
    raw_ref, raw_pred = h.raw_ifc(), h.raw_ifc(delta)
    reference = _project_force_constants(raw_ref)
    prediction = _project_force_constants(raw_pred)
    z_ref = project_born_asr(h.born)
    eps_ref = (h.eps_inf + h.eps_inf.T) / 2
    z_pred = torch.as_tensor(pred["born"], dtype=torch.float64).detach().cpu()
    eps_pred = torch.as_tensor(pred["eps_inf"], dtype=torch.float64).detach().cpu()
    gamma = response_swaps(
        h.gamma(reference),
        h.gamma(prediction),
        h.masses,
        h.cell,
        z_ref,
        z_pred,
        eps_ref,
        eps_pred,
        tol_k=args.tol_k,
    )
    metrics = {}
    ref_delta = -(h.u.flatten(1) @ reference.T).reshape_as(h.u)
    baseline._errors(metrics, "force_eV_A", delta - ref_delta)
    baseline._errors(metrics, "ifc_eV_A2", prediction - reference)
    if len(h.primitive) > 1:
        ref = gamma["phi_ref"]["born_ref"]["eps_ref"]
        out = gamma["phi_pred"]["born_pred"]["eps_pred"]
        for name, left, right in (
            ("to_k", gamma["phi_pred"]["k"], gamma["phi_ref"]["k"]),
            ("lo_k", out["lo_k"], ref["lo_k"]),
        ):
            baseline._errors(metrics, name, h.cell.new_tensor(left) - h.cell.new_tensor(right))
        if ref["eps_static"] is not None and out["eps_static"] is not None:
            baseline._tensor_errors(
                metrics,
                "eps_static",
                h.cell.new_tensor(out["eps_static"]) - h.cell.new_tensor(ref["eps_static"]),
            )

    # Isolate the effect of the Born/dielectric substitution on the same
    # periodic dipole sum. The live SCF endpoints already include electrostatics.
    device = next(model.base.bridge.parameters()).device
    pos = torch.tensor(h.atoms.positions, device=device)
    cell = torch.tensor(h.atoms.cell.array, device=device)

    def lr(z, eps):
        z, eps = z[h.s2p].to(pos), eps.to(pos)
        return torch.stack(
            [
                long_range_forces(u, pos, cell, z, eps, eta=args.eta, g_cut=args.g_cut)
                for u in h.u.to(pos)
            ]
        )

    baseline._errors(metrics, "lr_tensor_swap_eV_A", lr(z_pred, eps_pred) - lr(z_ref, eps_ref))
    meta = dict(
        sites=len(h.atoms),
        displacements=len(h.u),
        gamma=gamma,
        reference_ifc={k: float(v) for k, v in ifc_diagnostics(raw_ref).items()},
        predicted_ifc={k: float(v) for k, v in ifc_diagnostics(raw_pred).items()},
        lr_tensors="primitive tensors repeated via s2p",
        eta=args.eta,
        g_cut=args.g_cut,
        source_sha256=parent.row["source_sha256"],
        equilibrium_source=parent.equilibrium_source,
    )
    return dict(id=parent.row["id"], group_id=parent.row["group_id"], metrics=metrics, meta=meta)
