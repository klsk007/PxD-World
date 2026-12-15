#!/usr/bin/env python3
"""Train an O(3)-equivariant Wannier head on Hyd81 and/or multi-domain manifests.
Superconducting T_c + Electron-Phonon Electrical Conductivity sigma(T) Benchmarks.

Warm-starts from `PxD-ERC-Hyd81.pt` (freezing the mechanical + electron-density backbone/bridge
so 19.82 meV/A forces, 0.408 GPa stress, and 0.952% valence density accuracy are preserved
identically), trains `EquivariantWannierHead` with hybrid supervision:
  1. Real-space Lowdin Wannier Hamiltonian `H(R_cell)` (`num_iter = 0`);
  2. Paired phonon/SSCHA deformation potential `Delta H(R_cell) = H(R_pert) - H(R_ref)`;
  3. Differentiable Bloch `torch.linalg.eigh` band supervision weighted around `E_F`;
  4. Gauge-independent, energy-windowed spectra from DFT or external MLWF models;
and then executes GPU-capable `PxD-EPW` calculations of Eliashberg `alpha^2 F(omega)`, `lambda`,
`omega_log`, strong-coupling Allen-Dynes `T_c`, and temperature-dependent EPC electrical
conductivity `sigma(T)` / resistivity `rho(T)` with k-mesh convergence diagnostics.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import tempfile
import time
from typing import Any

from ase import Atoms
from ase.io import read as ase_read
import numpy as np
import torch
import torch.nn.functional as F

from pxd_epc import (
    DEFAULT_WANNIER_VALENCE_BY_SYMBOL,
    MissingWannierValenceError,
    PxDEPCModel,
    UNIFIED_WANNIER_SPECS,
    WannierBasisSpec,
    WannierRPlan,
    auto_epw_k_mesh,
    build_crystal_graph,
    compute_epw_tc_and_conductivity,
    enumerate_lattice_r_vectors,
    parse_valence_spec,
)
from pxd_epc.wannier_epw import (
    _HYD81_VALENCE,
    bloch_eigvalsh_fast,
    canonicalize_vasp_hr_to_poscar,
    shift_hr_onsite_energy,
    solve_fermi_level,
)


@dataclass
class CachedWannierSample:
    sample_id: str
    group: str
    family: str
    cfg_name: str
    split: str
    ref_id: str
    atoms: Atoms
    fermi_eV: float
    h_1: torch.Tensor
    s_1: torch.Tensor
    z: torch.Tensor
    pos: torch.Tensor
    cell: torch.Tensor
    r_vectors: np.ndarray
    r0_idx: int
    active_r_mask: torch.Tensor | None
    sig_elem_mask: torch.Tensor | None
    deg: np.ndarray
    h_r_target: torch.Tensor | None
    k_points: np.ndarray
    w90_grid_eigs: torch.Tensor | None
    dft_grid_eigs: np.ndarray
    froz_max_eV: float = 3.5
    ref_hr_target: torch.Tensor | None = None
    ref_sig_mask: torch.Tensor | None = None
    r_plan: WannierRPlan | None = None
    ref_r_plan: WannierRPlan | None = None
    has_hr: bool = True
    ref_w90_grid_eigs: torch.Tensor | None = None
    manifest_hr: bool = False


def injective_window_metrics_np(
    dft_eigs: np.ndarray,
    pred_eigs: np.ndarray,
    ef: float,
    emin_rel: float = -4.0,
    emax_rel: float = 2.5,
) -> dict[str, float | int]:
    if (dft_eigs.ndim != 2 or pred_eigs.ndim != 2 or len(dft_eigs) != len(pred_eigs)
            or not np.isfinite(ef) or not np.isfinite(dft_eigs).all() or not np.isfinite(pred_eigs).all()):
        raise ValueError("Expected finite DFT and predicted spectra on the same k grid.")
    emin, emax = ef + emin_rel, ef + emax_rel
    errs_mev = []
    for ik in range(dft_eigs.shape[0]):
        d_sub = dft_eigs[ik][(dft_eigs[ik] >= emin) & (dft_eigs[ik] <= emax)]
        if len(d_sub) == 0:
            continue
        m, n = len(d_sub), len(pred_eigs[ik])
        if n < m:
            raise ValueError(f"Cannot match {m} DFT levels to {n} Wannier levels at k={ik}.")
        dp = np.full((m + 1, n + 1), 1e18, dtype=np.float64)
        dp[0, :] = 0.0
        for i in range(1, m + 1):
            # Prefix minima implement the skip-or-match recurrence over all
            # remaining candidate levels at once on long line-mode paths.
            end = n - (m - i)
            costs = np.abs(d_sub[i - 1] - pred_eigs[ik, i - 1:end])
            dp[i, i:end + 1] = np.minimum.accumulate(dp[i - 1, i - 1:end] + costs)
        i, j = m, m + int(np.argmin(dp[m, m:]))
        while i > 0:
            cost = abs(d_sub[i - 1] - pred_eigs[ik, j - 1])
            if j > i and abs(dp[i, j] - dp[i, j - 1]) < 1e-12:
                j -= 1
            else:
                errs_mev.append(1000.0 * cost)
                i -= 1
                j -= 1
    if not errs_mev:
        raise ValueError("No DFT states in the comparison window.")
    arr = np.array(errs_mev, dtype=np.float64)
    return dict(
        n_states_checked=int(len(arr)),
        mae_meV=round(float(np.mean(arr)), 3),
        rmse_meV=round(float(np.sqrt(np.mean(arr**2))), 3),
        p95_meV=round(float(np.percentile(arr, 95)), 3),
        max_meV=round(float(np.max(arr)), 3),
    )


def _group_reports(root: Path) -> dict[str, dict]:
    reports = {}
    seen_ids = set()
    for directory in sorted((root / "groups").iterdir()):
        if not directory.is_dir():
            continue
        report = json.loads((directory / "group_validation.json").read_text())
        group, records = report["group"], report["records"]
        if directory.name != group or group in reports:
            raise ValueError(f"Invalid or duplicate Wannier group {group!r} in {directory}.")
        if report["family"] in ("LaH10", "CaH6") and "exclude_bands" in report:
            expected = {"LaH10": "1", "CaH6": "1-8"}[report["family"]]
            if report["exclude_bands"] != expected:
                raise ValueError(f"{group}: unexpected semi-core exclusion for Hyd81 electron counts.")
        refs = [r for r in records if r["cfg"] == "ref"]
        if len(refs) != 1 or refs[0].get("ref_id"):
            raise ValueError(f"{group} requires one unpaired reference.")
        ref = refs[0]
        for rec in records:
            sid, split = rec["id"], rec["split"]
            if not isinstance(sid, str) or not sid.strip() or sid in seen_ids:
                raise ValueError(f"Missing or duplicate sample ID {sid!r}.")
            seen_ids.add(sid)
            if split not in ("train", "val", "test"):
                raise ValueError(f"{sid}: invalid split {split!r}.")
            if rec is not ref:
                # Perturbations in the published validation set share a training reference.
                # Never let held-out labels enter a training pair or test labels enter selection.
                if rec.get("ref_id") != ref["id"] or ref["split"] not in ("train", split):
                    raise ValueError(f"{sid}: invalid or leaking ref_id {rec.get('ref_id')!r} in {split}.")
        reports[group] = report
    if not reports:
        raise ValueError("Empty Wannier dataset.")
    return reports


def _feature_key(model: PxDEPCModel) -> str:
    """Fingerprint the loaded state, including any external backbone and in-memory changes."""
    h = hashlib.sha256()
    h.update(json.dumps([asdict(model.config), model._init_provenance], sort_keys=True).encode())
    for key, value in model.state_dict().items():
        if key.startswith("wannier_head."):  # independent of frozen graph features
            continue
        h.update(repr((key, value.shape, value.dtype)).encode())
        h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


def _frozen_features(model, atoms, entries, sid, geometry, dtype):
    dev = model.dev
    entry = entries.get(sid)
    if isinstance(entry, dict) and entry.get("geometry") == geometry:
        h, s = entry.get("h_1"), entry.get("s_1")
        if all(isinstance(x, torch.Tensor) and x.shape == (len(atoms), width)
               and x.dtype == dtype and torch.isfinite(x).all() for x, width in ((h, 842), (s, 64))):
            return h.to(dev), s.to(dev)
    graph = build_crystal_graph(atoms, cutoff=model.config.cutoff, device=dev, dtype=dtype)
    out = model.forward_graph(graph, compute_forces=False, compute_stress=False)
    h, s = out["h_1"].detach(), out["flow_info"]["s_1"].detach()
    if not torch.isfinite(h).all() or not torch.isfinite(s).all():
        raise ValueError(f"{sid}: non-finite frozen features.")
    entries[sid] = dict(geometry=geometry, h_1=h.cpu(), s_1=s.cpu())
    return h, s


def _gather_hr(r_full, hr_full, requested):
    """Canonical HR has unit degeneracies. Unlisted lattice translations are zero."""
    rows = {tuple(r): i for i, r in enumerate(r_full)}
    indices = np.array([rows.get(tuple(r), -1) for r in requested])
    result = hr_full[indices]
    result[indices < 0] = 0.0
    return result


def _shell_masks(hr, r, pos, cell, cutoff, r0):
    shifts = torch.as_tensor(r, dtype=cell.dtype, device=cell.device) @ cell
    disp = pos[None, None, :, :] + shifts[:, None, None, :] - pos[None, :, None, :]
    active = disp.norm(dim=-1).amin(dim=(1, 2)) < cutoff
    significant = (hr.abs() > 1.5e-3) & active[:, None, None]
    significant[r0] = True
    return active, significant


def _infer_dataset_basis_spec(
    group_reports: dict[str, dict],
    valence_override: dict[str, float] | str | None = None,
    fermi_aligned: bool = False,
    *,
    fallback: dict[str, tuple[tuple[int, ...], float]] | None = None,
    present_symbols: set[str] | None = None,
) -> tuple[WannierBasisSpec, tuple[int, ...]]:
    """Build a unified `WannierBasisSpec` dynamically from arbitrary multi-element group projections."""
    la_counts = {v["num_wann"] for v in group_reports.values()
                 if v.get("family") == "LaH10" and not v.get("manifest")}
    if len(la_counts) > 1 or not la_counts.issubset({19, 26}):
        raise ValueError(f"Mixed or invalid LaH10 basis sizes {la_counts}.")
    la_shells = (0, 1, 2) if 19 in la_counts else (0, 1, 2, 3)

    shells_by_sym: dict[str, tuple[int, ...]] = {}
    group_valences: dict[str, float] = {}
    saw_missing_proj = False
    for grp, vdata in group_reports.items():
        projs = vdata.get("projections")
        if projs:
            gspec = WannierBasisSpec.from_projections(projs)
            for sym, sh in gspec.shells_by_symbol.items():
                if sym in shells_by_sym and shells_by_sym[sym] != sh:
                    raise ValueError(
                        f"Conflicting Wannier shells for {sym} in {grp}: {sh} vs {shells_by_sym[sym]}."
                    )
                shells_by_sym[sym] = sh
        elif not vdata.get("manifest"):
            saw_missing_proj = True
        if "valence_electrons" in vdata and vdata["valence_electrons"] is not None:
            gv = parse_valence_spec(vdata["valence_electrons"])
            for sym, cnt in gv.items():
                if sym in group_valences and abs(group_valences[sym] - cnt) > 1e-9:
                    raise ValueError(
                        f"Conflicting valence_electrons for {sym} in {grp}: {cnt} vs {group_valences[sym]}."
                    )
                group_valences[sym] = cnt

    if saw_missing_proj or (not shells_by_sym and fallback is None):
        legacy_hyd = {"H": (0,), "S": (0, 1, 2), "Ca": (0, 1, 2), "La": la_shells}
        for sym, sh in legacy_hyd.items():
            if sym in shells_by_sym and shells_by_sym[sym] != sh:
                raise ValueError(f"Conflicting legacy Hyd81 shells for {sym}: {shells_by_sym[sym]} vs {sh}.")
            shells_by_sym.setdefault(sym, sh)

    if fallback is not None:
        for sym in sorted(present_symbols or ()):
            if sym in fallback:
                sh, valence = fallback[sym]
                shells_by_sym.setdefault(sym, sh)
                group_valences.setdefault(sym, valence)
            elif sym not in shells_by_sym:
                raise ValueError(f"Missing Wannier basis for {sym}. Supply --basis-spec.")

    ovr_map = parse_valence_spec(valence_override) if valence_override is not None else {}
    unknown_ovr = set(ovr_map) - set(shells_by_sym)
    if unknown_ovr:
        raise ValueError(f"--valence specifies elements absent from dataset projections: {sorted(unknown_ovr)}.")

    resolved_valences: dict[str, float] = {}
    for sym, sh in shells_by_sym.items():
        if sym in ovr_map:
            resolved_valences[sym] = ovr_map[sym]
        elif sym in group_valences:
            resolved_valences[sym] = group_valences[sym]
        elif sym in DEFAULT_WANNIER_VALENCE_BY_SYMBOL:
            resolved_valences[sym] = DEFAULT_WANNIER_VALENCE_BY_SYMBOL[sym]
        elif sym == "Ca" and sh == (0, 1, 2):
            resolved_valences[sym] = _HYD81_VALENCE["Ca"]
        elif sym == "La" and sh in ((0, 1, 2, 3), (0, 1, 2)):
            resolved_valences[sym] = _HYD81_VALENCE["La"]
        else:
            raise MissingWannierValenceError(
                f"Dataset includes element '{sym}' (shells={sh}) whose active Wannier electron count "
                "depends on POTCAR semi-core `exclude_bands`. Supply `--valence "
                f"{sym}=<count>` or store `'valence_electrons'` in `group_validation.json`."
            )

    spec = WannierBasisSpec(
        shells_by_sym,
        valence_electrons_by_symbol=resolved_valences,
        fermi_aligned=bool(fermi_aligned),
    )
    return spec, shells_by_sym.get("La", la_shells)


@dataclass
class _Source:
    sample_id: str
    split: str
    group: str
    family: str
    cfg: str
    ref_id: str
    atoms: Atoms
    npz: Path
    num_wann: int
    projections: list[str] | None
    has_hr: bool
    legacy: bool
    nelect: float | None


def _geometry_digests(atoms: Atoms) -> tuple[str, str]:
    """Frozen features require exact order and positions. Split checks also ignore image and site order."""
    raw = hashlib.sha256(atoms.numbers.tobytes() + atoms.cell.array.tobytes()
                         + atoms.positions.tobytes()).hexdigest()
    # Quantize before the final modulo so 0.999999999999 and 0 compare equal.
    scale = 10**8
    cell = np.rint(atoms.cell.array * scale).astype(np.int64)
    frac = np.rint(atoms.get_scaled_positions() * scale).astype(np.int64) % scale
    sites = np.column_stack((atoms.numbers, frac))
    sites = sites[np.lexsort(sites.T[::-1])]
    periodic = hashlib.sha256(cell.tobytes() + sites.tobytes()).hexdigest()
    return raw, periodic


def _paths(paths):
    if isinstance(paths, (str, Path)):
        return [Path(paths)]
    return [Path(p) for p in paths or ()]


def _read_source(rec, base: Path, *, has_hr: bool, legacy_group=None) -> _Source:
    """Read small headers first, so references and leaks are checked before computing features."""
    sid = rec.get("sample_id", rec.get("id"))
    split = rec.get("split")
    ref_id = rec.get("ref_id")
    if ref_id is None:
        ref_id = ""
    if not isinstance(sid, str) or not sid.strip() or rec.get("id", sid) != sid:
        raise ValueError(f"Missing or inconsistent sample ID {sid!r}.")
    if split not in ("train", "val", "test"):
        raise ValueError(f"{sid}: invalid split {split!r}.")
    if not isinstance(ref_id, str) or (ref_id and not has_hr):
        raise ValueError(f"{sid}: invalid ref_id.")
    cfg = rec.get("cfg", "ref" if has_hr and not ref_id else ("perturbed" if has_hr else "band"))
    if has_hr and (cfg in ("ref", "nscf")) == bool(ref_id):
        raise ValueError(f"{sid}: inconsistent cfg and ref_id.")
    group = legacy_group or ref_id or sid
    path = base / rec["wannier_npz" if has_hr else "band_npz"]
    with np.load(path, allow_pickle=False) as data:
        metadata = dict(sample_id=sid, split=split, ref_id=ref_id)
        for key in ("num_wann", "n_semicore_bands", "poscar_sha256", "cfg", "family"):
            if key in rec and rec[key] is not None:
                metadata[key] = rec[key]
        for name, value in metadata.items():
            if name in data and data[name].item() != value:
                raise ValueError(f"{sid}: inconsistent {name} between NPZ and dataset record.")
        nw = data["num_wann"].item() if "num_wann" in data else rec.get("num_wann")
        if type(nw) is not int or nw < 1:
            raise ValueError(f"{sid}: invalid num_wann.")
        ncore = data["n_semicore_bands"].item() if "n_semicore_bands" in data else 0
        if type(ncore) is not int or ncore < 0:
            raise ValueError(f"{sid}: invalid n_semicore_bands.")
        nelect = float(data["nelect_wannier"]) if "nelect_wannier" in data else rec.get("nelect_wannier")
        if nelect is not None and (not 0 < nelect < 2 * nw or not math.isclose(
                nelect, rec.get("nelect_wannier", nelect), abs_tol=1e-6)):
            raise ValueError(f"{sid}: invalid or inconsistent nelect_wannier.")
        projections = rec.get("projections")
        if has_hr and "projections" in data:
            if projections is not None and data["projections"].tolist() != projections:
                raise ValueError(f"{sid}: inconsistent projections between NPZ and dataset record.")
            projections = data["projections"].tolist()

        poscar = base / rec["poscar"] if has_hr and rec.get("poscar") else None
        if poscar is not None and poscar.is_file():
            signature = data["poscar_sha256"].item() if "poscar_sha256" in data else rec.get("poscar_sha256")
            if signature and hashlib.sha256(poscar.read_bytes()).hexdigest() != signature:
                raise ValueError(f"{sid}: POSCAR no longer matches exported Wannier targets.")
            atoms = ase_read(poscar, format="vasp")
            if not signature and not legacy_group:
                if not all(k in data for k in ("numbers", "cell", "positions")) or not (
                    np.array_equal(data["numbers"], atoms.numbers)
                    and np.allclose(data["cell"], atoms.cell.array, atol=1e-8, rtol=0)
                    and np.allclose(data["positions"], atoms.positions, atol=1e-8, rtol=0)
                ):
                    raise ValueError(f"{sid}: cannot verify POSCAR against exported Wannier targets.")
        else:
            key = "positions" if has_hr else "scaled_positions"
            if not all(k in data for k in ("numbers", "cell", key)):
                raise ValueError(f"{sid}: missing POSCAR and embedded geometry.")
            numbers, cell, coords = data["numbers"], data["cell"], data[key]
            if (numbers.ndim != 1 or numbers.dtype.kind not in "iu" or cell.shape != (3, 3)
                    or np.any((numbers < 1) | (numbers >= 100)) or coords.shape != (len(numbers), 3)
                    or coords.dtype.kind not in "iuf" or cell.dtype.kind not in "iuf"):
                raise ValueError(f"{sid}: invalid embedded geometry.")
            atoms = Atoms(numbers=numbers, cell=cell, pbc=True, **{key: coords})
    if (not len(atoms) or not np.isfinite(atoms.positions).all()
            or not np.isfinite(atoms.cell.array).all() or np.linalg.matrix_rank(atoms.cell.array) != 3):
        raise ValueError(f"{sid}: invalid geometry.")
    family = rec.get("family") or rec.get("formula") or rec.get("category") or group
    return _Source(sid, split, group, family, cfg, ref_id, atoms, path, nw, projections,
                   has_hr, legacy_group is not None, nelect)


def _dataset_sources(root, hr_paths, band_paths, *, dedup_band_against_hr: bool = False):
    reports = _group_reports(root) if root is not None else {}
    hr_sources = []
    for grp, report in reports.items():
        for rec in report["records"]:
            row = dict(rec, family=report["family"], num_wann=report["num_wann"],
                       projections=report.get("projections"))
            hr_sources.append(_read_source(row, Path("."), has_hr=True, legacy_group=grp))
    for path in hr_paths:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError(f"{path}: expected a JSON array of Wannier records.")
        for row in rows:
            src = _read_source(row, path.parent, has_hr=True)
            hr_sources.append(src)
            # Retain per-record declarations for cross-manifest shell and valence checks.
            if src.sample_id in reports:
                raise ValueError(f"Duplicate group or sample ID {src.sample_id!r}.")
            reports[src.sample_id] = dict(
                manifest=True, family=src.family, projections=src.projections,
                num_wann=src.num_wann, valence_electrons=row.get("valence_electrons"),
                records=[row],
            )

    band_sources = []
    for path in band_paths:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError(f"{path}: expected a JSON array of Wannier records.")
        for row in rows:
            band_sources.append(_read_source(row, path.parent, has_hr=False))

    by_id, geometry_splits = {}, {}
    sources = []
    for src in hr_sources:
        if src.sample_id in by_id:
            raise ValueError(f"Duplicate sample ID {src.sample_id!r}.")
        by_id[src.sample_id] = src
        for digest in _geometry_digests(src.atoms):
            if geometry_splits.setdefault(digest, src.split) != src.split:
                raise ValueError(f"{src.sample_id}: duplicate crystal geometry across data splits.")
        sources.append(src)

    hr_digests = set(geometry_splits)
    dropped_bands = 0
    for src in band_sources:
        if src.sample_id in by_id:
            raise ValueError(f"Duplicate sample ID {src.sample_id!r}.")
        digests = _geometry_digests(src.atoms)
        if dedup_band_against_hr and any(
            d in hr_digests and geometry_splits[d] != src.split for d in digests
        ):
            dropped_bands += 1
            continue
        by_id[src.sample_id] = src
        for digest in digests:
            if geometry_splits.setdefault(digest, src.split) != src.split:
                raise ValueError(f"{src.sample_id}: duplicate crystal geometry across data splits.")
        sources.append(src)
    if dropped_bands:
        print(
            f"Dropped {dropped_bands} Tier-1 band-only sample(s) colliding across splits with Tier-2 HR geometries.",
            flush=True,
        )
    if not sources:
        raise ValueError("Empty Wannier dataset.")
    # Keep each full reference Hamiltonian in memory only for the duration of its own family.
    groups = {s.sample_id: [s] for s in sources if not s.ref_id}
    for s in sources:
        if not s.ref_id:
            continue
        ref = by_id.get(s.ref_id)
        if (not ref or not ref.has_hr or ref.ref_id or ref.cfg != "ref"
                or ref.split not in ("train", s.split)):
            raise ValueError(f"{s.sample_id}: invalid or leaking ref_id {s.ref_id!r} in {s.split}.")
        if not np.array_equal(s.atoms.numbers, ref.atoms.numbers):
            raise ValueError(f"{s.sample_id}: paired orbital order differs from reference.")
        if not s.legacy:
            # Stage 5 wraps every POSCAR independently, even at a displacement across s=0.
            frac = s.atoms.get_scaled_positions(wrap=False)
            shift = np.rint(frac - ref.atoms.get_scaled_positions(wrap=False))
            s.atoms.positions -= shift @ s.atoms.cell.array
        groups[s.ref_id].append(s)
    return groups, reports


def _resolve_basis(groups, reports, hr_paths, band_paths, basis_spec, valence_override, align_fermi):
    symbols = {sym for group in groups.values() for s in group for sym in s.atoms.get_chemical_symbols()}
    if basis_spec == "auto":
        fallback = None
        if hr_paths or band_paths:
            fallback = UNIFIED_WANNIER_SPECS.copy()
            sibling_specs = {}
            for parent in {path.parent for path in band_paths + hr_paths}:
                path = parent / "unified_wannier_basis_spec.json"
                if not path.is_file():
                    continue
                spec = WannierBasisSpec.from_json(path)
                for sym in symbols.intersection(spec.shells_by_symbol):
                    val = (spec.valence_electrons_by_symbol or {}).get(sym)
                    if val is None:
                        if sym not in fallback:
                            raise MissingWannierValenceError(f"{path}: missing active valence for {sym}.")
                        val = fallback[sym][1]
                    pair = spec.shells_by_symbol[sym], val
                    if sibling_specs.setdefault(sym, pair) != pair:
                        raise ValueError(f"Conflicting sibling basis specifications for {sym}.")
            fallback.update(sibling_specs)
        return _infer_dataset_basis_spec(reports, valence_override, align_fermi,
                                         fallback=fallback, present_symbols=symbols)

    if basis_spec == "unified":
        spec = WannierBasisSpec.unified_multidomain(symbols=symbols, fermi_aligned=align_fermi)
    else:
        spec = WannierBasisSpec.from_json(basis_spec, fermi_aligned=align_fermi)
    valences = dict(spec.valence_electrons_by_symbol or {})
    if valence_override is not None:
        valences.update(parse_valence_spec(valence_override))
    spec = WannierBasisSpec(spec.shells_by_symbol, valences or None, fermi_aligned=align_fermi)
    return spec, spec.shells_by_symbol.get("La", (0, 1, 2, 3))


def _grid_bands(hr, r, deg, kpts, dev=None):
    """Bound temporary Bloch matrices for dense validation grids and double-precision HR audits."""
    tensor = hr if torch.is_tensor(hr) else torch.as_tensor(hr, device=dev, dtype=torch.float64)
    batch = max(1, 2_000_000 // (len(r) + tensor.shape[1] ** 2))
    if len(kpts) <= batch:
        return bloch_eigvalsh_fast(tensor, r, deg, kpts)
    return torch.cat([bloch_eigvalsh_fast(tensor, r, deg, kpts[i:i + batch])
                      for i in range(0, len(kpts), batch)])


def load_and_cache_wannier_dataset(
    model: PxDEPCModel,
    wannier_root: Path | None = None,
    tb_cutoff: float = 6.2,
    cache_file: Path | None = None,
    align_fermi: bool = False,
    valence_override: dict[str, float] | str | None = None,
    *,
    hr_manifest: list[Path] | None = None,
    band_manifest: list[Path] | None = None,
    basis_spec: str | Path = "auto",
    dedup_band_against_hr: bool = False,
) -> tuple[list[CachedWannierSample], dict[str, dict], tuple[int, ...]]:
    """Load both tiers while retaining the legacy (samples, reports, La shells) return value."""
    samples, reports, la_shells, _ = _load_dataset(
        model, wannier_root, tb_cutoff, cache_file, align_fermi, valence_override,
        hr_manifest, band_manifest, basis_spec, dedup_band_against_hr=dedup_band_against_hr,
    )
    return samples, reports, la_shells


@torch.no_grad()
def _load_dataset(model, wannier_root, tb_cutoff, cache_file, align_fermi, valence_override,
                  hr_manifest, band_manifest, basis_spec, *, dedup_band_against_hr: bool = False):
    model.eval()
    dev = model.dev
    if not np.isfinite(tb_cutoff) or tb_cutoff <= 0:
        raise ValueError("tb_cutoff must be positive and finite.")
    hr_paths, band_paths = _paths(hr_manifest), _paths(band_manifest)
    groups, group_reports = _dataset_sources(
        wannier_root, hr_paths, band_paths, dedup_band_against_hr=dedup_band_against_hr
    )
    canon_spec, la_shells = _resolve_basis(
        groups, group_reports, hr_paths, band_paths, basis_spec, valence_override, align_fermi
    )
    overrides = parse_valence_spec(valence_override) if valence_override is not None else {}
    dtype = next(model.bridge.parameters()).dtype
    key = _feature_key(model) if cache_file is not None else None
    entries = {}
    if cache_file is not None and cache_file.is_file():
        cached = torch.load(cache_file, map_location="cpu", weights_only=True)
        if (isinstance(cached, dict) and cached.get("format") == 2
                and cached.get("model") == key and isinstance(cached.get("entries"), dict)):
            entries = cached["entries"]

    samples: list[CachedWannierSample] = []
    for group in groups.values():
        ref = None
        for src in group:
            atoms, sid = src.atoms, src.sample_id
            if canon_spec.layout_for_z(atoms.numbers)[1] != src.num_wann:
                raise ValueError(f"{sid}: num_wann disagrees with basis.")
            nelect, _ = canon_spec.wannier_electrons_for_z(atoms.numbers)
            if (src.nelect is not None and abs(nelect - src.nelect) > 1e-6
                    and not overrides.keys() & set(atoms.get_chemical_symbols())):
                raise ValueError(f"{sid}: nelect_wannier disagrees with basis.")
            with np.load(src.npz, allow_pickle=False) as data:
                kpts, dft_eigs = data["k_points"], data["dft_eigs"]
                if kpts.dtype.kind not in "iuf" or dft_eigs.dtype.kind not in "iuf":
                    raise ValueError(f"{sid}: expected real bands and k points.")
                kpts = kpts.astype(np.float64, copy=False)
                dft_eigs = dft_eigs.astype(np.float64, copy=False)  # already stripped of semi-core bands
                if not src.has_hr and dft_eigs.ndim == 2 and dft_eigs.shape[1] > 1:
                    # VASP EIGENVAL 4-decimal rounding can invert near-degenerate levels by ~1 meV,
                    # whereas bloch_eigvalsh_fast returns strictly ascending eigenvalues at each k.
                    dft_eigs = np.sort(dft_eigs, axis=1)
                ef = float(data["fermi_eV"])
                window = np.asarray(data.get("froz_window_eV", []), dtype=np.float64).ravel()
                froz_max = float(window[1]) if window.size >= 2 else ef + 3.5
                if src.has_hr:
                    r_raw, deg_raw, hr_raw = data["r_vectors"], data["deg"], data["h_r"]
                    if np.iscomplexobj(hr_raw):
                        raise ValueError(f"{sid}: expected real H(R) labels.")
                    hr_raw = hr_raw.astype(np.float64, copy=False)
            if (not np.isfinite(ef) or not np.isfinite(dft_eigs).all() or dft_eigs.ndim != 2
                    or not dft_eigs.size or kpts.shape != (len(dft_eigs), 3)
                    or not np.isfinite(kpts).all() or not np.isfinite(froz_max)):
                raise ValueError(f"{sid}: invalid Wannier bands, k points or Fermi energy.")

            r_vecs, _ = enumerate_lattice_r_vectors(
                atoms.cell.array, tb_cutoff + (0.45 if src.has_hr else 0.0), atoms.positions
            )
            pos_t = torch.as_tensor(atoms.positions, dtype=dtype, device=dev)
            cell_t = torch.as_tensor(atoms.cell.array, dtype=dtype, device=dev)
            if ref is not None:
                r_vecs = np.unique(np.concatenate([ref.r_vectors, r_vecs]), axis=0)
            r0_idx = int(np.flatnonzero((r_vecs == 0).all(axis=1))[0])
            h_r_t = w90 = active = significant = None
            ref_target = ref_sig = ref_w90 = None

            if src.has_hr:
                r_full, deg_full, hr_full = canonicalize_vasp_hr_to_poscar(
                    atoms, canon_spec, r_raw, deg_raw, hr_raw, projections=src.projections
                )
                # Compare all eigenvalues in float64 before aligning and narrowing to model precision.
                raw = _grid_bands(hr_raw, r_raw, deg_raw, kpts, dev)
                w90 = _grid_bands(hr_full, r_full, deg_full, kpts, dev)
                if not torch.allclose(raw, w90, atol=1e-8, rtol=0):
                    raise ValueError(f"Canonicalization altered Bloch bands on {sid}.")
                if align_fermi:
                    hr_full = shift_hr_onsite_energy(r_full, hr_full, -ef, deg=deg_full)
                    w90 -= ef
                w90 = w90.to(dtype)
                hr_canon = _gather_hr(r_full, hr_full, r_vecs)
                h_r_t = torch.as_tensor(hr_canon, dtype=dtype, device=dev)
                active, significant = _shell_masks(h_r_t, r_vecs, pos_t, cell_t, tb_cutoff, r0_idx)
                if ref is None:
                    ref_r, ref_hr, ref_deg = r_full, hr_full, deg_full
                else:
                    if not np.array_equal(kpts, ref.k_points):
                        if src.legacy:
                            raise ValueError(f"{sid}: paired k grid differs from reference.")
                        # A Stage 5 strain can change the generated mesh. Interpolate the full
                        # reference H(R) on the perturbed grid before forming Delta E_nk.
                        ref_w90 = _grid_bands(ref_hr, ref_r, ref_deg, kpts, dev).to(dtype)
                    aligned_ref = _gather_hr(ref_r, ref_hr, r_vecs)
                    ref_target = torch.as_tensor(aligned_ref, dtype=dtype, device=dev)
                    _, ref_sig = _shell_masks(ref_target, r_vecs, ref.pos, ref.cell, tb_cutoff, r0_idx)
                    max_dhr = float(np.max(np.abs(hr_canon - aligned_ref)))
                    corr = None
                    if np.std(aligned_ref) > 0 and np.std(hr_canon) > 0:
                        corr = float(np.corrcoef(aligned_ref.ravel(), hr_canon.ravel())[0, 1])
                        for gc in group_reports.get(src.group, {}).get("gauge_continuity", []):
                            if gc["id"] == sid:
                                gc["pearson_corr_canonical"] = round(corr, 6)
                    if not src.legacy and (max_dhr > 3.5 or (corr is not None and corr < 0.95)):
                        raise ValueError(
                            f"{sid}: poisoned phonon-pair H(R) jump vs {ref.sample_id} "
                            f"(pearson_corr={corr}, max_abs_delta_hr={max_dhr:.4f} eV)."
                        )
            if align_fermi:
                dft_eigs -= ef
                froz_max -= ef
                ef = 0.0

            geometry, _ = _geometry_digests(atoms)
            h_1, s_1 = _frozen_features(model, atoms, entries, sid, geometry, dtype)
            sample = CachedWannierSample(
                sample_id=sid, group=src.group, family=src.family, cfg_name=src.cfg,
                split=src.split, ref_id=src.ref_id, atoms=atoms, fermi_eV=ef, h_1=h_1, s_1=s_1,
                z=torch.as_tensor(atoms.numbers, dtype=torch.long, device=dev), pos=pos_t, cell=cell_t,
                r_vectors=r_vecs, r0_idx=r0_idx, active_r_mask=active, sig_elem_mask=significant,
                deg=np.ones(len(r_vecs)), h_r_target=h_r_t, k_points=kpts, w90_grid_eigs=w90,
                dft_grid_eigs=dft_eigs, froz_max_eV=froz_max, ref_hr_target=ref_target,
                ref_sig_mask=ref_sig, has_hr=src.has_hr, ref_w90_grid_eigs=ref_w90,
                manifest_hr=src.has_hr and not src.legacy,
            )
            samples.append(sample)
            if not src.ref_id:
                ref = sample

    if cache_file is not None:
        cache_file.parent.mkdir(exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile(dir=cache_file.parent, delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            torch.save(dict(format=2, model=key, entries=entries), tmp_path)
            tmp_path.replace(cache_file)
        finally:
            tmp_path.unlink(missing_ok=True)
    return samples, group_reports, la_shells, canon_spec


@torch.no_grad()
def evaluate_wannier_predictions(
    whead,
    samples: list[CachedWannierSample],
    wannier_root: Path | None = None,
    align_fermi: bool = False,
    *,
    split: str = "val",
    include_paths: bool = True,
    dft_band_emax: float = 3.50,
) -> dict[str, Any]:
    if split not in ("val", "test"):
        raise ValueError(f"Expected val or test split, got {split!r}.")
    if align_fermi != whead.basis_spec.fermi_aligned:
        raise ValueError("Evaluation targets must use the checkpoint's Fermi alignment.")
    whead.eval()
    val_samples = [s for s in samples if s.split == split]
    if not val_samples:
        raise ValueError(f"Empty {split} split.")
    by_id = {s.sample_id: s for s in samples if s.split in ("train", split)}
    ref_ids = {s.ref_id for s in val_samples if s.ref_id}
    if not ref_ids.issubset(by_id):
        raise ValueError(f"Invalid reference in {split} split.")

    paths = {}
    if include_paths and wannier_root is not None:
        for s in by_id.values():
            if s.has_hr and s.cfg_name == "ref":
                path = wannier_root / "groups" / s.group / "ref_dft_path.npz"
                if path.is_file():
                    paths[s.sample_id] = path

    # Cache only the reference predictions that will actually be used.
    ref_pred: dict[str, dict[str, Any]] = {}
    for s in by_id.values():
        if s.has_hr and s.cfg_name == "ref" and (s.sample_id in paths or s.sample_id in ref_ids):
            if s.r_plan is None:
                s.r_plan = whead.prepare_r_plan(s.r_vectors, s.pos, s.cell)
            hr_p = whead(s.h_1, s.s_1, s.z, s.pos, s.cell, s.r_vectors, r_plan=s.r_plan)
            eigs_p = _grid_bands(hr_p, s.r_vectors, s.deg, s.k_points)
            ref_pred[s.sample_id] = dict(hr=hr_p, eigs=eigs_p)

    hr_all_maes, hr_cut_maes, r0_maes, dhr_cut_maes = [], [], [], []
    band_w90_near_maes, band_dft_near_maes, band_dft_auto_ef_maes, dband_near_maes, auto_ef_maes = (
        [], [], [], [], []
    )
    by_family: dict[str, dict[str, list[float]]] = {}

    for s in val_samples:
        fam_b = by_family.setdefault(s.family, {})
        if s.r_plan is None:
            s.r_plan = whead.prepare_r_plan(s.r_vectors, s.pos, s.cell)
        hr_p = whead(s.h_1, s.s_1, s.z, s.pos, s.cell, s.r_vectors, r_plan=s.r_plan)

        if s.has_hr:
            err_all = 1000.0 * float((hr_p - s.h_r_target).abs().mean().item())
            err_cut = 1000.0 * float((hr_p[s.active_r_mask] - s.h_r_target[s.active_r_mask]).abs().mean().item())
            err_r0 = 1000.0 * float((hr_p[s.r0_idx] - s.h_r_target[s.r0_idx]).abs().mean().item())
            hr_all_maes.append(err_all)
            hr_cut_maes.append(err_cut)
            r0_maes.append(err_r0)
            fam_b.setdefault("hr_active_mae_meV", []).append(err_cut)
            fam_b.setdefault("onsite_r0_mae_meV", []).append(err_r0)

        eigs_p = _grid_bands(hr_p, s.r_vectors, s.deg, s.k_points)
        e_np = eigs_p.detach().cpu().numpy()
        ne_s, _ = whead.basis_spec.wannier_electrons_for_z(s.atoms.numbers)
        filling_eigs = e_np
        if not s.has_hr:
            # Stage 4 supplies paths through high-symmetry points. Filling
            # requires integration over the Brillouin zone on a uniform grid
            # matched to the 0.20 eV Methfessel-Paxton smearing width.
            mesh = auto_epw_k_mesh(s.atoms, target_dk=0.28, max_k=12)
            grid = np.indices(mesh, dtype=np.float64).reshape(3, -1).T / mesh
            filling_eigs = _grid_bands(hr_p, s.r_vectors, s.deg, grid)
        ef_auto = solve_fermi_level(
            filling_eigs, nelect_wannier=ne_s, smearing_eV=0.20, scheme="methfessel-paxton"
        )["fermi_eV"]
        ef_err = 1000.0 * abs(float(ef_auto) - float(s.fermi_eV))
        auto_ef_maes.append(ef_err)
        fam_b.setdefault("auto_fermi_mae_meV", []).append(ef_err)

        near_mask = None
        if s.has_hr:
            w_np = s.w90_grid_eigs.detach().cpu().numpy()
            # Near-EF mask [-4.0, +2.5] eV wrt W90 reference bands
            near_mask = (w_np >= (s.fermi_eV - 4.0)) & (w_np <= (s.fermi_eV + 2.5))
            if near_mask.any():
                b_w90 = 1000.0 * float(np.mean(np.abs(e_np[near_mask] - w_np[near_mask])))
                band_w90_near_maes.append(b_w90)
                fam_b.setdefault("band_vs_w90_near_EF_mae_meV", []).append(b_w90)
            elif not s.manifest_hr:
                raise ValueError(f"{s.sample_id}: no Wannier states in comparison window.")

        dft, upper = s.dft_grid_eigs, 2.5
        has_dft_in_win = True
        if s.manifest_hr:
            # Stage 5 can have more continuum levels than orbitals above the frozen subspace,
            # or wide-gap negative controls / narrow spectra with no frozen states in [-4.0, upper].
            upper = min(upper, s.froz_max_eV - s.fermi_eV)
            in_win = (dft >= s.fermi_eV - 4.0) & (dft <= s.fermi_eV + upper)
            has_dft_in_win = (
                upper >= -4.0
                and bool(np.any(in_win))
                and int(np.max(np.sum(in_win, axis=1))) <= e_np.shape[1]
            )
        elif not s.has_hr:
            dft = dft[:, :e_np.shape[1]]
            upper = min(upper, dft_band_emax)
            has_dft_in_win = upper >= -4.0 and bool(
                np.any((dft >= s.fermi_eV - 4.0) & (dft <= s.fermi_eV + upper))
            )
        if has_dft_in_win:
            m_dft = injective_window_metrics_np(dft, e_np, s.fermi_eV, -4.0, upper)
            band_dft_near_maes.append(float(m_dft["mae_meV"]))
            fam_b.setdefault("band_vs_dft_near_EF_mae_meV", []).append(float(m_dft["mae_meV"]))

            # Self-consistent Fermi-aligned comparison `(E_pred - E_F_auto)` vs `(E_DFT - E_F_DFT)`
            m_dft_auto = injective_window_metrics_np(
                dft - float(s.fermi_eV), e_np - float(ef_auto), 0.0, -4.0, upper
            )
            band_dft_auto_ef_maes.append(float(m_dft_auto["mae_meV"]))
            fam_b.setdefault("band_vs_dft_auto_fermi_near_EF_mae_meV", []).append(float(m_dft_auto["mae_meV"]))

        if s.has_hr and s.ref_id:
            rs = by_id[s.ref_id]
            rp = ref_pred[s.ref_id]
            hr_ref = rp["hr"] if np.array_equal(rs.r_vectors, s.r_vectors) else whead(
                rs.h_1, rs.s_1, rs.z, rs.pos, rs.cell, s.r_vectors
            )
            dhr_p = hr_p[s.active_r_mask] - hr_ref[s.active_r_mask]
            dhr_t = s.h_r_target[s.active_r_mask] - s.ref_hr_target[s.active_r_mask]
            dhr_err = 1000.0 * float((dhr_p - dhr_t).abs().mean().item())
            dhr_cut_maes.append(dhr_err)
            fam_b.setdefault("delta_hr_active_mae_meV", []).append(dhr_err)

            if near_mask is not None and near_mask.any():
                pred_ref, true_ref = rp["eigs"], rs.w90_grid_eigs
                if s.ref_w90_grid_eigs is not None:
                    pred_ref = _grid_bands(hr_ref, s.r_vectors, s.deg, s.k_points)
                    true_ref = s.ref_w90_grid_eigs
                de_p = e_np - pred_ref.cpu().numpy()
                de_t = w_np - true_ref.cpu().numpy()
                db_err = 1000.0 * float(np.mean(np.abs(de_p[near_mask] - de_t[near_mask])))
                dband_near_maes.append(db_err)
                fam_b.setdefault("delta_band_near_EF_mae_meV", []).append(db_err)

    # Legacy independent high-symmetry reference paths, when present.
    path_evals = {}
    for sid, path in paths.items():
        s = by_id[sid]
        with np.load(path) as p_npz:
            k_path = p_npz["k_path"].astype(np.float64)
            dft_path = p_npz["dft_path_eigs"].astype(np.float64)
            ef_p = float(p_npz["fermi_eV"])
        if align_fermi:
            dft_path = dft_path - ef_p
            ef_p = 0.0
        hr_p = ref_pred[s.sample_id]["hr"]
        pred_path = _grid_bands(hr_p, s.r_vectors, s.deg, k_path)
        path_evals[s.group] = injective_window_metrics_np(
            dft_path, pred_path.detach().cpu().numpy(), ef_p, -4.0, 2.5
        )

    fam_summary = {
        fk: {mk: round(float(np.mean(mv)), 3) for mk, mv in md.items()}
        for fk, md in by_family.items()
    }

    def avg(values):
        return round(float(np.mean(values)), 3) if values else None

    return dict(
        **{f"n_{split}_structures": len(val_samples),
           f"n_{split}_hr_structures": len(hr_all_maes),
           f"n_{split}_band_only_structures": len(val_samples) - len(hr_all_maes)},
        hr_all_shells_mae_meV=avg(hr_all_maes),
        hr_active_cutoff_mae_meV=avg(hr_cut_maes),
        onsite_r0_mae_meV=avg(r0_maes),
        delta_hr_active_mae_meV=avg(dhr_cut_maes),
        band_vs_w90_near_EF_mae_meV=avg(band_w90_near_maes),
        band_vs_dft_near_EF_mae_meV=avg(band_dft_near_maes),
        band_vs_dft_auto_fermi_near_EF_mae_meV=avg(band_dft_auto_ef_maes),
        delta_band_near_EF_mae_meV=avg(dband_near_maes),
        auto_fermi_mae_meV=avg(auto_ef_maes),
        by_family=fam_summary,
        independent_151pt_dft_paths=path_evals,
    )


def _transport_value(value, fmt):
    return format(value, fmt) if value is not None else "undefined"


def _round_transport(value, digits):
    return round(value, digits) if value is not None else None


def _fermi_filling_and_ceiling_loss(
    eigs_sub: torch.Tensor,
    ref_sub: torch.Tensor,
    ef: float,
    emax_rel: float,
    n_atoms: int,
    *,
    filling_weight: float = 6.0,
    ceiling_weight: float = 4.0,
) -> torch.Tensor:
    """Enforce per-k Fermi-Dirac electron-filling conservation at E=E_F across ALL
    predicted Wannier bands and prevent high-energy conduction states (> E_F + emax_rel)
    from collapsing downward into the active Fermi/EPC window.
    """
    extra = 0.0 * eigs_sub.sum()
    common = min(eigs_sub.shape[1], ref_sub.shape[1])
    if common >= 1 and ceiling_weight > 0.0:
        pred_c = eigs_sub[:, :common]
        ref_c = ref_sub[:, :common]
        above_mask = (ref_c - ef) > emax_rel
        if bool(above_mask.any()):
            floor_e = ef + emax_rel
            pen = F.relu(floor_e - pred_c[above_mask])
            extra = extra + ceiling_weight * F.smooth_l1_loss(
                pen, torch.zeros_like(pen), beta=0.02, reduction="mean"
            )

    if filling_weight > 0.0 and ref_sub.shape[1] >= 1:
        # Only enforce exact Fermi-Dirac count at k-points where reference bands extend
        # at least 0.85 eV above E_F so no occupied / near-E_F tail states are missing in ref_sub.
        valid_k = ref_sub[:, -1] >= (ef + 0.85)
        if bool(valid_k.any()):
            e_p = eigs_sub[valid_k]
            e_r = ref_sub[valid_k]
            inv_nat = 1.0 / max(1, int(n_atoms))
            l_fill = 0.0 * eigs_sub.sum()
            for sig in (0.15, 0.30):
                occ_p = 2.0 * torch.sigmoid((ef - e_p) / sig).sum(dim=-1) * inv_nat
                occ_r = 2.0 * torch.sigmoid((ef - e_r) / sig).sum(dim=-1) * inv_nat
                l_fill = l_fill + 0.5 * F.smooth_l1_loss(occ_p, occ_r, beta=0.01, reduction="mean")
            extra = extra + filling_weight * l_fill
    return extra


def _dft_band_loss(
    hr_pred: torch.Tensor, eigs_sub: torch.Tensor, dft_sub: torch.Tensor, ef: float, *,
    align_fermi: bool = True, emin: float = -14.0, emax: float = 3.50, taper: float = 0.50,
    n_atoms: int = 1, filling_weight: float = 6.0, ceiling_weight: float = 4.0,
) -> torch.Tensor:
    """Tier 1 compares like-index active bands plus Fermi-filling conservation & ceiling barrier."""
    common = min(eigs_sub.shape[1], dft_sub.shape[1])
    if common < 1:
        raise ValueError("Band loss requires at least one common active band.")
    pred = eigs_sub[:, :common]
    dft = dft_sub[:, :common]
    rel = dft - ef
    distance = torch.maximum(emin - rel, rel - emax).clamp_min(0.0)
    if taper > 0:
        gate = torch.where(
            distance >= taper, 0.0, 0.5 * (1.0 + torch.cos(math.pi * distance / taper))
        )
    else:
        gate = (distance == 0).to(rel.dtype)
    weights = gate * (1.0 + 6.0 * torch.exp(-0.5 * (rel / 2.0).square()))
    total = weights.sum()
    if total <= 1e-12:
        base = 0.0 * hr_pred.sum()
    else:
        pred_aligned = pred
        if not align_fermi:
            delta_0 = ((weights * (pred - dft)).sum() / total).detach()
            pred_aligned = pred - delta_0
        base = (weights * F.smooth_l1_loss(pred_aligned, dft, beta=0.015, reduction="none")).sum() / total
    if align_fermi:
        base = base + _fermi_filling_and_ceiling_loss(
            eigs_sub, dft_sub, ef, emax, n_atoms,
            filling_weight=filling_weight, ceiling_weight=ceiling_weight,
        )
    return base


def _epoch_samples(train_hr, train_band, rng, *, max_bands_per_epoch=0, max_band_to_hr_ratio=4.0):
    """Shuffle each tier and distribute the selected bands evenly between gauge anchors."""
    bands = [train_band[i] for i in rng.permutation(len(train_band))]
    if max_bands_per_epoch:
        bands = bands[:max_bands_per_epoch]
    if not train_hr:
        return bands
    count = max(len(train_hr), math.ceil(len(bands) / max_band_to_hr_ratio))
    anchors = []
    while len(anchors) < count:
        anchors.extend(train_hr[i] for i in rng.permutation(len(train_hr)))
    order = []
    for i, anchor in enumerate(anchors[:count]):
        order.append(anchor)
        order.extend(bands[i * len(bands) // count:(i + 1) * len(bands) // count])
    return order


def _training_loss(whead, s, train_by_id, rng, args):
    hr_pred = whead(s.h_1, s.s_1, s.z, s.pos, s.cell, s.r_vectors, r_plan=s.r_plan)
    nk = len(s.k_points)
    k_sel = rng.choice(nk, size=min(args.k_batch, nk), replace=False)
    if s.has_hr and 0 not in k_sel:
        k_sel[0] = 0
    k_sub = s.k_points[k_sel]
    eigs_sub = bloch_eigvalsh_fast(hr_pred, s.r_vectors, s.deg, k_sub)
    if not s.has_hr:
        dft_sub = torch.as_tensor(s.dft_grid_eigs[k_sel], device=eigs_sub.device, dtype=eigs_sub.dtype)
        return args.dft_band_weight * _dft_band_loss(
            hr_pred, eigs_sub, dft_sub, s.fermi_eV, align_fermi=args.align_fermi,
            emin=args.dft_band_emin, emax=args.dft_band_emax, taper=args.dft_band_taper,
            n_atoms=len(s.atoms),
            filling_weight=args.filling_loss_weight,
            ceiling_weight=args.ceiling_loss_weight,
        )

    # (a) Nonzero-element focused + full active-shell real-space Hamiltonian loss
    l_hr_sig = F.l1_loss(hr_pred[s.sig_elem_mask], s.h_r_target[s.sig_elem_mask])
    l_hr_act = F.l1_loss(hr_pred[s.active_r_mask], s.h_r_target[s.active_r_mask])
    l_hr_r0 = F.l1_loss(hr_pred[s.r0_idx], s.h_r_target[s.r0_idx])
    loss = 12.0 * l_hr_sig + 8.0 * l_hr_act + 6.0 * l_hr_r0

    # (b) Same-parameter bidirectional paired phonon / SSCHA deformation potential Delta H(R) loss
    hr_ref_cur = None
    rs = None
    if s.ref_id:
        rs = train_by_id[s.ref_id]
        hr_ref_cur = whead(
            rs.h_1, rs.s_1, rs.z, rs.pos, rs.cell, s.r_vectors, r_plan=s.ref_r_plan
        )
        pair_sig = s.sig_elem_mask | s.ref_sig_mask
        dh_pred = hr_pred[pair_sig] - hr_ref_cur[pair_sig]
        dh_true = s.h_r_target[pair_sig] - s.ref_hr_target[pair_sig]
        loss = loss + 25.0 * F.l1_loss(dh_pred, dh_true)

    # (c) Frozen-window-gated Bloch `eigvalsh` Fermi-surface band loss (suppresses unfrozen pseudo-bands!)
    target_eigs = s.w90_grid_eigs[k_sel].to(eigs_sub.dtype)
    above_froz = (target_eigs - s.froz_max_eV).clamp_min(0.0)
    froz_gate = 0.05 + 0.95 * torch.exp(-0.5 * above_froz.square())
    fermi_focus = 1.0 + 6.0 * torch.exp(-0.5 * ((target_eigs - s.fermi_eV) / 2.0).square())
    band_w = froz_gate * fermi_focus
    l_band = (
        band_w * F.smooth_l1_loss(eigs_sub, target_eigs, beta=0.015, reduction="none")
    ).sum() / band_w.sum().clamp_min(1.0)
    loss = loss + 8.0 * l_band
    if args.align_fermi:
        froz_rel = max(1.5, float(s.froz_max_eV - s.fermi_eV))
        loss = loss + 8.0 * _fermi_filling_and_ceiling_loss(
            eigs_sub, target_eigs, s.fermi_eV, froz_rel, len(s.atoms),
            filling_weight=args.filling_loss_weight,
            ceiling_weight=args.ceiling_loss_weight,
        )

    # (d) Same-parameter paired band-shift deformation potential loss Delta E_{nk}
    if hr_ref_cur is not None and rs is not None:
        eigs_ref_sub = bloch_eigvalsh_fast(hr_ref_cur, s.r_vectors, s.deg, k_sub)
        ref_grid = s.ref_w90_grid_eigs if s.ref_w90_grid_eigs is not None else rs.w90_grid_eigs
        ref_teigs = ref_grid[k_sel].to(eigs_sub.dtype)
        pair_above = torch.maximum(
            target_eigs - s.froz_max_eV, ref_teigs - rs.froz_max_eV
        ).clamp_min(0.0)
        pair_gate = 0.02 + 0.98 * torch.exp(-0.5 * (pair_above / 0.8).square())
        mid_eigs = 0.5 * (target_eigs + ref_teigs)
        pair_focus = 1.0 + 6.0 * torch.exp(-0.5 * ((mid_eigs - s.fermi_eV) / 2.0).square())
        pair_w = pair_gate * pair_focus
        l_dband = (
            pair_w
            * F.smooth_l1_loss(
                eigs_sub - eigs_ref_sub,
                target_eigs - ref_teigs,
                beta=0.005,
                reduction="none",
            )
        ).sum() / pair_w.sum().clamp_min(1.0)
        loss = loss + 12.0 * l_dband
    return loss


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--wannier-root", type=Path, help="Legacy Hyd81 groups directory parent")
    ap.add_argument("--hr-manifest", nargs="*", action="extend", type=Path, help="Tier 2 zero-iteration H(R) manifests")
    ap.add_argument("--band-manifest", nargs="*", action="extend", type=Path, help="Tier 1 active Bloch spectra manifests")
    ap.add_argument("--basis-spec", default="auto", help="auto, unified, or a basis JSON file")
    ap.add_argument("--ckpt-name", help="Checkpoint filename under --out-dir")
    ap.add_argument("--dft-band-emin", type=float, default=-14.0)
    ap.add_argument("--dft-band-emax", type=float, default=3.50)
    ap.add_argument("--dft-band-taper", type=float, default=0.50)
    ap.add_argument("--dft-band-weight", type=float, default=8.0)
    ap.add_argument("--filling-loss-weight", type=float, default=6.0, help="Per-k Fermi-Dirac electron-filling conservation weight")
    ap.add_argument("--ceiling-loss-weight", type=float, default=4.0, help="Upper-conduction ceiling barrier weight")
    ap.add_argument("--max-bands-per-epoch", type=int, default=0, help="Tier 1 sample cap (0 uses all)")
    ap.add_argument("--max-band-to-hr-ratio", type=float, default=4.0)
    ap.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Interleaved structures per optimizer step (default: 8 for multi-domain, 1 for Hyd81)",
    )
    ap.add_argument(
        "--dedup-band-against-hr",
        action="store_true",
        help="Drop Tier-1 band-only entries whose geometry collides across splits with Tier-2 HR entries",
    )
    ap.add_argument("--epc-ckpt", default="/path/to/hpc_home/running/PxD_EPC/runs/ablation_v1/PxD-ERC-Hyd81.pt")
    ap.add_argument("--eqv3", default="/path/to/hpc_home/running/eqv3_nep_v1/omat24_gradient.pt")
    ap.add_argument(
        "--eden-yaml",
        default="/path/to/hpc_home/running/PxD_EPC/repo/eden-readout.yaml",
    )
    ap.add_argument("--out-dir", default="/path/to/hpc_home/running/PxD_EPC/runs/wannier_epw_v1")
    ap.add_argument("--tb-cutoff", type=float)
    ap.add_argument("--n-rbf", type=int)
    ap.add_argument("--edge-hidden", type=int)
    ap.add_argument("--epochs", type=int, default=180)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--k-batch", type=int, default=48)
    ap.add_argument(
        "--align-fermi",
        action=argparse.BooleanOptionalAction, default=None,
        help="Shift training H(R=0) diagonal by -E_F so E_F = 0 eV across all compositions/pressures (default: True for new runs)",
    )
    ap.add_argument(
        "--local-context-only",
        action=argparse.BooleanOptionalAction, default=None,
        help="Use cutoff-local packing density & neighbor composition instead of cell det(cell)/N (vacuum-invariant for 2D/slabs/nanoconfinement)",
    )
    ap.add_argument(
        "--valence",
        default=None,
        help="Optional per-element active Wannier valence counts (e.g. 'Y=3,Mg=2,B=3,H=1') for multi-element datasets",
    )
    ap.add_argument(
        "--epw-targets",
        nargs="*",
        default=None,
        help="Optional sample IDs for post-training EPW T_c / sigma(T) benchmarks (defaults to equilibrium references)",
    )
    ap.add_argument(
        "--auto-fermi-epw",
        action="store_true",
        help="Determine E_F automatically via Wannier electron conservation during EPW benchmarks",
    )
    ap.add_argument("--eval-only", action="store_true", help="Evaluate the checkpoint under --out-dir")
    ap.add_argument("--skip-epw", action="store_true", help="Only run Wannier training and band validation.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    multidomain = args.hr_manifest is not None or args.band_manifest is not None
    if multidomain and not (args.hr_manifest or args.band_manifest or args.wannier_root):
        ap.error("Supply at least one manifest or a --wannier-root.")
    if not multidomain and args.wannier_root is None:
        args.wannier_root = Path("/path/to/hpc_home/running/PxD_EPC/hydride_wannier_v1")
    if args.ckpt_name is None:
        args.ckpt_name = "PxD-ERC-Wannier-MultiDomain.pt" if multidomain else "PxD-ERC-Wannier-Hyd81.pt"
    if not args.ckpt_name or Path(args.ckpt_name).name != args.ckpt_name or args.ckpt_name == "..":
        ap.error("--ckpt-name must be a filename under --out-dir.")
    if args.batch_size is None:
        args.batch_size = 8 if multidomain else 1
    if args.batch_size < 1:
        ap.error("--batch-size must be a positive integer.")
    if (not math.isfinite(args.max_band_to_hr_ratio) or args.max_band_to_hr_ratio <= 0
            or args.max_bands_per_epoch < 0):
        ap.error("--max-band-to-hr-ratio must be positive and --max-bands-per-epoch nonnegative.")
    if (not all(map(math.isfinite, (args.dft_band_emin, args.dft_band_emax, args.dft_band_taper,
                                    args.dft_band_weight))) or args.dft_band_emin >= args.dft_band_emax
            or args.dft_band_taper < 0 or args.dft_band_weight < 0):
        ap.error("Expected finite DFT window emin < emax and nonnegative taper and weight.")

    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wannier_root = args.wannier_root

    compact_ckpt = out_dir / args.ckpt_name
    source = compact_ckpt if args.eval_only else Path(args.epc_ckpt)
    if not source.is_file():
        raise FileNotFoundError(f"Missing {'evaluation' if args.eval_only else 'base'} checkpoint {source}")
    if not args.eval_only and (args.epochs < 1 or args.k_batch < 1 or not np.isfinite(args.lr) or args.lr <= 0):
        ap.error("--epochs, --k-batch and --lr must be positive and finite.")

    # Load once before caching. The evaluation checkpoint can differ from the base model.
    print(f"Loading {source} on {args.device}...", flush=True)
    model = PxDEPCModel.from_checkpoint(
        source, eqv3_checkpoint=args.eqv3, eden_yaml_path=args.eden_yaml, device=args.device,
    )
    model.requires_grad_(False).eval()
    if args.eval_only:
        whead = model.wannier_head
        if whead is None:
            raise ValueError(f"Evaluation checkpoint {source} lacks a Wannier head.")
        defaults = dict(
            tb_cutoff=whead.tb_cutoff,
            n_rbf=whead.n_rbf,
            edge_hidden=whead.edge_mlp[0].out_features,
            align_fermi=whead.basis_spec.fermi_aligned,
            local_context_only=whead.local_context_only,
        )
    else:
        defaults = dict(
            tb_cutoff=6.2,
            n_rbf=16,
            edge_hidden=128,
            align_fermi=True,
            local_context_only=multidomain,
        )
    for name, default in defaults.items():
        value = getattr(args, name)
        if value is None:
            setattr(args, name, default)
        elif args.eval_only and value != default:
            ap.error(f"--{name.replace('_', '-')}={value} conflicts with evaluation checkpoint ({default}).")

    # 2. Pre-cache frozen `(h_1, s_1)` across all Wannier structures
    samples, group_reports, la_shells, basis_spec = _load_dataset(
        model,
        wannier_root,
        tb_cutoff=args.tb_cutoff,
        cache_file=out_dir / "cached_h1_s1.pt",
        align_fermi=args.align_fermi,
        valence_override=args.valence,
        hr_manifest=args.hr_manifest, band_manifest=args.band_manifest, basis_spec=args.basis_spec,
        dedup_band_against_hr=args.dedup_band_against_hr,
    )
    train_samples = [s for s in samples if s.split == "train"]
    val_samples = [s for s in samples if s.split == "val"]
    test_samples = [s for s in samples if s.split == "test"]
    train_by_id = {s.sample_id: s for s in train_samples}
    if not args.eval_only and not train_by_id:
        raise ValueError("Training requires a nonempty train split.")
    print(
        f"Cached {len(samples)} Wannier structures (train={len(train_samples)}, val={len(val_samples)}, test={len(test_samples)}), "
        f"La shells={la_shells}, align_fermi={args.align_fermi} in {time.time() - t_start:.1f}s",
        flush=True,
    )

    train_hr = [s for s in train_samples if s.has_hr]
    train_band = [s for s in train_samples if not s.has_hr]
    if args.eval_only:
        saved = whead.basis_spec
        for symbol in {sym for s in samples for sym in s.atoms.get_chemical_symbols()}:
            if (saved.shells_by_symbol.get(symbol) != basis_spec.shells_by_symbol.get(symbol)
                    or (symbol in (saved.valence_electrons_by_symbol or {})
                        and saved.valence_electrons_by_symbol[symbol] != (basis_spec.valence_electrons_by_symbol or {}).get(symbol))):
                raise ValueError(f"Evaluation checkpoint has incompatible basis or valence for {symbol}.")
        val_merged = dict(saved.valence_electrons_by_symbol or {})
        for sym in saved.shells_by_symbol:
            if sym not in val_merged and sym in (basis_spec.valence_electrons_by_symbol or {}):
                val_merged[sym] = basis_spec.valence_electrons_by_symbol[sym]
        whead.basis_spec = basis_spec = WannierBasisSpec(
            saved.shells_by_symbol,
            val_merged if len(val_merged) == len(saved.shells_by_symbol) else saved.valence_electrons_by_symbol,
            fermi_aligned=saved.fermi_aligned,
        )
        n_params = sum(p.numel() for p in whead.parameters())
        train_wall_sec = 0.0
        history = []
    else:
        whead = model.attach_wannier_head(
            basis_spec=basis_spec,
            tb_cutoff=args.tb_cutoff,
            n_rbf=args.n_rbf,
            edge_hidden=args.edge_hidden,
            local_context_only=bool(args.local_context_only),
        )
        n_params = sum(p.numel() for p in whead.parameters() if p.requires_grad)
        print(
            f"Attached EquivariantWannierHead ({n_params:,} trainable parameters, "
            f"elements={list(basis_spec.shells_by_symbol)}, local_context_only={whead.local_context_only}).",
            flush=True,
        )

        # Initialize baseline `onsite_level` directly from training-split mean diagonal H(R=0) per (Z, ell)!
        with torch.no_grad():
            lvl_sums: dict[tuple[int, int], list[float]] = {}
            for s in train_hr:
                layout_s, _ = basis_spec.layout_for_z(s.z)
                diag_r0 = torch.diagonal(s.h_r_target[s.r0_idx]).detach().cpu().numpy()
                for sl in layout_s:
                    lvl_sums.setdefault((sl.z_num, sl.ell), []).append(
                        float(np.mean(diag_r0[sl.orb_start : sl.orb_end]))
                    )
            for (z_num, ell), vals in lvl_sums.items():
                whead.onsite_level.weight[z_num, ell] = float(np.mean(vals))
            if args.align_fermi and lvl_sums and train_band:
                # Break exact s=p=d=0 degeneracy at epoch 0 for elements present only in Tier-1 band data.
                shell_means = {
                    ell: float(np.mean([v for (_, l_i), vs in lvl_sums.items() if l_i == ell for v in vs]))
                    for ell in {l_i for (_, l_i) in lvl_sums}
                }
                for z_num, shells in basis_spec.shells_by_z.items():
                    for ell in shells:
                        if (z_num, ell) not in lvl_sums and ell in shell_means:
                            whead.onsite_level.weight[z_num, ell] = shell_means[ell]
            print(
                "Initialized training-mean onsite levels (eV):",
                {f"Z{zn}_l{el}": round(float(np.mean(vs)), 3) for (zn, el), vs in sorted(lvl_sums.items())},
                flush=True,
            )

        opt = torch.optim.AdamW(whead.parameters(), lr=args.lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=3e-5)
        rng = np.random.default_rng(2026)

        best_val_metric = float("inf")
        best_state = None
        history = []

        # Precompute device-resident lattice R-plans once across all training samples (zero CPU sync per step!)
        for s in train_samples:
            s.r_plan = whead.prepare_r_plan(s.r_vectors, s.pos, s.cell)
            if s.ref_id:
                rs_init = train_by_id[s.ref_id]
                s.ref_r_plan = whead.prepare_r_plan(s.r_vectors, rs_init.pos, rs_init.cell)

        t_train = time.time()
        for ep in range(1, args.epochs + 1):
            whead.train()
            order = _epoch_samples(
                train_hr, train_band, rng, max_bands_per_epoch=args.max_bands_per_epoch,
                max_band_to_hr_ratio=args.max_band_to_hr_ratio,
            )
            ep_loss = 0.0
            bsize = max(1, int(args.batch_size))

            for b_start in range(0, len(order), bsize):
                chunk = order[b_start : b_start + bsize]
                opt.zero_grad(set_to_none=True)
                inv_b = 1.0 / len(chunk)
                for s in chunk:
                    loss = _training_loss(whead, s, train_by_id, rng, args)
                    (loss * inv_b).backward()
                    ep_loss += float(loss.detach().cpu().item())
                torch.nn.utils.clip_grad_norm_(whead.parameters(), 2.0, error_if_nonfinite=True)
                opt.step()

            sched.step()
            ep_loss /= len(order)

            if not val_samples:
                history.append(dict(epoch=ep, train_loss=round(ep_loss, 5)))
                continue
            if ep == 1 or ep % 15 == 0 or ep == args.epochs:
                val_metrics = evaluate_wannier_predictions(
                    whead, train_samples + val_samples, wannier_root,
                    align_fermi=args.align_fermi, include_paths=False, dft_band_emax=args.dft_band_emax,
                )
                score = val_metrics["band_vs_dft_near_EF_mae_meV"]
                if score is None:  # All validation spectra are gapped outside the window.
                    score = val_metrics["auto_fermi_mae_meV"]
                score += 2.0 * (val_metrics["delta_band_near_EF_mae_meV"] or 0.0)
                score += 0.25 * (val_metrics["auto_fermi_mae_meV"] or 0.0)
                history.append(
                    dict(
                        epoch=ep,
                        train_loss=round(ep_loss, 5),
                        val_band_dft_mae_meV=val_metrics["band_vs_dft_near_EF_mae_meV"],
                        val_auto_fermi_mae_meV=val_metrics["auto_fermi_mae_meV"],
                        val_delta_band_mae_meV=val_metrics["delta_band_near_EF_mae_meV"],
                        val_hr_mae_meV=val_metrics["hr_active_cutoff_mae_meV"],
                        val_dhr_mae_meV=val_metrics["delta_hr_active_mae_meV"],
                    )
                )
                print(
                    f"  [Epoch {ep:03d}/{args.epochs:03d}] loss={ep_loss:.4f} | "
                    f"val_band(DFT)={val_metrics['band_vs_dft_near_EF_mae_meV']} meV | "
                    f"val_EF={val_metrics['auto_fermi_mae_meV']} meV | "
                    f"val_dE={val_metrics['delta_band_near_EF_mae_meV']} meV | "
                    f"val_HR={val_metrics['hr_active_cutoff_mae_meV']} meV | "
                    f"val_dH={val_metrics['delta_hr_active_mae_meV']} meV",
                    flush=True,
                )
                if score < best_val_metric:
                    best_val_metric = score
                    best_state = {k: v.detach().cpu().clone() for k, v in whead.state_dict().items()}

        train_wall_sec = round(time.time() - t_train, 1)
        if val_samples:
            if best_state is None:
                raise RuntimeError("No finite validation score.")
            whead.load_state_dict(best_state, strict=True)

    model.eval()
    final_val = evaluate_wannier_predictions(
        whead, train_samples + val_samples, wannier_root, align_fermi=args.align_fermi,
        dft_band_emax=args.dft_band_emax,
    ) if val_samples else None
    final_test = evaluate_wannier_predictions(
        whead, train_samples + test_samples, wannier_root, align_fermi=args.align_fermi, split="test",
        dft_band_emax=args.dft_band_emax,
    ) if test_samples else None
    print(json.dumps(dict(validation=final_val, test=final_test), indent=2, allow_nan=False), flush=True)

    if not args.eval_only:
        model.save_checkpoint(
            compact_ckpt,
            extra=dict(
                model_name=compact_ckpt.stem,
                dataset_tag="MultiDomain" if multidomain else "Hyd81+Wannier63",
            ),
        )
        print(f"Saved unified compact checkpoint -> {compact_ckpt} ({compact_ckpt.stat().st_size / (1024**2):.2f} MiB)", flush=True)

    summary = dict(
        model_name=compact_ckpt.stem,
        local_context_only=whead.local_context_only,
        trainable_wannier_params=n_params,
        basis_spec=basis_spec.to_dict(),
        tb_cutoff_A=args.tb_cutoff,
        train_wall_sec=train_wall_sec,
        selection_split="val" if val_samples and not args.eval_only else None,
        ml_validation=final_val,
        ml_test=final_test,
        training_history=history,
    )
    if args.skip_epw:
        (out_dir / "wannier_validation.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
        )
        return

    by_id = {s.sample_id: s for s in samples}
    # 4. GPU-capable `PxD-EPW` Superconducting T_c & EPC Electrical Conductivity sigma(T) Benchmarks!
    print("\n=== RUNNING PxD-EPW T_c & EPC CONDUCTIVITY BENCHMARKS ===", flush=True)
    classic_hyd_targets = [
        "H3S_175GPa_ref",
        "H3S_210GPa_ref",
        "CaH6_185GPa_ref",
        "CaH6_215GPa_ref",
        "LaH10_195GPa_ref",
        "LaH10_225GPa_ref",
    ]
    if args.epw_targets:
        missing_t = [t for t in args.epw_targets if t not in by_id]
        if missing_t:
            raise ValueError(f"Unknown --epw-targets sample IDs: {missing_t}")
        epw_targets = list(args.epw_targets)
    elif all(t in by_id for t in classic_hyd_targets):
        epw_targets = classic_hyd_targets
    else:
        epw_targets = [s.sample_id for s in samples if s.cfg_name == "ref"][:12]
    epw_benchmarks: dict[str, Any] = {}
    dyn_caches: dict[str, Any] = {}
    use_auto_ef = bool(args.auto_fermi_epw or args.align_fermi)
    group_counts = {g: sum(by_id[t].group == g for t in epw_targets) for g in {by_id[t].group for t in epw_targets}}
    for tid in epw_targets:
        s = by_id[tid]
        bench_key = s.group if (s.cfg_name == "ref" and group_counts[s.group] == 1) else tid
        t_epw = time.time()
        res_epw = compute_epw_tc_and_conductivity(
            model,
            whead,
            s.atoms,
            fermi_eV=None if use_auto_ef else s.fermi_eV,
            k_mesh="auto" if multidomain else (18, 18, 18),
            supercell=(1, 1, 1),
            temperatures_K=(100.0, 150.0, 200.0, 250.0, 300.0),
            fs_smearing_eV=0.25,
            mesh_broadening_eV=0.08,
            disp_step_A=0.008,
            min_phonon_meV=18.0,
            mu_star_values=(0.10, 0.13),
            return_dynamical_cache=True,
        )
        dyn_caches[tid] = res_epw.pop("_dynamical_cache")
        res_epw["wall_sec"] = round(time.time() - t_epw, 2)
        epw_benchmarks[bench_key] = res_epw
        tc10 = res_epw["superconductivity"]["mu_star_0.10"]
        rho300 = res_epw["epc_conductivity_vs_T"][-1]
        print(
            f"  [{bench_key}] lambda={tc10['lambda_epc']:.3f}, w_log={tc10['omega_log_meV']:.1f} meV, "
            f"T_c(mu*=0.10)={tc10['tc_allen_dynes_K']:.1f} K | "
            f"sigma(300K)={_transport_value(rho300['sigma_isotropic_S_m'], '.3e')} S/m, "
            f"rho(300K)={_transport_value(rho300['resistivity_uOhm_cm'], '.2f')} uOhm*cm ({res_epw['wall_sec']}s)",
            flush=True,
        )

    # 5. Transport & T_c k-mesh convergence audit (reusing dynamical cache -> <1s per sweep!)
    kmesh_convergence: dict[str, list[dict]] = {}
    classic_km = ("H3S_175GPa_ref", "CaH6_185GPa_ref", "LaH10_195GPa_ref")
    km_targets = classic_km if all(t in dyn_caches for t in classic_km) else tuple(list(dyn_caches.keys())[:3])
    km_group_counts = {g: sum(by_id[t].group == g for t in km_targets) for g in {by_id[t].group for t in km_targets}}
    for tid in km_targets:
        s = by_id[tid]
        km_key = s.group if (s.cfg_name == "ref" and km_group_counts[s.group] == 1) else tid
        rows = []
        for km in (14, 18, 22):
            mesh = auto_epw_k_mesh(s.atoms, target_dk=0.16 * 18 / km) if multidomain else (km, km, km)
            r_km = compute_epw_tc_and_conductivity(
                model,
                whead,
                s.atoms,
                fermi_eV=None if use_auto_ef else s.fermi_eV,
                k_mesh=mesh,
                temperatures_K=(100.0, 300.0),
                fs_smearing_eV=0.25,
                mesh_broadening_eV=0.08,
                min_phonon_meV=18.0,
                precomputed_dynamical=dyn_caches[tid],
            )
            tc10 = r_km["superconductivity"]["mu_star_0.10"]
            t100 = r_km["epc_conductivity_vs_T"][0]
            t300 = r_km["epc_conductivity_vs_T"][1]
            rows.append(
                dict(
                    k_mesh=list(mesh),
                    N_EF_per_atom=round(r_km["N_EF_per_atom_states_eV"], 4),
                    lambda_epc=round(tc10["lambda_epc"], 4),
                    omega_log_meV=round(tc10["omega_log_meV"], 2),
                    tc_allen_dynes_mu010_K=round(tc10["tc_allen_dynes_K"], 2),
                    transport_status_100K=t100.get("transport_status"),
                    transport_status_300K=t300.get("transport_status"),
                    sigma_100K_S_m=_round_transport(t100["sigma_isotropic_S_m"], 1),
                    sigma_300K_S_m=_round_transport(t300["sigma_isotropic_S_m"], 1),
                    rho_300K_uOhm_cm=_round_transport(t300["resistivity_uOhm_cm"], 3),
                )
            )
        kmesh_convergence[km_key] = rows
        print(f"  [k-mesh convergence {km_key}]: {json.dumps(rows)}", flush=True)

    del dyn_caches
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Free training sample cache tensors before supercell evaluation
    for s in samples:
        s.h_1 = s.h_1.cpu()
        s.s_1 = s.s_1.cpu()
        if s.has_hr:
            s.h_r_target = s.h_r_target.cpu()
        s.ref_hr_target = s.ref_sig_mask = None
        s.r_plan = s.ref_r_plan = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    supercell_extras: dict[str, Any] = {}
    if "H3S_175GPa_ref" in by_id and "LaH10_195GPa_ref" in by_id:
        # 6. Finite-q supercell checks on H3S_175GPa and LaH10_195GPa when present
        s_h3s = by_id["H3S_175GPa_ref"]
        t_sc = time.time()
        try:
            sc_dim_h3s = (2, 2, 2)
            sc_h3s = compute_epw_tc_and_conductivity(
                model,
                whead,
                s_h3s.atoms,
                fermi_eV=None if use_auto_ef else s_h3s.fermi_eV,
                k_mesh=(8, 8, 8),
                supercell=sc_dim_h3s,
                temperatures_K=(100.0, 200.0, 300.0),
                fs_smearing_eV=0.20,
                mesh_broadening_eV=0.08,
                min_phonon_meV=18.0,
            )
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            sc_dim_h3s = (2, 1, 1)
            sc_h3s = compute_epw_tc_and_conductivity(
                model,
                whead,
                s_h3s.atoms,
                fermi_eV=None if use_auto_ef else s_h3s.fermi_eV,
                k_mesh=(9, 16, 16),
                supercell=sc_dim_h3s,
                temperatures_K=(100.0, 200.0, 300.0),
                fs_smearing_eV=0.20,
                mesh_broadening_eV=0.08,
                min_phonon_meV=18.0,
            )
        sc_tc10 = sc_h3s["superconductivity"]["mu_star_0.10"]
        print(
            f"  [H3S_175GPa {sc_dim_h3s} Supercell] "
            f"lambda={sc_tc10['lambda_epc']:.3f}, w_log={sc_tc10['omega_log_meV']:.1f} meV, "
            f"T_c(mu*=0.10)={sc_tc10['tc_allen_dynes_K']:.1f} K, "
            f"rho(300K)={_transport_value(sc_h3s['epc_conductivity_vs_T'][-1]['resistivity_uOhm_cm'], '.2f')} uOhm*cm "
            f"({time.time() - t_sc:.1f}s)",
            flush=True,
        )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        s_la = by_id["LaH10_195GPa_ref"]
        t_la = time.time()
        sc_la = compute_epw_tc_and_conductivity(
            model,
            whead,
            s_la.atoms,
            fermi_eV=None if use_auto_ef else s_la.fermi_eV,
            k_mesh=(10, 14, 14),
            supercell=(2, 1, 1),
            temperatures_K=(100.0, 200.0, 300.0),
            fs_smearing_eV=0.20,
            mesh_broadening_eV=0.08,
            min_phonon_meV=22.0,
        )
        la_tc10 = sc_la["superconductivity"]["mu_star_0.10"]
        print(
            f"  [LaH10_195GPa (2, 1, 1) Supercell (22 atoms)] "
            f"lambda={la_tc10['lambda_epc']:.3f}, w_log={la_tc10['omega_log_meV']:.1f} meV, "
            f"T_c(mu*=0.10)={la_tc10['tc_allen_dynes_K']:.1f} K, "
            f"rho(300K)={_transport_value(sc_la['epc_conductivity_vs_T'][-1]['resistivity_uOhm_cm'], '.2f')} uOhm*cm "
            f"({time.time() - t_la:.1f}s)",
            flush=True,
        )
        supercell_extras = dict(
            h3s_175GPa_supercell_epw=dict(
                supercell=list(sc_dim_h3s),
                k_mesh=sc_h3s["k_mesh"],
                n_atoms=int(8 * np.prod(sc_dim_h3s)),
                n_imaginary_optical_modes=sc_h3s["n_imaginary_optical_modes"],
                n_soft_optical_modes_below_cutoff=sc_h3s["n_soft_optical_modes_below_cutoff"],
                superconductivity=sc_h3s["superconductivity"],
                epc_conductivity_vs_T=sc_h3s["epc_conductivity_vs_T"],
                wall_sec=round(float(t_la - t_sc), 2),
            ),
            lah10_195GPa_2x1x1_supercell_epw=dict(
                supercell=[2, 1, 1],
                k_mesh=sc_la["k_mesh"],
                n_atoms=22,
                n_imaginary_optical_modes=sc_la["n_imaginary_optical_modes"],
                n_soft_optical_modes_below_cutoff=sc_la["n_soft_optical_modes_below_cutoff"],
                superconductivity=sc_la["superconductivity"],
                epc_conductivity_vs_T=sc_la["epc_conductivity_vs_T"],
                wall_sec=round(time.time() - t_la, 2),
            ),
        )

    full_summary = dict(
        **summary,
        wannier90_dataset_validation={
            g: dict(
                num_wann=v["num_wann"],
                exclude_bands=v.get("exclude_bands"),
                ref_path_near_EF_metrics=v.get("ref_path_near_EF_metrics"),
                min_gauge_corr=min(
                    (c.get("pearson_corr_canonical", c["pearson_corr"]) for c in v.get("gauge_continuity", [])),
                    default=None,
                ),
            )
            for g, v in group_reports.items()
        },
        epw_tc_and_conductivity=epw_benchmarks,
        kmesh_convergence=kmesh_convergence,
        **supercell_extras,
    )
    (out_dir / "wannier_epw_results.json").write_text(
        json.dumps(full_summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(f"\nALL WANNIER TRAINING + PxD-EPW BENCHMARKS COMPLETE -> {out_dir / 'wannier_epw_results.json'}", flush=True)


if __name__ == "__main__":
    main()
