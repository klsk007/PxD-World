#!/usr/bin/env python3
"""Run Stage 5 VASP/Wannier90 jobs, validate their HR, or convert external MLWFs.

Shards own complete phonon families. Use unsharded --mode harvest to collect
all completed shards. As in Hyd81, exported HR retains VASP projection order
and degeneracies. Canonicalization is verified here and repeated at load time.
External MLWF inputs are used exclusively for gauge-invariant band spectra.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import gzip
import hashlib
from itertools import groupby
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers
from ase.io import read as ase_read

from pxd_epc import (
    WannierBasisSpec,
    canonicalize_vasp_hr_to_poscar,
    extract_band_spectrum_from_hr,
    read_wannier90_hr,
    write_band_spectrum_npz,
)

if __package__:
    from .export_hydride_wannier_suite import (
        parse_fermi, read_kpoints_from_vasp_win, read_wannier_eig, validate_projections,
    )
    from .train_hydride_wannier_epw import injective_window_metrics_np
else:
    from export_hydride_wannier_suite import (
        parse_fermi, read_kpoints_from_vasp_win, read_wannier_eig, validate_projections,
    )
    from train_hydride_wannier_epw import injective_window_metrics_np


MESH_SETTINGS = ("search_shells = 100", "kmesh_tol = 1.0e-6")
HARVEST_FILES = ("wannier90_hr.dat", "wannier90.eig", "wannier90.win",
                 "OUTCAR", "POSCAR", "job_spec.json")


class PoisonedWannierJobError(ValueError):
    """Raised when a completed VASP/Wannier90 job fails physics quality gates."""


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload) -> None:
    # A job interruption must not leave a half-written completion marker.
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _check_id(sid: str, split: str, seen: set[str]) -> None:
    if (not isinstance(sid, str) or not sid.strip() or sid in (".", "..")
            or "/" in sid or "\\" in sid or ":" in sid or sid in seen):
        raise ValueError(f"Invalid or duplicate sample ID {sid!r}.")
    if split not in ("train", "val", "test"):
        raise ValueError(f"{sid}: invalid split {split!r}.")
    seen.add(sid)


def job_groups(bundle: Path) -> list[list[dict]]:
    """Validate the Stage 5 index and make indivisible, reference-first groups."""
    groups: dict[tuple[str, str], list[dict]] = {}
    ids, directories = set(), set()
    for job in _read_json(bundle / "hpc_wannier_jobs_index.json"):
        sid, part = job["job_id"], job["part"]
        _check_id(sid, job["split"], ids)
        directory = (bundle / job["job_dir"]).resolve()
        if (directory in directories or directory == bundle.resolve()
                or not directory.is_relative_to(bundle.resolve())):
            raise ValueError(f"{sid}: invalid or duplicate job directory {directory}.")
        directories.add(directory)
        if part == "partA_nscf" and not job.get("ref_id"):
            job.update(family=sid, cfg="ref", ref_id=None)
        elif part != "partB_phonon_scf" or not job.get("family") or not job.get("cfg"):
            raise ValueError(f"{sid}: invalid Stage 5 part or family.")
        groups.setdefault((part, job["family"]), []).append(job)
    for (_, family), group in groups.items():
        group.sort(key=lambda row: (row["cfg"] != "ref", row["cfg"]))
        ref = group[0]
        if (ref["cfg"] != "ref" or ref.get("ref_id")
                or len({job["cfg"] for job in group}) != len(group)):
            raise ValueError(f"{family} requires one reference and unique configurations.")
        for job in group[1:]:
            if job.get("ref_id") != ref["job_id"] or ref["split"] not in ("train", job["split"]):
                raise ValueError(f"{job['job_id']}: invalid or leaking ref_id.")
    return list(groups.values())


@dataclass
class Job:
    directory: Path
    row: dict
    spec: dict
    atoms: Atoms
    projections: list[str]
    nelect: float

    @property
    def nw(self) -> int:
        return self.spec["num_wann"]

    @property
    def sha256(self) -> str:
        return hashlib.sha256((self.directory / "POSCAR").read_bytes()).hexdigest()

    def input_metadata(self) -> dict:
        return dict(poscar_sha256=self.sha256, projections=self.projections, spec=self.spec)


def load_job(bundle: Path, row: dict, basis: WannierBasisSpec) -> Job:
    directory = bundle / row["job_dir"]
    spec = _read_json(directory / "job_spec.json")
    atoms = ase_read(directory / "POSCAR", format="vasp")
    sid = row["job_id"]
    species = [sym for sym, _ in groupby(atoms.get_chemical_symbols())]
    if (not species or row.get("nsites", len(atoms)) != len(atoms)
            or not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all()
            or np.linalg.matrix_rank(atoms.cell.array) != 3
            or species != spec["species_order"] or len(spec["potcar_blocks"]) != len(species)):
        raise ValueError(f"{sid}: invalid POSCAR or inconsistent species blocks.")
    mode = "nscf_icharg11" if row["part"] == "partA_nscf" else "scf_phonon_pair"
    if spec["mode"] != mode or (mode == "nscf_icharg11" and not spec.get("chgcar_gz_source")):
        raise ValueError(f"{sid}: invalid job mode or missing CHGCAR source.")
    grid = spec["kgrid"]
    if len(grid) != 3 or any(type(x) is not int or x < 1 for x in grid):
        raise ValueError(f"{sid}: expected three positive kgrid dimensions.")
    # POTCAR follows contiguous species blocks, but one projection line already
    # selects all sites of that species, even in later noncontiguous blocks.
    projections = [
        sym + ": " + ";".join("spdf"[ell] for ell in basis.shells_by_symbol[sym])
        for sym in dict.fromkeys(species)
    ]
    nw = len(basis.orbital_indices_from_projections(atoms, projections))
    nelect = basis.wannier_electrons_for_z(atoms.numbers)[0]
    ns = spec["n_semicore_bands"]
    if (any(type(spec[key]) is not int for key in ("num_wann", "n_semicore_bands", "nbands_vasp"))
            or spec["num_wann"] != nw or ns < 0 or spec["nbands_vasp"] < nw + ns
            or row.get("num_wann", nw) != nw or row.get("n_semicore_bands", ns) != ns
            or not math.isclose(nelect, row.get("nelect_wannier", nelect), abs_tol=1e-6)):
        raise ValueError(f"{sid}: inconsistent index, job_spec or Wannier basis counts.")
    job = Job(directory, row, spec, atoms, projections, nelect)
    marker = directory / "VASP_W90_DONE"
    # Older bundles may have plain-text sentinels. New runs bind restart
    # products to their actual geometry, PAW choices, grid and projections.
    if marker.is_file() and marker.read_text().lstrip().startswith("{"):
        if _read_json(marker) != job.input_metadata():
            raise ValueError(f"{sid}: stale VASP products for changed POSCAR, job_spec or basis.")
    return job


def assemble_potcar(job: Job, root: Path) -> None:
    blocks = []
    for sym, block in zip(job.spec["species_order"], job.spec["potcar_blocks"]):
        if not isinstance(block, str) or not block or Path(block).name != block or block == "..":
            raise ValueError(f"Invalid POTCAR block {block!r}.")
        path = root / block / "POTCAR"
        data = path.read_bytes()
        if re.findall(rb"VRHFIN\s*=\s*([A-Z][a-z]?)\s*:", data) != [sym.encode("ascii")]:
            raise ValueError(f"POTCAR VRHFIN in {path} disagrees with POSCAR species {sym}.")
        blocks.append(data)
    (job.directory / "POTCAR").write_bytes(b"".join(blocks))


def patch_vasp_inputs(job: Job) -> None:
    """Preserve Stage 5 SCF thresholds and enforce an unreduced, full Gamma mesh."""
    incar = job.directory / "INCAR"
    text = incar.read_text(encoding="ascii")
    # Remove a previous multi-line quoted WANNIER90_WIN as a unit on retries.
    text = re.sub(r'(?ims)^\s*WANNIER90_WIN\s*=\s*".*?"', "", text)
    overrides = {
        "ISYM": "-1", "ISTART": "0", "ISPIN": "1", "LREAL": ".FALSE.",
        "ICHARG": "11" if job.spec["mode"] == "nscf_icharg11" else "2",
        "NBANDS": job.spec["nbands_vasp"], "LWANNIER90": ".TRUE.",
        "LWRITE_MMN_AMN": ".TRUE.", "NUM_WANN": job.nw,
    }
    lines = []
    for raw in text.splitlines():
        for item in re.split("[!#]", raw, maxsplit=1)[0].split(";"):
            if item.strip() and item.partition("=")[0].strip().upper() not in overrides:
                lines.append(item.strip())
    lines.extend(f"{key} = {value}" for key, value in overrides.items())
    lines.extend(['WANNIER90_WIN = "', f"num_wann = {job.nw}", *MESH_SETTINGS])
    ns = job.spec["n_semicore_bands"]
    if ns:
        lines.append("exclude_bands = 1" + (f"-{ns}" if ns > 1 else ""))
    lines.extend(["begin projections", *job.projections, "end projections", '"'])
    incar.write_text("\n".join(lines) + "\n", encoding="ascii")
    mesh = " ".join(map(str, job.spec["kgrid"]))
    (job.directory / "KPOINTS").write_text(f"Gamma mesh\n0\nGamma\n{mesh}\n0 0 0\n", encoding="ascii")


def read_vasp_output(job: Job) -> tuple[float, np.ndarray, np.ndarray]:
    win = job.directory / "wannier90.win"
    validate_projections(win, job.projections)
    kpts = read_kpoints_from_vasp_win(win)
    eigs = read_wannier_eig(job.directory / "wannier90.eig")
    nk = math.prod(job.spec["kgrid"])
    if (kpts.shape != (nk, 3) or not np.isfinite(kpts).all()
            or len(eigs) != nk or eigs.shape[1] < job.nw):
        raise ValueError(f"{job.directory}: incomplete VASP kpoints or wrong number of active bands.")
    grid = np.asarray(job.spec["kgrid"])
    indices = (kpts - kpts[0]) * grid
    if (not np.allclose(indices, np.rint(indices), atol=2e-5, rtol=0)
            or len(np.unique(np.rint(indices).astype(int) % grid, axis=0)) != nk):
        raise ValueError(f"{job.directory}: repeated or off-mesh VASP kpoints.")
    return parse_fermi(job.directory / "OUTCAR"), kpts, eigs


def fit_window(eigs: np.ndarray, nw: int, ef: float, target_offset: float) -> tuple[float, float]:
    low = float(eigs.min()) - 0.5
    if eigs.shape[1] == nw:
        # The entire isolated subspace is retained.
        return low, float(eigs.max()) + 0.5
    return low, min(ef + target_offset, float(eigs[:, nw - 1].min()) - 0.15)


def outer_window_max(
    eigs: np.ndarray,
    nw: int,
    ef: float,
    win_offset: float | None = None,
    n_drop_buffer: int = 4,
) -> float:
    """Choose a gap-centered dis_win_max excluding VASP's unconverged top buffer bands.

    VASP's Davidson eigensolver leaves the highest ~4 buffer bands unconverged;
    including them in dis_win_max breaks +k/-k time-reversal conjugacy under
    ISYM=-1 (contaminating Im H(R)) and induces subspace jumps across phonon
    displacements. Placing dis_win_max inside a spectral gap strictly below the
    top buffer bands guarantees >= nw active bands at every k-point and exact
    real H(R) under one-shot projection (dis_num_iter = 0).
    """
    nb = eigs.shape[1]
    if nb <= nw:
        return float(eigs.max()) + 0.5
    e_floor = float(np.max(eigs[:, nw - 1])) + 0.05
    e_ceil = None
    used_drop = 0
    for nd in range(min(n_drop_buffer, nb - nw), 0, -1):
        cand = float(np.min(eigs[:, nb - nd])) - 0.02
        if cand > e_floor + 0.08:
            e_ceil = cand
            used_drop = nd
            break
    if e_ceil is None:
        safe_idx = max(nw - 1, nb - 1 - min(n_drop_buffer, nb - nw))
        cand_hi = float(np.max(eigs[:, safe_idx])) + 0.25
        e_ceil = min(float(eigs.max()) - 0.02, max(e_floor + 0.20, cand_hi))
        if e_ceil <= e_floor + 0.02:
            return float(eigs.max()) + 0.5

    soft_cap = float(np.max(eigs[:, min(nb - max(used_drop, 1) - 1, nw + 8)])) + 0.5
    if soft_cap > e_floor + 0.25:
        e_ceil = min(e_ceil, soft_cap)

    flat = np.sort(eigs.ravel())
    in_band = flat[(flat >= e_floor - 0.05) & (flat <= e_ceil + 0.05)]
    pts = np.concatenate([[e_floor], in_band[(in_band > e_floor) & (in_band < e_ceil)], [e_ceil]])

    if win_offset is not None:
        target = ef + win_offset
        if e_floor <= target <= e_ceil:
            min_dist = float(np.min(np.abs(flat - target))) if flat.size else 1.0
            if min_dist >= 0.015:
                return float(target)
            gaps = np.diff(pts)
            valid = np.flatnonzero(gaps >= 0.01)
            if valid.size:
                mids = 0.5 * (pts[valid] + pts[valid + 1])
                return float(mids[int(np.argmin(np.abs(mids - target)))])

    gaps = np.diff(pts)
    best = int(np.argmax(gaps))
    return float(0.5 * (pts[best] + pts[best + 1]))


def write_fit_win(
    job: Job,
    kpts: np.ndarray,
    eigs: np.ndarray,
    window: tuple[float, float],
    *,
    win_max: float | None = None,
    dis_num_iter: int = 0,
) -> float:
    def xyz(row):
        return " ".join(f"{x:.15f}" for x in row)

    nb = eigs.shape[1]
    resolved_win_max = outer_window_max(eigs, job.nw, 0.0) if win_max is None else float(win_max)
    lines = [f"num_bands = {nb}", f"num_wann = {job.nw}", "num_iter = 0"]
    if nb > job.nw:
        low, high = window
        lines.extend([
            f"dis_num_iter = {int(dis_num_iter)}", "dis_mix_ratio = 0.5", "dis_conv_tol = 1.0e-10",
            f"dis_win_min = {low:.12f}", f"dis_win_max = {resolved_win_max:.12f}",
        ])
        if high > low + 0.1:
            lines.extend([f"dis_froz_min = {low:.12f}", f"dis_froz_max = {high:.12f}"])
    # The VASP .eig/.amn/.mmn have already excluded semicore levels.
    lines.extend([
        *MESH_SETTINGS, "use_ws_distance = .false.", "write_hr = .true.",
        "begin projections", *job.projections, "end projections",
        "begin unit_cell_cart", "Ang", *map(xyz, job.atoms.cell.array), "end unit_cell_cart",
        "begin atoms_cart", "Ang",
        *(f"{sym} {xyz(pos)}" for sym, pos in zip(job.atoms.get_chemical_symbols(), job.atoms.positions)),
        "end atoms_cart", "mp_grid = " + " ".join(map(str, job.spec["kgrid"])),
        "begin kpoints", *map(xyz, kpts), "end kpoints",
    ])
    (job.directory / "fit_iter0" / "wannier90.win").write_text("\n".join(lines) + "\n", encoding="ascii")
    return resolved_win_max


def saved_window(job: Job, eigs: np.ndarray, ef: float, offset: float) -> tuple[float, float]:
    """Use the fitted window even if harvesting later with different CLI defaults."""
    win = job.directory / "fit_iter0" / "wannier90.win"
    if not win.is_file():
        win = job.directory / "wannier90.win"
    settings = dict(re.findall(r"(?m)^\s*(\w+)\s*=\s*([^!#\s]+)", win.read_text().lower()))
    if int(settings.get("num_iter", "0")) != 0:
        raise ValueError(f"{win}: localized MLWFs must use convert-mlwf.")
    if eigs.shape[1] > job.nw and "dis_win_max" not in settings:
        raise ValueError(f"{win}: entangled bands were fitted without an outer disentanglement window. "
                         "Run the Stage 5 Python exporter before harvesting.")
    if "dis_froz_max" in settings:
        low = float(settings.get("dis_froz_min", eigs.min() - 0.5))
        high = float(settings["dis_froz_max"])
        if not np.isfinite([low, high]).all() or high < low:
            raise ValueError(f"{win}: invalid frozen window.")
        return low, high
    # No dis_froz keywords for a narrow spectrum. Recover the original
    # reference cap for locking across a restart, independent of CLI defaults.
    done = job.directory / "WANNIER_DONE"
    if done.is_file() and done.read_text().lstrip().startswith("{"):
        offset = _read_json(done)["froz_offset_eV"]
    return fit_window(eigs, job.nw, ef, offset)


def _run(command: list[str], directory: Path, log: str, *, default_omp_threads: int = 1) -> None:
    env = os.environ.copy()
    # Prevent MPI VASP ranks from each spawning all node OpenMP threads on HPC nodes.
    env.setdefault("OMP_NUM_THREADS", str(default_omp_threads))
    with (directory / log).open("w") as stream:
        subprocess.run(command, cwd=directory, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def run_job(job: Job, args: argparse.Namespace, offset: float, *, win_offset: float | None = None) -> float:
    """Return the realized upper bound relative to this configuration's Fermi energy."""
    directory = job.directory
    done = directory / "WANNIER_DONE"
    vasp_done = directory / "VASP_W90_DONE"
    if done.is_file() and (directory / "fit_iter0" / "wannier90.win").is_file():
        if not (directory / "wannier90_hr.dat").is_file():
            raise ValueError(f"{directory}: WANNIER_DONE but missing wannier90_hr.dat.")
        ef, _, eigs = read_vasp_output(job)
        return saved_window(job, eigs, ef, offset)[1] - ef
    print(f"Running {job.row['job_id']} ({job.row['split']})", flush=True)
    done.unlink(missing_ok=True)
    has_vasp_w90 = vasp_done.is_file() and all(
        (directory / f"wannier90.{ext}").is_file() for ext in ("amn", "mmn", "eig")
    )
    if not has_vasp_w90:
        vasp_done.unlink(missing_ok=True)
        assemble_potcar(job, args.potcar_root)
        patch_vasp_inputs(job)
        if job.spec["mode"] == "nscf_icharg11":
            source = directory / job.spec["chgcar_gz_source"]
            with gzip.open(source, "rb") as incoming, (directory / "CHGCAR").open("wb") as out:
                shutil.copyfileobj(incoming, out)
        # Prevent a stale Stage 5 template from overriding WANNIER90_WIN.
        (directory / "wannier90.win").unlink(missing_ok=True)
        _run(["mpirun", "-np", str(args.np), args.vasp_bin], directory, "vasp.stdout", default_omp_threads=1)
    ef, kpts, eigs = read_vasp_output(job)
    fit = directory / "fit_iter0"
    fit.mkdir(exist_ok=True)
    for ext in ("amn", "mmn", "eig"):
        src = directory / f"wannier90.{ext}"
        if not src.is_file():
            raise FileNotFoundError(src)
        dst = fit / src.name
        dst.unlink(missing_ok=True)
        try:
            dst.symlink_to(Path("..") / src.name)
        except OSError:  # Windows without symlink privileges
            shutil.copy2(src, dst)
    _write_json(vasp_done, job.input_metadata())
    if win_offset is None and job.row.get("ref_id"):
        for cand_name in ("ref", str(job.row["ref_id"])):
            ref_done = directory.parent / cand_name / "WANNIER_DONE"
            if ref_done.is_file() and ref_done.read_text().lstrip().startswith("{"):
                win_offset = _read_json(ref_done).get("win_offset_eV")
                if win_offset is not None:
                    break
    window = fit_window(eigs, job.nw, ef, offset)
    win_max = outer_window_max(eigs, job.nw, ef, win_offset=win_offset)
    write_fit_win(
        job, kpts, eigs, window,
        win_max=win_max, dis_num_iter=int(getattr(args, "dis_num_iter", 0)),
    )
    products = ("wannier90_hr.dat", "wannier90.wout")
    for name in products:
        (fit / name).unlink(missing_ok=True)
    _run([args.w90_bin, "wannier90"], fit, "wannier90.stdout", default_omp_threads=4)
    for name in products:
        if not (fit / name).stat().st_size:
            raise ValueError(f"Empty Wannier90 output {fit / name}.")
        shutil.copy2(fit / name, directory / name)
    _write_json(done, dict(froz_offset_eV=window[1] - ef, win_offset_eV=win_max - ef))
    if not args.keep_scratch:
        for name in ("wannier90.mmn", "wannier90.amn"):
            (fit / name).unlink(missing_ok=True)
            (directory / name).unlink(missing_ok=True)
        for name in ("CHGCAR", "WAVECAR"):
            (directory / name).unlink(missing_ok=True)
    return window[1] - ef


def paired_pearson(ref_r, ref_hr, cur_r, cur_hr) -> float | None:
    """Pearson correlation over the union of canonical R grids, zero filling missing blocks."""
    left = dict(zip(map(tuple, ref_r), ref_hr))
    right = dict(zip(map(tuple, cur_r), cur_hr))
    union = left.keys() | right.keys()
    zero = np.zeros_like(ref_hr[0])
    count = len(union) * zero.size
    x_mean, y_mean = ref_hr.sum() / count, cur_hr.sum() / count
    xx = yy = xy = 0.0
    for r in union:
        x, y = left.get(r, zero) - x_mean, right.get(r, zero) - y_mean
        xx += np.sum(x * x)
        yy += np.sum(y * y)
        xy += np.sum(x * y)
    if not xx or not yy:
        return None  # A constant, e.g. a single one-orbital onsite, has no Pearson coefficient.
    return float(np.clip(xy / math.sqrt(xx * yy), -1.0, 1.0))


def paired_max_delta_hr(ref_r, ref_hr, cur_r, cur_hr) -> float:
    """Max |Delta H(R)| in eV across the union of canonical R grids."""
    left = dict(zip(map(tuple, ref_r), ref_hr))
    right = dict(zip(map(tuple, cur_r), cur_hr))
    union = left.keys() | right.keys()
    if not union:
        return 0.0
    zero = np.zeros_like(ref_hr[0])
    return float(max(np.max(np.abs(right.get(r, zero) - left.get(r, zero))) for r in union))


def check_scf_converged(job: Job) -> None:
    """Quarantine SCF phonon jobs whose VASP electronic loop hit NELM without converging."""
    if job.spec.get("mode") != "scf_phonon_pair":
        return
    outcar = (job.directory / "OUTCAR").read_text(encoding="utf-8", errors="replace")
    m_nelm = re.search(r"\bNELM\s*=\s*(\d+)", outcar)
    iters = [int(x) for x in re.findall(r"Iteration\s+\d+\(\s*(\d+)\s*\)", outcar)]
    if m_nelm and iters and iters[-1] >= int(m_nelm.group(1)):
        raise PoisonedWannierJobError(
            f"{job.row['job_id']}: VASP SCF hit NELM={m_nelm.group(1)} without converging."
        )


def harvest_job(
    job: Job,
    out: Path,
    basis: WannierBasisSpec,
    offset: float,
    reference,
    *,
    max_imag_eV: float = 0.10,
    max_near_ef_mae_meV: float = 20.0,
    min_pair_pearson: float = 0.97,
    max_pair_delta_hr_eV: float = 2.5,
):
    sid = job.row["job_id"]
    check_scf_converged(job)
    ef, kpts, eigs = read_vasp_output(job)
    low, high = saved_window(job, eigs, ef, offset)
    # With no safe frozen subspace, a zero-width interval below the lowest
    # eigenvalue records that no states were frozen, even if the cap was lower.
    window = (low, low if eigs.shape[1] > job.nw and high <= low + 0.1 else high)
    r, deg, h = read_wannier90_hr(job.directory / "wannier90_hr.dat")
    if h.shape[1] != job.nw:
        raise ValueError(f"{sid}: invalid HR size {h.shape} (expected num_wann={job.nw}).")
    max_imag = float(np.max(np.abs(h.imag)))
    if max_imag >= max_imag_eV:
        raise PoisonedWannierJobError(
            f"{sid}: imaginary H(R) component {max_imag:.6g} eV >= {max_imag_eV:.6g} eV."
        )
    h = h.real
    atoms = job.atoms
    if reference is not None:
        ref_atoms, ref_r, ref_hr = reference
        if not np.array_equal(atoms.numbers, ref_atoms.numbers):
            raise ValueError(f"{sid}: atom order differs from the reference.")
        # Stage 5 wraps every POSCAR. Restore continuous images when a site
        # moved across the 0/1 boundary in a displacement or strained cell.
        atoms = atoms.copy()
        s = atoms.get_scaled_positions(wrap=False)
        s -= np.rint(s - ref_atoms.get_scaled_positions(wrap=False))
        atoms.set_scaled_positions(s)
    canonical = canonicalize_vasp_hr_to_poscar(atoms, basis, r, deg, h, projections=job.projections)
    kwargs = dict(fermi_eV=ef, k_points=kpts, basis_spec=basis)
    raw_bands = extract_band_spectrum_from_hr(atoms, r, deg, h, **kwargs)["dft_eigs"]
    bands = extract_band_spectrum_from_hr(atoms, *canonical, **kwargs)["dft_eigs"]
    if not np.allclose(raw_bands, bands, atol=1e-8, rtol=0):
        raise ValueError(f"{sid}: canonicalization altered Bloch bands.")
    top = min(2.5, window[1] - ef)
    metrics = None
    if np.any((eigs >= ef - 4.0) & (eigs <= ef + top)):
        metrics = injective_window_metrics_np(eigs, bands, ef, -4.0, top)
    near_top = min(2.0, window[1] - ef)
    if np.any((eigs >= ef - 4.0) & (eigs <= ef + near_top)):
        near_metrics = injective_window_metrics_np(eigs, bands, ef, -4.0, near_top)
        if near_metrics["mae_meV"] > max_near_ef_mae_meV:
            raise PoisonedWannierJobError(
                f"{sid}: near-E_F real H(R) vs DFT band MAE {near_metrics['mae_meV']:.2f} meV "
                f"> {max_near_ef_mae_meV:.2f} meV."
            )

    gauge = None
    if reference is None:
        reference = (atoms, canonical[0], canonical[2])
    else:
        corr = paired_pearson(ref_r, ref_hr, canonical[0], canonical[2])
        max_dhr = paired_max_delta_hr(ref_r, ref_hr, canonical[0], canonical[2])
        if (corr is not None and corr < min_pair_pearson) or max_dhr > max_pair_delta_hr_eV:
            raise PoisonedWannierJobError(
                f"{sid}: phonon-pair subspace jump vs {job.row['ref_id']} "
                f"(pearson_corr={corr}, max_abs_delta_hr_eV={max_dhr:.4f})."
            )
        gauge = dict(
            id=sid, ref_id=job.row["ref_id"], split=job.row["split"],
            pearson_corr=corr, max_abs_delta_hr_eV=round(max_dhr, 6),
        )
    poscar = out / "poscars" / sid / "POSCAR"
    poscar.parent.mkdir(exist_ok=True, parents=True)
    shutil.copy2(job.directory / "POSCAR", poscar)
    npz = out / f"{sid}_wannier.npz"
    metadata = dict(
        sample_id=sid, split=job.row["split"], family=job.row["family"], cfg=job.row["cfg"],
        poscar_sha256=job.sha256, projections=job.projections, fermi_eV=ef,
        num_wann=job.nw, nelect_wannier=job.nelect, n_semicore_bands=job.spec["n_semicore_bands"],
    )
    np.savez_compressed(
        npz, **metadata, ref_id=job.row.get("ref_id") or "", froz_window_eV=np.asarray(window),
        numbers=job.atoms.numbers, cell=job.atoms.cell.array, positions=job.atoms.positions,
        unwrapped_positions=atoms.positions,
        k_points=kpts, dft_eigs=eigs, r_vectors=r.astype(np.int32), deg=deg, h_r=h,
    )
    valences = {sym: basis.wannier_electrons_for_z(np.array([atomic_numbers[sym]]))[0]
                for sym in job.spec["species_order"]}
    record = dict(
        **metadata, id=sid, ref_id=job.row.get("ref_id"), part=job.row["part"],
        valence_electrons=valences, wannier_npz=npz.name, poscar=poscar.relative_to(out).as_posix(),
        froz_window_eV=window, froz_offset_eV=high - ef, frozen_window_metrics=metrics, max_imag_eV=max_imag,
    )
    return record, reference, gauge


def harvest(
    bundle: Path,
    groups: list[list[dict]],
    out: Path,
    basis: WannierBasisSpec,
    froz_above: float,
    *,
    max_imag_eV: float = 0.10,
    max_near_ef_mae_meV: float = 20.0,
    min_pair_pearson: float = 0.97,
    max_pair_delta_hr_eV: float = 2.5,
) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    records, gauge_checks, skipped, quarantined = [], [], [], []
    for group in groups:
        reference = None
        offset = froz_above
        for row in group:
            directory = bundle / row["job_dir"]
            if (not all((directory / name).is_file() for name in HARVEST_FILES)
                    or (row["cfg"] != "ref" and reference is None)):
                skipped.append(row["job_id"])
                continue
            job = load_job(bundle, row, basis)
            try:
                record, reference, gauge = harvest_job(
                    job, out, basis, offset, reference,
                    max_imag_eV=max_imag_eV,
                    max_near_ef_mae_meV=max_near_ef_mae_meV,
                    min_pair_pearson=min_pair_pearson,
                    max_pair_delta_hr_eV=max_pair_delta_hr_eV,
                )
            except PoisonedWannierJobError as exc:
                quarantined.append({
                    "id": row["job_id"],
                    "cfg": row["cfg"],
                    "split": row["split"],
                    "reason": str(exc),
                })
                continue
            if row["cfg"] == "ref":
                offset = record["froz_offset_eV"]
            if gauge:
                gauge_checks.append(gauge)
            records.append(record)
    summary = dict(
        n_exported=len(records), by_split=dict(Counter(r["split"] for r in records)),
        gauge_continuity=gauge_checks, incomplete_or_missing_ref=skipped,
        quarantined_poison_jobs=quarantined,
        frozen_window_metrics={r["id"]: r["frozen_window_metrics"] for r in records},
    )
    _write_json(out / "manifest_wannier_hr.json", records)
    _write_json(out / "summary_wannier_hr.json", summary)
    print(
        f"Exported {len(records)} jobs to {out} "
        f"({len(quarantined)} quarantined poison jobs, {len(skipped)} incomplete or missing a reference)."
    )
    return records


def mlwf_records(source: Path):
    """Resolve paths relative to each index or to each HR file's sidecar."""
    if source.is_file():
        items = _read_json(source)
        if isinstance(items, dict):
            items = items.get("records", [items])
        for row in items:
            yield source.parent, row
        return
    for hr in sorted(source.rglob("wannier90_hr.dat")):
        folder = hr.parent
        meta = next((folder / name for name in ("meta.json", "metadata.json", "job_spec.json")
                     if (folder / name).is_file()), None)
        if meta is None:
            raise ValueError(f"{folder}: provide a meta.json containing fermi_eV.")
        row = _read_json(meta)
        row.setdefault("id", "_".join(folder.relative_to(source).parts) or folder.name)
        row["hr"] = hr.name
        yield folder, row


def read_mlwf_atoms(folder: Path, row: dict) -> Atoms:
    structure = row.get("atoms") or row.get("structure") or row.get("poscar")
    if isinstance(structure, dict):
        if "lattice_mat" in structure:  # JARVIS Atoms dictionary
            coords = "positions" if structure.get("cartesian") else "scaled_positions"
            return Atoms(symbols=structure["elements"], cell=structure["lattice_mat"],
                         pbc=True, **{coords: structure["coords"]})
        return Atoms(**{"pbc": True, **structure})
    if structure:
        path = folder / structure
    elif (folder / "POSCAR").is_file():
        path = folder / "POSCAR"
    else:
        candidates = [*folder.glob("*.cif"), *folder.glob("*.extxyz")]
        if len(candidates) != 1:
            raise ValueError(f"{folder}: specify a unique structure (POSCAR, CIF, extxyz or atoms).")
        path = candidates[0]
    return ase_read(path, format="vasp" if path.name.upper() == "POSCAR" else None)


def convert_mlwf(source: Path, out: Path, basis: WannierBasisSpec, kmesh="auto") -> list[dict]:
    """Write a Stage 4 band manifest. No MLWF matrix elements enter the targets."""
    records, seen = [], set()
    for folder, row in mlwf_records(source):
        hr = folder / (row.get("hr") or row.get("hr_path") or "wannier90_hr.dat")
        sid = row.get("id") or row.get("sample_id") or hr.parent.name
        split = row.get("split", "train")
        _check_id(sid, split, seen)
        atoms = read_mlwf_atoms(folder, row)
        if "fermi_eV" not in row:
            raise ValueError(f"{sid}: missing fermi_eV.")
        spectrum = extract_band_spectrum_from_hr(
            atoms, *read_wannier90_hr(hr), fermi_eV=row["fermi_eV"], basis_spec=basis,
            k_points=row.get("k_points"), k_mesh=row.get("k_mesh", kmesh),
            n_semicore_bands=row.get("n_semicore_bands", 0),
        )
        path = out / "npz" / split / f"{sid}.npz"
        meta = write_band_spectrum_npz(
            path, atoms, spectrum["k_points"], spectrum["dft_eigs"], basis_spec=basis,
            fermi_eV=float(spectrum["fermi_eV"]), n_semicore_bands=int(spectrum["n_semicore_bands"]),
        )
        meta.update(id=sid, sample_id=sid, split=split, band_npz=path.relative_to(out).as_posix(),
                    category=row.get("category", "external_mlwf"), formula=atoms.get_chemical_formula(),
                    chemsys="-".join(sorted(set(atoms.get_chemical_symbols()))))
        records.append(meta)
    if not records:
        raise ValueError(f"No MLWF records found at {source}.")
    _write_json(out / "unified_wannier_basis_spec.json", basis.to_dict())
    _write_json(out / "manifest_wannier_bands.json", records)
    print(f"Converted {len(records)} MLWF spectra to {out}.")
    return records


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=("run", "harvest", "run-and-harvest", "convert-mlwf"))
    ap.add_argument("--bundle-dir", type=Path, help="Stage 5 directory containing hpc_wannier_jobs_index.json")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--basis-spec", default="unified", help="unified or a WannierBasisSpec JSON file")
    ap.add_argument("--potcar-root", type=Path, default=os.getenv("POTCAR_ROOT", "/path/to/hpc_home/bin/potcar/PBE"))
    bin_dir = "/path/to/hpc_home/running/PxD_EPC"
    ap.add_argument("--vasp-bin", default=os.getenv("VASP_W90_BIN", f"{bin_dir}/vasp_std_w90"))
    ap.add_argument("--w90-bin", default=os.getenv("W90_BIN", f"{bin_dir}/wannier90.x"))
    ap.add_argument("--np", type=int, default=16)
    ap.add_argument("--froz-above", type=float, default=3.5, help="Target frozen upper bound above E_F in eV")
    ap.add_argument("--dis-num-iter", type=int, default=0,
                    help="Wannier90 disentanglement iterations (0 = exact time-reversal-real frozen projection)")
    ap.add_argument("--max-imag-eV", type=float, default=0.10,
                    help="Quarantine jobs with max |Im H(R)| >= threshold in eV")
    ap.add_argument("--max-near-ef-mae-meV", type=float, default=20.0,
                    help="Quarantine jobs whose real H(R) vs DFT [-4, +2] eV band MAE exceeds threshold in meV")
    ap.add_argument("--min-pair-pearson", type=float, default=0.97,
                    help="Quarantine phonon perturbations whose canonical H(R) Pearson corr vs ref is below threshold")
    ap.add_argument("--max-pair-delta-hr-eV", type=float, default=2.5,
                    help="Quarantine phonon perturbations whose max |Delta H(R)| vs ref exceeds threshold in eV")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--keep-scratch", action="store_true")
    ap.add_argument("--mlwf-index", "--mlwf-dir", type=Path,
                    help="JSON list of {id, split, hr, poscar/atoms, fermi_eV} or directory with meta.json sidecars")
    ap.add_argument("--kmesh", nargs="+", default=["auto"], help="MLWF sampling mesh, auto or three integers")
    args = ap.parse_args(argv)
    if (args.np < 1 or args.dis_num_iter < 0
            or not 0 <= args.shard_idx < args.num_shards or not math.isfinite(args.froz_above)):
        ap.error("Expected --np >= 1, --dis-num-iter >= 0, 0 <= --shard-idx < --num-shards and a finite --froz-above.")
    basis = (WannierBasisSpec.unified_multidomain(fermi_aligned=False) if args.basis_spec == "unified"
             else WannierBasisSpec.from_json(args.basis_spec, fermi_aligned=False))
    if args.mode == "convert-mlwf":
        source = args.mlwf_index or args.bundle_dir
        if source is None:
            ap.error("convert-mlwf requires --mlwf-index FILE_OR_DIR.")
        kmesh = "auto"
        if args.kmesh != ["auto"]:
            try:
                kmesh = tuple(map(int, args.kmesh))
                if len(kmesh) != 3 or min(kmesh) < 1:
                    raise ValueError
            except ValueError:
                ap.error("--kmesh expects auto or three positive integers.")
        parent = source if source.is_dir() else source.parent
        return convert_mlwf(source, args.out_dir or parent / "exported_wannier_bands", basis, kmesh)
    if args.bundle_dir is None:
        ap.error("--bundle-dir is required for Stage 5.")
    bundle = args.bundle_dir.resolve()
    groups = job_groups(bundle)[args.shard_idx::args.num_shards]
    if args.mode in ("run", "run-and-harvest"):
        # Resolve relative binary paths before changing into the job directory.
        for key in ("vasp_bin", "w90_bin"):
            binary = getattr(args, key)
            if os.path.dirname(binary):
                setattr(args, key, str(Path(binary).resolve()))
        for group in groups:
            offset = args.froz_above
            win_offset = None
            for row in group:
                job = load_job(bundle, row, basis)
                realized = run_job(job, args, offset, win_offset=win_offset)
                if row["cfg"] == "ref":
                    offset = realized
                    done = job.directory / "WANNIER_DONE"
                    if done.is_file() and done.read_text().lstrip().startswith("{"):
                        win_offset = _read_json(done).get("win_offset_eV")
    if args.mode in ("harvest", "run-and-harvest"):
        out = args.out_dir or bundle / "exported_wannier_hr"
        if args.num_shards > 1:
            out = out / f"shard-{args.shard_idx:05d}-of-{args.num_shards:05d}"
        return harvest(
            bundle, groups, out, basis, args.froz_above,
            max_imag_eV=args.max_imag_eV,
            max_near_ef_mae_meV=args.max_near_ef_mae_meV,
            min_pair_pearson=args.min_pair_pearson,
            max_pair_delta_hr_eV=args.max_pair_delta_hr_eV,
        )


if __name__ == "__main__":
    main()
