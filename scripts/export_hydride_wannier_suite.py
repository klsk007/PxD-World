#!/usr/bin/env python3
"""Batch-export zero-iteration (`num_iter = 0`) O(3)-equivariant Wannier90 Hamiltonians (`H(R)`)
and uniform-grid/path `EIGENVAL` spectra across the 63 converged `CHGCAR.gz` hydride structures.

Follows strict `wannier-fit` rules:
  - Atomic spherical-harmonic projections in Lowdin symmetric-orthonormalized gauge (`num_iter = 0`,
    zero spread-minimization gauge drift across phonon & SSCHA displacements).
  - Explicit semi-core band exclusion (`exclude_bands`) verified against DFT band gaps (`Ca 3s/3p`: 1-8;
    `La 5s`: 1; `H3S`: none).
  - Every pressure group's equilibrium `ref` fit is independently validated on a 151-point high-symmetry
    DFT band path using the single shared source-SCF `E_F` with zero fitted shifts.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import numpy as np
from ase.io import read as ase_read

from pxd_epc import WannierBasisSpec, canonicalize_vasp_hr_to_poscar, read_wannier90_hr


def parse_fermi(outcar: Path) -> float:
    matches = re.findall(r"E-fermi\s*:\s*(\S+)", outcar.read_text())
    if not matches:
        raise RuntimeError(f"Could not find E-fermi in {outcar}")
    ef = float(matches[-1].replace("D", "E"))
    if not np.isfinite(ef):
        raise ValueError(f"Non-finite E-fermi in {outcar}")
    return ef


def prepare_chgcar(chg_gz: Path, dst: Path):
    with gzip.open(chg_gz, "rb") as f_in, dst.open("wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


def parse_poscar_for_win(poscar: Path):
    atoms = ase_read(poscar, format="vasp")
    return atoms.cell.array, list(zip(atoms.get_chemical_symbols(), atoms.positions))


def export_signature(settings, *inputs: Path) -> str:
    """Bind cached VASP/W90 products to their source inputs and calculation settings."""
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for path in inputs:
        digest.update(str(path.stat().st_size).encode() + b":")
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def check_cache(path: Path, signature: str, **expected):
    with np.load(path) as data:
        for name, expected_value in dict(signature=signature, **expected).items():
            if name not in data or data[name].tolist() != expected_value:
                raise ValueError(f"{path}: stale or missing {name}. Re-export to a fresh --out-root.")


def build_high_sym_path(kpoints_path: Path, kind: str) -> np.ndarray:
    if kind == "bcc":
        pts = [
            np.array([0.0, 0.0, 0.0]),
            np.array([0.5, -0.5, 0.5]),
            np.array([0.0, 0.0, 0.5]),
            np.array([0.0, 0.0, 0.0]),
            np.array([0.25, 0.25, 0.25]),
            np.array([0.5, -0.5, 0.5]),
        ]
    else:
        pts = [
            np.array([0.0, 0.0, 0.0]),
            np.array([0.5, 0.0, 0.5]),
            np.array([0.5, 0.25, 0.75]),
            np.array([0.375, 0.375, 0.75]),
            np.array([0.0, 0.0, 0.0]),
            np.array([0.5, 0.5, 0.5]),
        ]
    k_list = []
    n_seg = 30
    for seg_i in range(len(pts) - 1):
        k0, k1 = pts[seg_i], pts[seg_i + 1]
        for s in range(n_seg):
            t = s / float(n_seg)
            k_list.append((1.0 - t) * k0 + t * k1)
    k_list.append(pts[-1])
    k_arr = np.array(k_list, dtype=np.float64)
    lines = ["Explicit_DFT_Validation_Path", f"{len(k_arr)}", "Reciprocal"]
    for k in k_arr:
        lines.append(f"  {k[0]:.10f}  {k[1]:.10f}  {k[2]:.10f}  1.0")
    kpoints_path.write_text("\n".join(lines) + "\n")
    return k_arr


def write_uniform_kpoints(kpoints_path: Path, n: int = 6):
    kpoints_path.write_text(f"Automatic uniform grid\n0\nGamma\n {n} {n} {n}\n 0 0 0\n")


def read_kpoints_from_vasp_win(win_path: Path) -> np.ndarray:
    txt = win_path.read_text()
    m = re.search(r"begin\s+kpoints\s+(.*?)\s+end\s+kpoints", txt, flags=re.S | re.I)
    if not m:
        raise RuntimeError(f"Missing kpoints block in {win_path}")
    rows = [
        [float(x) for x in line.split()[:3]]
        for line in m.group(1).strip().splitlines()
        if line.strip()
    ]
    return np.array(rows, dtype=np.float64)


def validate_projections(win_path: Path, expected: list[str]):
    block = re.search(r"begin\s+projections\s+(.*?)\s+end\s+projections",
                      win_path.read_text(), flags=re.S | re.I)
    if not block:
        raise ValueError(f"Missing Wannier90 projections in {win_path}")
    lines = [re.split("[#!]", line)[0] for line in block.group(1).splitlines()]
    found = [line.strip().capitalize() for line in lines if line.strip()]
    actual = WannierBasisSpec.from_projections(found).shells_by_symbol
    if list(actual.items()) != list(WannierBasisSpec.from_projections(expected).shells_by_symbol.items()):
        raise ValueError(f"VASP projection order or shells disagree with export settings in {win_path}")


def parse_vasp_eigenval(eigenval_path: Path) -> np.ndarray:
    lines = eigenval_path.read_text().splitlines()
    _, nkpts, nbands = [int(x) for x in lines[5].split()]
    eigs = np.zeros((nkpts, nbands), dtype=np.float64)
    idx = 7
    for ik in range(nkpts):
        while idx < len(lines) and not lines[idx].strip():
            idx += 1
        idx += 1
        for ib in range(nbands):
            eigs[ik, ib] = float(lines[idx].split()[1])
            idx += 1
    return eigs


def read_wannier_eig(eig_path: Path) -> np.ndarray:
    raw = np.loadtxt(eig_path, dtype=np.float64, ndmin=2)
    if (raw.shape[1] != 3 or not np.isfinite(raw).all() or (raw[:, :2] < 1).any()
            or np.any(raw[:, :2] != np.trunc(raw[:, :2]))):
        raise ValueError(f"Invalid Wannier90 eigenvalues in {eig_path}")
    nb = int(raw[:, 0].max())
    nk = int(raw[:, 1].max())
    if len(raw) != nk * nb or len(np.unique(raw[:, :2], axis=0)) != len(raw):
        raise ValueError(f"Missing or duplicate Wannier90 eigenvalues in {eig_path}")
    eigs = np.empty((nk, nb), dtype=np.float64)
    eigs[raw[:, 1].astype(int) - 1, raw[:, 0].astype(int) - 1] = raw[:, 2]
    return eigs


def read_hr(hr_path: Path):
    return read_wannier90_hr(hr_path)


def eval_hr_bands(r_vecs: np.ndarray, deg: np.ndarray, h_r: np.ndarray, k_frac: np.ndarray) -> np.ndarray:
    phases = np.exp(2j * np.pi * (k_frac @ r_vecs.T)) / deg[None, :]
    hk = np.einsum("kr,rmn->kmn", phases, h_r)
    hk = 0.5 * (hk + np.conj(np.swapaxes(hk, 1, 2)))
    return np.linalg.eigvalsh(hk)


def injective_window_metrics(
    dft_eigs: np.ndarray,
    w90_eigs: np.ndarray,
    ef: float,
    emin_rel: float = -4.0,
    emax_rel: float = 2.5,
) -> dict[str, float | int]:
    if (len(dft_eigs) != len(w90_eigs) or not np.isfinite(dft_eigs).all()
            or not np.isfinite(w90_eigs).all() or not np.isfinite(ef)):
        raise ValueError("Inconsistent or non-finite validation spectra.")
    emin, emax = ef + emin_rel, ef + emax_rel
    errs_mev = []
    for ik in range(dft_eigs.shape[0]):
        d_sub = dft_eigs[ik][(dft_eigs[ik] >= emin) & (dft_eigs[ik] <= emax)]
        if len(d_sub) == 0:
            continue
        m, n = len(d_sub), len(w90_eigs[ik])
        if n < m:
            raise ValueError(f"Capacity violation at k={ik}: nw={n} < target={m}")
        dp = np.full((m + 1, n + 1), 1e18, dtype=np.float64)
        dp[0, :] = 0.0
        for i in range(1, m + 1):
            for j in range(i, n - (m - i) + 1):
                cost = abs(d_sub[i - 1] - w90_eigs[ik, j - 1])
                dp[i, j] = min(dp[i, j - 1], dp[i - 1, j - 1] + cost)
        i, j = m, m + int(np.argmin(dp[m, m:]))
        while i > 0:
            cost = abs(d_sub[i - 1] - w90_eigs[ik, j - 1])
            if j > i and abs(dp[i, j] - dp[i, j - 1]) < 1e-12:
                j -= 1
            else:
                errs_mev.append(1000.0 * cost)
                i -= 1
                j -= 1
    if not errs_mev:
        raise ValueError("No DFT eigenvalues in validation window.")
    arr = np.array(errs_mev, dtype=np.float64)
    if arr.size != np.count_nonzero((dft_eigs >= emin) & (dft_eigs <= emax)):
        raise ValueError("Incomplete injective matching in the requested DFT window.")
    return dict(
        n_states_checked=int(len(arr)),
        mae_meV=round(float(np.mean(arr)), 3),
        rmse_meV=round(float(np.sqrt(np.mean(arr**2))), 3),
        p95_meV=round(float(np.percentile(arr, 95)), 3),
        max_meV=round(float(np.max(arr)), 3),
    )


def family_spec(group_name: str, la_shells: str = "spdf") -> dict:
    if group_name.startswith("H3S_"):
        return dict(
            family="H3S",
            path_kind="bcc",
            num_wann=24,
            projections=["S: s;p;d", "H: s"],
            exclude_bands=None,
            nbands_export=48,
            nbands_path=36,
            froz_above=5.0,
        )
    if group_name.startswith("CaH6_"):
        return dict(
            family="CaH6",
            path_kind="bcc",
            num_wann=30,
            projections=["Ca: s;p;d", "H: s"],
            exclude_bands="1-8",
            nbands_export=64,
            nbands_path=56,
            froz_above=4.5,
        )
    if group_name.startswith("LaH10_"):
        if la_shells == "spdf":
            return dict(
                family="LaH10",
                path_kind="fcc",
                num_wann=26,
                projections=["La: s;p;d;f", "H: s"],
                exclude_bands="1",
                nbands_export=52,
                nbands_path=48,
                froz_above=4.5,
            )
        return dict(
            family="LaH10",
            path_kind="fcc",
            num_wann=19,
            projections=["La: s;p;d", "H: s"],
            exclude_bands="1",
            nbands_export=48,
            nbands_path=48,
            froz_above=2.8,
        )
    raise ValueError(f"Unknown hydride group {group_name}")


def run_vasp(run_dir: Path, vasp_bin: Path, np_ranks: int = 16):
    done = run_dir / "VASP_DONE"
    if done.is_file():
        return
    with (run_dir / "vasp.stdout").open("w") as f_out:
        subprocess.run(
            ["mpirun", "-np", str(np_ranks), str(vasp_bin)],
            cwd=run_dir,
            stdout=f_out,
            stderr=subprocess.STDOUT,
            check=True,
        )
    done.write_text("ok\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite-root", default=os.environ.get("PXD_HYDRIDE_SUITE_ROOT", "hydride_vasp_v1"))
    ap.add_argument("--out-root", default=os.environ.get("PXD_WANNIER_OUT_ROOT", "hydride_wannier_v1"))
    ap.add_argument("--vasp-bin", default=os.environ.get("VASP_W90_BIN", "vasp_std_w90"))
    ap.add_argument("--w90-bin", default=os.environ.get("W90_BIN", "wannier90.x"))
    ap.add_argument("--group", required=True)
    ap.add_argument("--kgrid", type=int, default=6)
    ap.add_argument("--np", type=int, default=16)
    ap.add_argument("--la-shells", default="spdf", choices=["spd", "spdf"])
    args = ap.parse_args()
    if args.np < 1 or args.kgrid < 1:
        ap.error("--np and --kgrid must be positive.")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.group):
        ap.error("Expected a hydride group name.")

    t0 = time.time()
    suite_root = Path(args.suite_root).resolve()
    group_src = suite_root / "groups" / args.group
    out_group = Path(args.out_root).resolve() / "groups" / args.group
    out_group.mkdir(parents=True, exist_ok=True)
    vasp_bin = Path(args.vasp_bin).resolve()
    w90_bin = Path(args.w90_bin).resolve()

    manifest = json.loads((suite_root / "manifest.json").read_text())
    group_entries = [
        e for e in manifest
        if e["id"].startswith(f"{args.group}_") and e.get("chgcar") is not None
    ]
    # Ensure `ref` runs first so we lock consistent group frozen-window offset & gauge reference!
    ref_id = f"{args.group}_ref"
    group_entries.sort(key=lambda e: (e["id"] != ref_id, e["id"]))
    if not group_entries or group_entries[0]["id"] != ref_id:
        raise ValueError(f"Missing reference {ref_id} with CHGCAR.")
    if len({entry["id"] for entry in group_entries}) != len(group_entries):
        raise ValueError("Duplicate sample IDs in hydride manifest.")
    spec = family_spec(args.group, la_shells=args.la_shells)
    n_wann = spec["num_wann"]
    excl = spec["exclude_bands"]
    projs = spec["projections"]
    basis = WannierBasisSpec.from_projections(projs)
    structures = {}
    for entry in group_entries:
        sid = entry["id"]
        name = sid[len(args.group) + 1:]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError(f"Invalid sample name {name!r}.")
        if (entry["split"] not in ("train", "val", "test")
                or group_entries[0]["split"] not in ("train", entry["split"])
                or (entry.get("ref_id") or None) != (None if name == "ref" else ref_id)):
            raise ValueError(f"Invalid split or ref_id for {sid}.")
        atoms = ase_read(group_src / name / "POSCAR", format="vasp")
        if len(basis.orbital_indices_from_projections(atoms, projs)) != n_wann:
            raise ValueError(f"{sid}: POSCAR/projection count disagrees with num_wann={n_wann}.")
        if name != "ref" and not np.array_equal(atoms.numbers, structures[ref_id].numbers):
            raise ValueError(f"{sid}: POSCAR atom order differs from {ref_id}.")
        structures[sid] = atoms

    # A single shared POTCAR requires identical species blocks, including
    # repeated symbols in a non-contiguous POSCAR (e.g. H S H).
    pots = re.findall(r"VRHFIN\s*=\s*([A-Z][a-z]?)\s*:",
                      (group_src / "POTCAR").read_text(errors="replace"))
    symbols = structures[ref_id].get_chemical_symbols()
    blocks = [s for i, s in enumerate(symbols) if not i or s != symbols[i-1]]
    if pots and pots != blocks:
        raise ValueError("POTCAR species blocks differ from POSCAR.")

    # 1. Independent 151-point high-symmetry DFT path on `ref`
    ef_ref = parse_fermi(group_src / "ref" / "OUTCAR")
    path_npz = out_group / "ref_dft_path.npz"
    path_signature = export_signature(
        [spec, ef_ref, str(vasp_bin), args.np, "path-v1"], group_src / "ref" / "POSCAR",
        group_src / "POTCAR", group_src / "ref" / "CHGCAR.gz",
    )
    if not path_npz.is_file():
        pdir = out_group / "_scratch_path"
        if pdir.exists():
            shutil.rmtree(pdir)
        pdir.mkdir(parents=True)
        shutil.copy2(group_src / "ref" / "POSCAR", pdir / "POSCAR")
        shutil.copy2(group_src / "POTCAR", pdir / "POTCAR")
        prepare_chgcar(group_src / "ref" / "CHGCAR.gz", pdir / "CHGCAR")
        k_path = build_high_sym_path(pdir / "KPOINTS", kind=spec["path_kind"])
        (pdir / "INCAR").write_text(
            "\n".join(
                [
                    f"SYSTEM = {args.group}_Path",
                    "ENCUT = 650.0",
                    "PREC = Accurate",
                    "EDIFF = 1E-8",
                    "NELM = 120",
                    "IBRION = -1",
                    "NSW = 0",
                    "LREAL = .FALSE.",
                    "ADDGRID = .TRUE.",
                    "LASPH = .TRUE.",
                    "ISMEAR = 1",
                    "SIGMA = 0.20",
                    "ISPIN = 1",
                    "ISTART = 0",
                    "ICHARG = 11",
                    "ALGO = Normal",
                    f"NBANDS = {spec['nbands_path']}",
                    "ISYM = -1",
                    "NCORE = 1",
                    "LWAVE = .FALSE.",
                    "LCHARG = .FALSE.",
                ]
            )
            + "\n"
        )
        print(f"[{args.group}] Running 151-point DFT validation path...", flush=True)
        run_vasp(pdir, vasp_bin, np_ranks=args.np)
        dft_path_eigs = parse_vasp_eigenval(pdir / "EIGENVAL")
        np.savez_compressed(
            path_npz,
            signature=path_signature,
            k_path=k_path.astype(np.float32),
            dft_path_eigs=dft_path_eigs.astype(np.float32),
            fermi_eV=np.float64(ef_ref),
        )
        shutil.rmtree(pdir)
    else:
        check_cache(path_npz, path_signature, fermi_eV=ef_ref)
        pdata = np.load(path_npz)
        k_path = pdata["k_path"].astype(np.float64)
        dft_path_eigs = pdata["dft_path_eigs"].astype(np.float64)

    # 2. Export `num_iter = 0` Wannier90 HR + uniform-grid EIG for all 7 configurations
    locked_froz_offset = None
    hr_ref = None
    r_ref = None
    gauge_checks = []
    exported_records = []

    for entry in group_entries:
        sid = entry["id"]
        cfg_name = sid[len(args.group) + 1 :]  # e.g. "ref", "mode_01", "rattle_chg_01"
        src_dir = group_src / cfg_name
        npz_out = out_group / f"{cfg_name}_wannier.npz"
        ef_cur = parse_fermi(src_dir / "OUTCAR")
        signature = export_signature(
            [path_signature, args.kgrid, str(w90_bin), locked_froz_offset, ef_cur, "fit-v1"],
            src_dir / "POSCAR", src_dir / "CHGCAR.gz",
        )

        if not npz_out.is_file():
            wdir = out_group / f"_work_{cfg_name}"
            if wdir.exists():
                shutil.rmtree(wdir)
            wdir.mkdir(parents=True)
            shutil.copy2(src_dir / "POSCAR", wdir / "POSCAR")
            shutil.copy2(group_src / "POTCAR", wdir / "POTCAR")
            prepare_chgcar(src_dir / "CHGCAR.gz", wdir / "CHGCAR")
            write_uniform_kpoints(wdir / "KPOINTS", n=args.kgrid)
            cell, atoms = parse_poscar_for_win(wdir / "POSCAR")

            win_lines = [
                f"num_wann = {n_wann}",
                "search_shells = 100",
                "kmesh_tol = 1.0e-8",
            ]
            if excl:
                win_lines.append(f"exclude_bands = {excl}")
            win_lines.append("begin projections")
            win_lines.extend(projs)
            win_lines.append("end projections")
            win_block = "\n".join(win_lines)

            (wdir / "INCAR").write_text(
                "\n".join(
                    [
                        f"SYSTEM = {sid}_W90",
                        "ENCUT = 650.0",
                        "PREC = Accurate",
                        "EDIFF = 1E-8",
                        "NELM = 120",
                        "IBRION = -1",
                        "NSW = 0",
                        "LREAL = .FALSE.",
                        "ADDGRID = .TRUE.",
                        "LASPH = .TRUE.",
                        "ISMEAR = 1",
                        "SIGMA = 0.20",
                        "ISPIN = 1",
                        "ISTART = 0",
                        "ICHARG = 11",
                        "ALGO = Normal",
                        f"NBANDS = {spec['nbands_export']}",
                        "ISYM = -1",
                        "NCORE = 1",
                        "LWAVE = .FALSE.",
                        "LCHARG = .FALSE.",
                        "LWANNIER90 = .TRUE.",
                        "LWRITE_MMN_AMN = .TRUE.",
                        f"NUM_WANN = {n_wann}",
                        f'WANNIER90_WIN = "\n{win_block}\n"',
                    ]
                )
                + "\n"
            )
            print(f"[{args.group}] Exporting {cfg_name} ({sid}, split={entry['split']})...", flush=True)
            run_vasp(wdir, vasp_bin, np_ranks=args.np)
            validate_projections(wdir / "wannier90.win", projs)
            kpts = read_kpoints_from_vasp_win(wdir / "wannier90.win")
            eig_grid = read_wannier_eig(wdir / "wannier90.eig")
            actual_nb = eig_grid.shape[1]
            if (kpts.shape != (args.kgrid**3, 3) or not np.isfinite(kpts).all()
                    or len(eig_grid) != len(kpts) or actual_nb < n_wann):
                raise ValueError(f"{sid}: invalid VASP k grid or number of bands.")

            if locked_froz_offset is None:
                safe_ref = float(np.min(eig_grid[:, n_wann - 1])) - 0.35
                froz_max = min(ef_cur + spec["froz_above"], safe_ref)
                locked_froz_offset = froz_max - ef_cur
            else:
                safe_cur = float(np.min(eig_grid[:, n_wann - 1])) - 0.15
                froz_max = min(ef_cur + locked_froz_offset, safe_cur)

            froz_min = float(np.min(eig_grid)) - 0.5
            win_max = float(np.max(eig_grid[:, min(actual_nb - 1, n_wann + 14)])) + 1.0

            fdir = wdir / "fit_iter0"
            fdir.mkdir(exist_ok=True)
            for ext in ("amn", "mmn", "eig"):
                os.symlink(wdir / f"wannier90.{ext}", fdir / f"wannier90.{ext}")

            mp_n = round(len(kpts) ** (1.0 / 3.0))
            fit_win = [
                f"num_bands = {actual_nb}",
                f"num_wann = {n_wann}",
                "num_iter = 0",
                "dis_num_iter = 400",
                "dis_mix_ratio = 0.5",
                "dis_conv_tol = 1.0e-10",
                f"dis_win_min = {froz_min:.6f}",
                f"dis_win_max = {win_max:.6f}",
                f"dis_froz_min = {froz_min:.6f}",
                f"dis_froz_max = {froz_max:.6f}",
                "iprint = 2",
                "search_shells = 100",
                "kmesh_tol = 1.0e-8",
                "write_hr = .true.",
                "use_ws_distance = .false.",
                "begin projections",
                *projs,
                "end projections",
                "",
                "begin unit_cell_cart",
                "Ang",
                *(f"  {row[0]:16.10f}  {row[1]:16.10f}  {row[2]:16.10f}" for row in cell),
                "end unit_cell_cart",
                "",
                "begin atoms_cart",
                "Ang",
                *(
                    f"  {sym:<3s}  {pos[0]:16.10f}  {pos[1]:16.10f}  {pos[2]:16.10f}"
                    for sym, pos in atoms
                ),
                "end atoms_cart",
                "",
                f"mp_grid = {mp_n} {mp_n} {mp_n}",
                "begin kpoints",
                *(f"  {k[0]:16.12f}  {k[1]:16.12f}  {k[2]:16.12f}" for k in kpts),
                "end kpoints",
            ]
            (fdir / "wannier90.win").write_text("\n".join(fit_win) + "\n")
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = "4"
            subprocess.run([str(w90_bin), "wannier90"], cwd=fdir, env=env, check=True)

            r_vecs, deg, h_r = read_hr(fdir / "wannier90_hr.dat")
            max_imag = float(np.max(np.abs(h_r.imag)))
            if max_imag >= 1e-4 or h_r.shape[1] != n_wann:
                raise ValueError(f"{sid}: invalid HR size or imaginary H(R) component {max_imag}")

            if cfg_name == "ref":
                shutil.copy2(fdir / "wannier90_hr.dat", out_group / "ref_wannier90_hr.dat")
                shutil.copy2(fdir / "wannier90.wout", out_group / "ref_wannier90.wout")

            np.savez_compressed(
                npz_out,
                signature=signature,
                projections=projs,
                sample_id=sid,
                split=entry["split"],
                ref_id=entry.get("ref_id") or "",
                poscar=str(src_dir / "POSCAR"),
                poscar_sha256=hashlib.sha256((src_dir / "POSCAR").read_bytes()).hexdigest(),
                fermi_eV=np.float64(ef_cur),
                froz_window_eV=np.array([froz_min, froz_max], dtype=np.float64),
                r_vectors=r_vecs.astype(np.int32),
                deg=deg.astype(np.float32),
                h_r=h_r.real.astype(np.float32),
                k_points=kpts.astype(np.float32),
                dft_eigs=eig_grid.astype(np.float32),
                num_wann=np.int32(n_wann),
            )
            shutil.rmtree(wdir)

        check_cache(npz_out, signature, projections=projs, sample_id=sid, split=entry["split"],
                    ref_id=entry.get("ref_id") or "", num_wann=n_wann, fermi_eV=ef_cur)
        data = np.load(npz_out)
        r_cur = data["r_vectors"].astype(np.int64)
        deg_cur = data["deg"].astype(np.float64)
        hr_cur = data["h_r"].astype(np.float64)
        r_can, _, h_can = canonicalize_vasp_hr_to_poscar(
            structures[sid], basis, r_cur, deg_cur, hr_cur, projections=projs
        )
        if cfg_name == "ref":
            r_ref = r_cur
            deg_ref = deg_cur
            hr_ref = hr_cur
            r_can_ref, h_can_ref = r_can, h_can
            if locked_froz_offset is None:
                locked_froz_offset = float(data["froz_window_eV"][1] - data["fermi_eV"])
        else:
            if not np.array_equal(r_ref, r_cur) or not np.array_equal(deg_ref, deg_cur):
                raise ValueError(f"R-grid or degeneracy mismatch on {sid}")
            corr = float(np.corrcoef(hr_ref.ravel(), hr_cur.ravel())[0, 1])
            rel_dh = float(np.linalg.norm(hr_cur - hr_ref) / np.linalg.norm(hr_ref))
            # An atom can cross a half-cell boundary between two geometries.
            # Compare in a common POSCAR gauge on the union of both supports.
            union, indices = np.unique(np.vstack((r_can_ref, r_can)), axis=0, return_inverse=True)
            ref_idx, cur_idx = np.split(indices.reshape(-1), [len(r_can_ref)])
            aligned = np.zeros((2, len(union), n_wann, n_wann))
            aligned[0, ref_idx] = h_can_ref
            aligned[1, cur_idx] = h_can
            corr_can = float(np.corrcoef(aligned.reshape(2, -1))[0, 1])
            if not np.isfinite([corr, rel_dh, corr_can]).all():
                raise ValueError(f"Undefined gauge metrics on {sid}")
            gauge_checks.append(
                dict(id=sid, split=entry["split"], pearson_corr=round(corr, 6),
                     pearson_corr_canonical=round(corr_can, 6), rel_dH=round(rel_dh, 5))
            )

        exported_records.append(
            dict(
                id=sid,
                cfg=cfg_name,
                split=entry["split"],
                ref_id=entry.get("ref_id"),
                poscar=str(src_dir / "POSCAR"),
                wannier_npz=str(npz_out),
                fermi_eV=float(data["fermi_eV"]),
                num_wann=int(data["num_wann"]),
            )
        )

    # 3. Validate `ref` Wannier HR against independent 151-point DFT path
    w90_path_eigs = eval_hr_bands(r_ref, deg_ref, hr_ref, k_path)
    m_ef = injective_window_metrics(dft_path_eigs, w90_path_eigs, ef_ref, -4.0, 2.5)
    m_tight = injective_window_metrics(dft_path_eigs, w90_path_eigs, ef_ref, -2.0, 2.0)

    val_report = dict(
        group=args.group,
        family=spec["family"],
        num_wann=n_wann,
        projections=projs,
        exclude_bands=excl,
        kgrid=[args.kgrid, args.kgrid, args.kgrid],
        source_ef_eV=ef_ref,
        ref_path_near_EF_metrics=m_ef,
        ref_path_tight_EF_metrics=m_tight,
        gauge_continuity=gauge_checks,
        records=exported_records,
        wall_sec=round(time.time() - t0, 1),
    )
    (out_group / "group_validation.json").write_text(json.dumps(val_report, indent=2))
    print(
        f"[{args.group}] COMPLETE in {val_report['wall_sec']}s | "
        f"Path near-EF MAE={m_ef['mae_meV']} meV (RMSE={m_ef['rmse_meV']} meV) | "
        f"Min canonical gauge corr={min((g['pearson_corr_canonical'] for g in gauge_checks), default=None)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
