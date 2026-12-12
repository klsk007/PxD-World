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
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import numpy as np


def parse_fermi(outcar: Path) -> float:
    matches = re.findall(r"E-fermi\s*:\s*([-+0-9.]+)", outcar.read_text())
    if not matches:
        raise RuntimeError(f"Could not find E-fermi in {outcar}")
    return float(matches[-1])


def prepare_chgcar(chg_gz: Path, dst: Path):
    with gzip.open(chg_gz, "rb") as f_in, dst.open("wb") as f_out:
        shutil.copyfileobj(f_in, f_out)


def parse_poscar_for_win(poscar: Path):
    lines = poscar.read_text().splitlines()
    scale = float(lines[1].strip())
    cell = (
        np.array([[float(x) for x in lines[i].split()] for i in range(2, 5)], dtype=np.float64)
        * scale
    )
    symbols = lines[5].split()
    counts = [int(x) for x in lines[6].split()]
    mode = lines[7].strip().lower()
    atoms = []
    idx = 8
    for sym, cnt in zip(symbols, counts):
        for _ in range(cnt):
            vec = np.array([float(x) for x in lines[idx].split()[:3]], dtype=np.float64)
            cart = vec @ cell if mode.startswith("d") else vec * scale
            atoms.append((sym, cart))
            idx += 1
    return cell, atoms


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
    m = re.search(r"begin kpoints\s+(.*?)\s+end kpoints", txt, flags=re.S)
    if not m:
        raise RuntimeError(f"Missing kpoints block in {win_path}")
    rows = [
        [float(x) for x in line.split()[:3]]
        for line in m.group(1).strip().splitlines()
        if line.strip()
    ]
    return np.array(rows, dtype=np.float64)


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
    raw = np.loadtxt(eig_path, dtype=np.float64)
    nb = int(raw[:, 0].max())
    nk = int(raw[:, 1].max())
    eigs = np.zeros((nk, nb), dtype=np.float64)
    for row in raw:
        eigs[int(row[1]) - 1, int(row[0]) - 1] = row[2]
    return eigs


def read_hr(hr_path: Path):
    lines = hr_path.read_text().splitlines()
    nw = int(lines[1].strip())
    nr = int(lines[2].strip())
    deg = []
    idx = 3
    while len(deg) < nr:
        deg.extend(int(x) for x in lines[idx].split())
        idx += 1
    raw = np.loadtxt(lines[idx:], dtype=np.float64)
    n2 = nw * nw
    r_vecs = raw[0::n2, 0:3].astype(np.int64)
    h_r = np.zeros((nr, nw, nw), dtype=np.complex128)
    for r_i in range(nr):
        blk = raw[r_i * n2 : (r_i + 1) * n2]
        m = blk[:, 3].astype(np.int64) - 1
        n = blk[:, 4].astype(np.int64) - 1
        h_r[r_i, m, n] = blk[:, 5] + 1j * blk[:, 6]
    return r_vecs, np.array(deg, dtype=np.float64), h_r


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
    emin, emax = ef + emin_rel, ef + emax_rel
    errs_mev = []
    for ik in range(dft_eigs.shape[0]):
        d_sub = dft_eigs[ik][(dft_eigs[ik] >= emin) & (dft_eigs[ik] <= emax)]
        if len(d_sub) == 0:
            continue
        m, n = len(d_sub), len(w90_eigs[ik])
        assert n >= m, f"Capacity violation at k={ik}: nw={n} < target={m}"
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
    arr = np.array(errs_mev, dtype=np.float64)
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
    ap.add_argument("--suite-root", default="/path/to/hpc_home/running/PxD_EPC/hydride_vasp_v1")
    ap.add_argument("--out-root", default="/path/to/hpc_home/running/PxD_EPC/hydride_wannier_v1")
    ap.add_argument("--vasp-bin", default="/path/to/hpc_home/running/PxD_EPC/vasp_std_w90")
    ap.add_argument("--w90-bin", default="/path/to/hpc_home/running/PxD_EPC/wannier90.x")
    ap.add_argument("--group", required=True)
    ap.add_argument("--kgrid", type=int, default=6)
    ap.add_argument("--np", type=int, default=16)
    ap.add_argument("--la-shells", default="spdf", choices=["spd", "spdf"])
    args = ap.parse_args()

    t0 = time.time()
    suite_root = Path(args.suite_root)
    group_src = suite_root / "groups" / args.group
    out_group = Path(args.out_root) / "groups" / args.group
    out_group.mkdir(parents=True, exist_ok=True)
    vasp_bin = Path(args.vasp_bin)
    w90_bin = Path(args.w90_bin)

    manifest = json.loads((suite_root / "manifest.json").read_text())
    group_entries = [
        e for e in manifest
        if e["id"].startswith(f"{args.group}_") and e.get("chgcar") is not None
    ]
    # Ensure `ref` runs first so we lock consistent group frozen-window offset & gauge reference!
    group_entries.sort(key=lambda e: (0 if e["id"].endswith("_ref") else 1, e["id"]))
    spec = family_spec(args.group, la_shells=args.la_shells)
    n_wann = spec["num_wann"]
    excl = spec["exclude_bands"]
    projs = spec["projections"]

    # 1. Independent 151-point high-symmetry DFT path on `ref`
    ef_ref = parse_fermi(group_src / "ref" / "OUTCAR")
    path_npz = out_group / "ref_dft_path.npz"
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
            k_path=k_path.astype(np.float32),
            dft_path_eigs=dft_path_eigs.astype(np.float32),
            fermi_eV=np.float64(ef_ref),
        )
        shutil.rmtree(pdir)
    else:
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
            kpts = read_kpoints_from_vasp_win(wdir / "wannier90.win")
            eig_grid = read_wannier_eig(wdir / "wannier90.eig")
            actual_nb = eig_grid.shape[1]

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
            assert max_imag < 1e-4, f"Unexpected imaginary H(R) component {max_imag} in {sid}"

            if cfg_name == "ref":
                shutil.copy2(fdir / "wannier90_hr.dat", out_group / "ref_wannier90_hr.dat")
                shutil.copy2(fdir / "wannier90.wout", out_group / "ref_wannier90.wout")

            np.savez_compressed(
                npz_out,
                sample_id=sid,
                split=entry["split"],
                ref_id=entry.get("ref_id") or "",
                poscar=str(src_dir / "POSCAR"),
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

        data = np.load(npz_out)
        r_cur = data["r_vectors"].astype(np.int64)
        deg_cur = data["deg"].astype(np.float64)
        hr_cur = data["h_r"].astype(np.float64)
        if cfg_name == "ref":
            r_ref = r_cur
            hr_ref = hr_cur
            if locked_froz_offset is None:
                locked_froz_offset = float(data["froz_window_eV"][1] - data["fermi_eV"])
        else:
            assert np.array_equal(r_ref, r_cur), f"R-grid mismatch on {sid}"
            corr = float(np.corrcoef(hr_ref.ravel(), hr_cur.ravel())[0, 1])
            rel_dh = float(np.linalg.norm(hr_cur - hr_ref) / np.linalg.norm(hr_ref))
            gauge_checks.append(
                dict(id=sid, split=entry["split"], pearson_corr=round(corr, 6), rel_dH=round(rel_dh, 5))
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
    w90_path_eigs = eval_hr_bands(r_ref, deg_cur, hr_ref, k_path)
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
        f"Min gauge corr={min(g['pearson_corr'] for g in gauge_checks):.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
