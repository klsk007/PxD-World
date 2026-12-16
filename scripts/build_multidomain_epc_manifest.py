"""Assemble a Unified Multi-Domain Superconductor & Nanoconfinement Manifest for PxD-EPC.

Combines four complementary physical domains onto a strictly harmonized pure-PBE baseline
with cross-source SHA-256 geometry deduplication and group/pair-locked `train / val / test` splits:

  1. `hydride_3d`     : Megabar 3D hydride superconductors (H3S, CaH6, LaH10; locked-grid CHGCAR + DOSCAR + OUTCAR)
  2. `eqv3_mix_pbe`   : Audited pure-PBE force pool (`OMat24/Alex_3D` ordinary 3D crystals, `MatPES` Li/Sc/Ca-H
                        negative controls, empty `CNT/BNNT` walls, compressed `0.95-1.05 A` dense H & binary hydrides,
                        keeping `localvasp` confined tubes strictly in blind `test`)
  3. `confined_tubes` : Host-guest donor-doped & adatom nanotubes (`thin_cnt` H4@(6,0)CNT with B/N/La/Sc/Ca/Li
                        and `bn_h4_wall` H4@BNNT with bare/Ca/La/Li/Sc; unconstrained Hellmann-Feynman forces,
                        automatic analytical `DFT-D3(BJ)` subtraction onto pure PBE, and automatic remote `CHGCAR`
                        attachment when `--thincnt-chgcar-dir` / `--bnh4-chgcar-dir` are available)
  4. `nbse2_cdw`      : Curved `(24,24)` NbSe2 nanotube (`quench_0`, `|m|=11` +/-0.025 A paired soft modes,
                        relaxation frames, and seamless ingestion of the 288-atom stripe-CDW `640x640x60` 30-CHGCAR
                        `+/-u` pairs + 2D `3x3` monolayer CDW batch as jobs complete on `innerq`/Condor)
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

from ase import Atoms
from ase.io import iread
from ase.units import Bohr, Hartree
import numpy as np

from pxd_epc.trainer import load_samples_from_manifest, validate_samples_dataset
from pxd_epc.vasp_io import _read_vasp_header_from_stream, read_vasp_trajectory_frames


def geometry_sha256(atoms: Atoms, decimals: int = 5) -> str:
    """Canonical rounded periodic geometry hash to catch cross-source duplicate frames."""
    cell = np.round(np.asarray(atoms.cell.array, dtype=np.float64), decimals=decimals)
    pos = np.round(np.asarray(atoms.positions, dtype=np.float64), decimals=decimals)
    payload = dict(
        z=[int(z) for z in atoms.numbers],
        cell=cell.tolist(),
        pos=pos.tolist(),
        pbc=[bool(x) for x in atoms.pbc],
    )
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()


def _rel_or_abs(target: Path, base_dir: Path) -> str:
    try:
        return os.path.relpath(target.resolve(), base_dir.resolve()).replace("\\", "/")
    except ValueError:
        return str(target.resolve()).replace("\\", "/")


def _try_load_dftd3_calculator(cdw_root: Path | None):
    """Load `dftd3` (matching VASP IVDW=12 PBE-D3(BJ) parameters to <3.5e-5 eV) if available."""
    if cdw_root is not None:
        addons = cdw_root / "hchain_tubes" / "datasets" / "benchmark" / "addons"
        if addons.is_dir() and str(addons) not in sys.path:
            sys.path.insert(0, str(addons))
    try:
        from dftd3.interface import DispersionModel, RationalDampingParam
    except ImportError:
        return None

    param = RationalDampingParam(
        s6=1.0, s8=0.78750002, a1=0.4289, a2=4.44070005, s9=0.0
    )

    def compute_d3_bj(atoms: Atoms) -> tuple[float, list[list[float]]]:
        disp = DispersionModel(
            atoms.numbers,
            atoms.positions / Bohr,
            atoms.cell.array / Bohr,
            atoms.pbc,
        )
        disp.set_realspace_cutoff(
            50.20216178 / Bohr, 30.0 / Bohr, 21.16708996 / Bohr
        )
        res = disp.get_dispersion(param, grad=True)
        e_d3 = float(res["energy"] * Hartree)
        f_d3 = (-res["gradient"] * Hartree / Bohr).astype(np.float64)
        return e_d3, f_d3.tolist()

    return compute_d3_bj


def _outcar_uses_ivdw12(outcar_path: Path) -> bool:
    """Check whether VASP OUTCAR / sibling INCAR enabled DFT-D3(BJ) (`IVDW = 12`)."""
    incar = outcar_path.parent / "INCAR"
    if incar.is_file():
        for line in incar.read_text(encoding="latin1", errors="ignore").splitlines():
            clean = line.split("#")[0].split("!")[0]
            if "IVDW" in clean and "=" in clean:
                rhs = clean.split("=", 1)[1].strip().split()[0]
                return rhs in ("12", "11")
    with outcar_path.open("r", encoding="latin1", errors="ignore") as fp:
        for _ in range(1500):
            line = fp.readline()
            if not line:
                break
            if "IVDW" in line and "=" in line:
                toks = line.split("=")[1].split()
                if toks and toks[0] in ("12", "11"):
                    return True
    return False


def _ingest_hydride_suite(
    suite_dir: Path,
    out_base: Path,
    val_groups: set[str],
    test_groups: set[str],
    seen_hashes: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    idx_file = suite_dir / "suite_index.json"
    if not idx_file.is_file():
        return [], dict(status="missing_suite_index", active_frames=0)

    suite = json.loads(idx_file.read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = []
    skipped_incomplete = 0
    for item in suite:
        g_name = item["group"]
        sub = item["sub"]
        run_dir = suite_dir / "groups" / g_name / sub
        outcar = run_dir / "OUTCAR"
        if not outcar.is_file():
            skipped_incomplete += 1
            continue
        frs = read_vasp_trajectory_frames(outcar, index="-1")
        if not frs:
            skipped_incomplete += 1
            continue
        gh = geometry_sha256(frs[0]["atoms"])
        split = (
            "test"
            if g_name in test_groups
            else ("val" if g_name in val_groups else item.get("split", "train"))
        )
        seen_hashes[gh] = split

        rec: dict[str, Any] = dict(
            id=f"hyd3d_{item['id']}",
            domain="hydride_3d",
            outcar=_rel_or_abs(outcar, out_base),
            frame="-1",
            split=split,
        )
        if item.get("ref_id"):
            rec["ref_id"] = f"hyd3d_{item['ref_id']}"
        if item.get("write_chgcar"):
            chg = (
                run_dir / "CHGCAR.gz"
                if (run_dir / "CHGCAR.gz").is_file()
                else (run_dir / "CHGCAR")
            )
            pot = suite_dir / "groups" / g_name / "POTCAR"
            if chg.is_file() and pot.is_file():
                rec["chgcar"] = _rel_or_abs(chg, out_base)
                rec["potcar"] = _rel_or_abs(pot, out_base)
            dos = run_dir / "DOSCAR"
            if dos.is_file():
                rec["doscar"] = _rel_or_abs(dos, out_base)
        entries.append(rec)

    return entries, dict(
        status="ok" if entries else "awaiting_vasp_outputs",
        active_frames=len(entries),
        skipped_incomplete=skipped_incomplete,
        val_groups=sorted(val_groups),
        test_groups=sorted(test_groups),
    )


def _ingest_eqv3_mix_pbe(
    cdw_root: Path,
    out_base: Path,
    seen_hashes: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data_dir = cdw_root / "hchain_tubes" / "datasets" / "benchmark" / "eqv3_mix" / "data"
    split_files = [
        ("train", data_dir / "mixed_train.extxyz"),
        ("val", data_dir / "validation.extxyz"),
        ("test", data_dir / "heldout.extxyz"),
    ]
    if not all(p.is_file() for _, p in split_files):
        return [], dict(status="missing_eqv3_mix_files", active_frames=0)

    entries: list[dict[str, Any]] = []
    by_metric: dict[str, Counter] = {}
    for split, fpath in split_files:
        rel_p = _rel_or_abs(fpath, out_base)
        for f_idx, atoms in enumerate(iread(str(fpath), index=":")):
            gh = geometry_sha256(atoms)
            if gh in seen_hashes and seen_hashes[gh] != split:
                raise ValueError(
                    f"Cross-split geometry collision in {fpath.name}[{f_idx}]: "
                    f"already assigned to {seen_hashes[gh]!r}, got {split!r}"
                )
            seen_hashes[gh] = split
            uid = str(atoms.info.get("uid", f"{split}_{f_idx:04d}"))
            metric = str(atoms.info.get("metric", "pbe_force"))
            by_metric.setdefault(split, Counter())[metric] += 1
            entries.append(
                dict(
                    id=f"pbe_{metric}_{uid}",
                    domain="eqv3_mix_pbe",
                    sub_domain=metric,
                    outcar=rel_p,
                    frame=str(f_idx),
                    include_energy=False,
                    include_stress=False,
                    split=split,
                )
            )
    return entries, dict(
        status="ok",
        active_frames=len(entries),
        by_split_and_metric={k: dict(v) for k, v in by_metric.items()},
    )


def _ingest_confined_vasp_tubes(
    cdw_root: Path,
    out_base: Path,
    compute_d3_bj,
    seen_hashes: dict[str, str],
    thincnt_chgcar_dir: Path | None = None,
    bnh4_chgcar_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Ingest completed VASP confined-hydrogen runs (`thin_cnt` & `bn_h4_wall/dft`), subtracting D3(BJ)."""
    entries: list[dict[str, Any]] = []
    stats = Counter()

    # Hold out 1 substituted/adatom case for val (`c6_B2`) and 1 adatom case (`Sc`) + `bnh4_La` for val/test
    case_splits = {
        "thincnt_c6_C": "train",
        "thincnt_c6_N2": "train",
        "thincnt_c6_N4_continue": "train",
        "thincnt_c6_B2": "val",
        "thincnt_adatom_Ca": "train",
        "thincnt_adatom_Li": "train",
        "thincnt_adatom_La": "train",
        "thincnt_adatom_Sc": "test",
        "bnh4_bare": "train",
        "bnh4_Ca": "train",
        "bnh4_Li": "train",
        "bnh4_Sc": "val",
        "bnh4_La": "test",
    }

    candidates: list[tuple[str, Path, Path | None]] = []
    thin_root = cdw_root / "hchain_tubes" / "thin_cnt"
    for sub_tag, rel_sub in [
        ("thincnt_c6_C", Path("dft/c6_C")),
        ("thincnt_c6_N2", Path("dft/c6_N2")),
        ("thincnt_c6_N4_continue", Path("dft/c6_N4_continue")),
        ("thincnt_c6_B2", Path("dft/c6_B2")),
        ("thincnt_adatom_Ca", Path("adatoms/dft/Ca")),
        ("thincnt_adatom_Li", Path("adatoms/dft/Li")),
        ("thincnt_adatom_La", Path("adatoms/dft/La")),
        ("thincnt_adatom_Sc", Path("adatoms/dft/Sc")),
    ]:
        rdir = thin_root / rel_sub
        rem_dir = (thincnt_chgcar_dir / rel_sub) if thincnt_chgcar_dir else None
        if (rdir / "OUTCAR").is_file():
            candidates.append((sub_tag, rdir, rem_dir))

    bn_root = cdw_root / "hchain_tubes" / "bn_h4_wall" / "dft"
    for donor in ("bare", "Ca", "Li", "Sc", "La"):
        rdir = bn_root / donor
        rem_dir = (bnh4_chgcar_dir / donor) if bnh4_chgcar_dir else None
        if (rdir / "OUTCAR").is_file():
            candidates.append((f"bnh4_{donor}", rdir, rem_dir))

    for tag, rdir, rem_dir in candidates:
        outcar = rdir / "OUTCAR"
        all_frs = read_vasp_trajectory_frames(outcar, index=":")
        if not all_frs:
            continue
        needs_d3 = _outcar_uses_ivdw12(outcar)
        if needs_d3 and compute_d3_bj is None:
            raise RuntimeError(
                f"Confined VASP run {outcar} uses IVDW=12 (PBE+D3(BJ)), "
                "but `dftd3` is unavailable to subtract dispersion forces onto pure PBE."
            )
        split = case_splits.get(tag, "train")
        # Take initial (step 0) and converged final (-1) frames to capture both high-force pairing & relaxed minimum
        pick_indices = sorted({0, len(all_frs) - 1})
        for f_i in pick_indices:
            fr = all_frs[f_i]
            if fr["forces"] is None:
                continue
            gh = geometry_sha256(fr["atoms"])
            if gh in seen_hashes:
                # Skip if already present in heldout/train
                continue
            seen_hashes[gh] = split

            is_final = f_i == len(all_frs) - 1
            rec: dict[str, Any] = dict(
                id=f"{tag}_step{f_i:03d}",
                domain="confined_tubes",
                outcar=_rel_or_abs(outcar, out_base),
                frame=str(f_i),
                include_energy=False,
                include_stress=False,
                split=split,
            )
            if needs_d3:
                e_d3, f_d3 = compute_d3_bj(fr["atoms"])
                rec["d3_energy_eV"] = e_d3
                rec["d3_forces_eV_A"] = f_d3
                stats["d3_subtracted_frames"] += 1

            if is_final:
                dos = rdir / "DOSCAR"
                if dos.is_file():
                    try:
                        from pxd_epc.vasp_io import read_doscar_fermi_dos

                        _ = read_doscar_fermi_dos(dos)
                        rec["doscar"] = _rel_or_abs(dos, out_base)
                        stats["with_doscar"] += 1
                    except ValueError:
                        pass
                for chg_root in [x for x in (rem_dir, rdir) if x is not None]:
                    chg = (
                        chg_root / "CHGCAR.gz"
                        if (chg_root / "CHGCAR.gz").is_file()
                        else (chg_root / "CHGCAR")
                    )
                    pot = chg_root / "POTCAR"
                    if chg.is_file() and pot.is_file():
                        rec["chgcar"] = _rel_or_abs(chg, out_base)
                        rec["potcar"] = _rel_or_abs(pot, out_base)
                        stats["with_chgcar"] += 1
                        break

            entries.append(rec)
            stats[f"split_{split}"] += 1

    return entries, dict(
        status="ok",
        active_frames=len(entries),
        details=dict(stats),
    )


def _ingest_nbse2_cdw(
    cdw_root: Path,
    out_base: Path,
    seen_hashes: dict[str, str],
    stripe288_chg30_dir: Path | None = None,
    monolayer3x3_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Ingest completed NbSe2 nanotube/monolayer frames + completed/pending `stripe288_chg30` & `3x3` CDW CHGCARs."""
    entries: list[dict[str, Any]] = []
    pilot_ext = cdw_root / "nbse2_eqv3_label_pilot" / "nbse2_tube_and_monolayer.extxyz"
    pilot_count = 0

    if pilot_ext.is_file():
        rel_p = _rel_or_abs(pilot_ext, out_base)
        pilot_frames = list(iread(str(pilot_ext), index=":"))
        for f_i, atoms in enumerate(pilot_frames):
            src = str(atoms.info.get("source", f"frame_{f_i:02d}"))
            step = atoms.info.get("ionic_step")
            sid = (
                f"nbse2_pilot_{src}_s{int(step):02d}"
                if step is not None
                else f"nbse2_pilot_{src}"
            )
            # Pair +/-0.025 A m11 displacements with 05_quench_0 reference; hold out late relax steps for val/test
            ref_id = None
            if src in ("06_m11_minus025A", "07_m11_plus025A"):
                ref_id = "nbse2_pilot_05_quench_0"
                split = "train"
            elif step is not None and int(step) in (11, 12):
                split = "val"
            elif step is not None and int(step) in (13, 14):
                split = "test"
            else:
                split = "train"

            gh = geometry_sha256(atoms)
            if gh in seen_hashes:
                continue
            seen_hashes[gh] = split
            rec: dict[str, Any] = dict(
                id=sid,
                domain="nbse2_cdw",
                sub_domain="pilot_144_and_1H",
                outcar=rel_p,
                frame=str(f_i),
                include_energy=False,  # ENCUT=350 eV pilot -> keep pure forces + paired Delta_F
                include_stress=False,
                split=split,
            )
            if ref_id is not None:
                rec["ref_id"] = ref_id
            entries.append(rec)
            pilot_count += 1

    # Check 288-atom stripe-CDW 30-CHGCAR (+/-u paired) batch
    chg30_local = cdw_root / "nbse2_stripe288_chg30_20261212"
    chg30_results_root = stripe288_chg30_dir or chg30_local
    # Pair-locked split across the 15 (+/-u) displacement pairs so +u and -u NEVER split across train/val/test!
    val_pairs = {7, 12}
    test_pairs = {2, 15}
    chg30_ready = 0
    chg30_pending: list[dict[str, Any]] = []

    manifest_csv = chg30_local / "manifest.csv"
    if manifest_csv.is_file():
        ref_dir = chg30_results_root / "ref"
        ref_ready = False
        ref_id = "nbse2_stripe288_ref"
        if (ref_dir / "OUTCAR").is_file() and (
            (ref_dir / "CHGCAR").is_file() or (ref_dir / "CHGCAR.gz").is_file()
        ) and (ref_dir / "POTCAR").is_file():
            chg_f = (
                ref_dir / "CHGCAR.gz"
                if (ref_dir / "CHGCAR.gz").is_file()
                else (ref_dir / "CHGCAR")
            )
            entries.append(
                dict(
                    id=ref_id,
                    domain="nbse2_cdw",
                    sub_domain="stripe288_chg30",
                    outcar=_rel_or_abs(ref_dir / "OUTCAR", out_base),
                    chgcar=_rel_or_abs(chg_f, out_base),
                    potcar=_rel_or_abs(ref_dir / "POTCAR", out_base),
                    include_energy=True,
                    include_stress=False,
                    split="train",
                )
            )
            ref_ready = True

        with manifest_csv.open("r", encoding="utf-8") as fp:
            for row in csv.DictReader(fp):
                s_num = row["sample"].strip()
                pair_id = int(row["pair"])
                fam = row["family"].strip()
                sgn = "plus" if int(row["sign"]) > 0 else "minus"
                split = (
                    "test"
                    if pair_id in test_pairs
                    else ("val" if pair_id in val_pairs else "train")
                )
                res_dir = chg30_results_root / s_num / "result"
                chg_p = (
                    res_dir / "CHGCAR.gz"
                    if (res_dir / "CHGCAR.gz").is_file()
                    else (res_dir / "CHGCAR")
                )
                out_p = res_dir / "OUTCAR"
                pot_p = (
                    res_dir / "POTCAR"
                    if (res_dir / "POTCAR").is_file()
                    else (chg30_results_root / "POTCAR")
                )
                if out_p.is_file() and chg_p.is_file() and pot_p.is_file():
                    rec = dict(
                        id=f"nbse2_stripe288_{s_num}_p{pair_id:02d}_{fam}_{sgn}",
                        domain="nbse2_cdw",
                        sub_domain="stripe288_chg30",
                        outcar=_rel_or_abs(out_p, out_base),
                        chgcar=_rel_or_abs(chg_p, out_base),
                        potcar=_rel_or_abs(pot_p, out_base),
                        include_energy=True,
                        include_stress=False,
                        split=split,
                    )
                    if ref_ready:
                        rec["ref_id"] = ref_id
                    entries.append(rec)
                    chg30_ready += 1
                else:
                    chg30_pending.append(
                        dict(
                            sample=s_num,
                            pair=pair_id,
                            family=fam,
                            sign=sgn,
                            assigned_split=split,
                        )
                    )

    mono_ready = 0
    if monolayer3x3_dir is not None and monolayer3x3_dir.is_dir():
        for idx_sub, out_p in enumerate(sorted(monolayer3x3_dir.rglob("OUTCAR"))):
            sub_d = out_p.parent
            chg_p = (
                sub_d / "CHGCAR.gz"
                if (sub_d / "CHGCAR.gz").is_file()
                else (sub_d / "CHGCAR")
            )
            pot_p = (
                sub_d / "POTCAR"
                if (sub_d / "POTCAR").is_file()
                else (monolayer3x3_dir / "POTCAR")
            )
            split = "test" if idx_sub % 10 == 9 else ("val" if idx_sub % 10 == 8 else "train")
            rec = dict(
                id=f"nbse2_mono3x3_{sub_d.name}_{idx_sub:04d}",
                domain="nbse2_cdw",
                sub_domain="monolayer_3x3_cdw",
                outcar=_rel_or_abs(out_p, out_base),
                include_energy=True,
                include_stress=False,
                split=split,
            )
            if chg_p.is_file() and pot_p.is_file():
                rec["chgcar"] = _rel_or_abs(chg_p, out_base)
                rec["potcar"] = _rel_or_abs(pot_p, out_base)
            entries.append(rec)
            mono_ready += 1

    return entries, dict(
        status="ok",
        pilot_144_and_1H_active=pilot_count,
        stripe288_chg30_active=chg30_ready,
        stripe288_chg30_pending_count=len(chg30_pending),
        stripe288_pair_split=dict(
            val_pairs=sorted(val_pairs),
            test_pairs=sorted(test_pairs),
            train_pairs=sorted(set(range(1, 16)) - val_pairs - test_pairs),
        ),
        monolayer_3x3_active=mono_ready,
    )


def _quick_read_entry_atoms(
    entry: dict[str, Any],
    sub_base: Path,
    traj_cache: dict[str, list[Atoms]] | None = None,
) -> Atoms:
    """Fast header-only structure reader for deduplicating sub-manifest entries."""
    if entry.get("chgcar"):
        import gzip

        cpath = sub_base / entry["chgcar"]
        opener = gzip.open if cpath.suffix.lower() == ".gz" else open
        with opener(cpath, "rt", encoding="latin1") as fp:
            atoms, _ = _read_vasp_header_from_stream(fp, cpath)
        return atoms
    if entry.get("outcar") or entry.get("vasprun"):
        from ase.io import read as ase_read

        tpath = sub_base / (entry.get("outcar") or entry.get("vasprun"))
        f_str = str(entry.get("frame", "-1")).strip()
        if traj_cache is not None and f_str.lstrip("+-").isdigit():
            key = str(tpath.resolve())
            frs = traj_cache.get(key)
            if frs is None:
                loaded = ase_read(str(tpath), index=":")
                frs = [loaded] if isinstance(loaded, Atoms) else list(loaded)
                traj_cache[key] = frs
            return frs[int(f_str)]
        return ase_read(str(tpath), index=f_str)
    if entry.get("structure"):
        from ase.io import read as ase_read

        return ase_read(str(sub_base / entry["structure"]))
    raise ValueError(f"Entry {entry.get('id')!r} has no readable structure field")


def _ingest_public_databases(
    public_db_root: Path,
    out_base: Path,
    seen_hashes: dict[str, str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Merge verified public pure-PBE sub-manifests (MP CHGCAR, NIMS PhononDB, Alexandria 1D/2D)."""
    sub_specs = [
        ("mp_vasp_chgcar", public_db_root / "02_mp_vasp_chgcars" / "manifest_mp_chgcar.json"),
        ("nims_phonondb_pbe", public_db_root / "03_nims_phonondb_vasp" / "manifest_phonondb_pbe.json"),
        (
            "alexandria_lowdim_pbe",
            public_db_root / "04_alexandria_1d_2d_pbe" / "manifest_alexandria_lowdim.json",
        ),
    ]
    merged: list[dict[str, Any]] = []
    report: dict[str, Any] = {}

    for dom_name, mpath in sub_specs:
        if not mpath.is_file():
            report[dom_name] = dict(status="missing_manifest", path=str(mpath), active_frames=0)
            continue
        sub_base = mpath.parent
        raw_entries = json.loads(mpath.read_text(encoding="utf-8"))

        # Group paired entries (`ref_id`) together so a compound's ref + displaced supercells
        # always share one consistent split even if the equilibrium geometry appeared earlier
        # (including intra-manifest collisions regardless of entry ordering).
        ref_targets = {
            str(other["ref_id"]) for other in raw_entries if other.get("ref_id")
        }
        group_overrides: dict[str, str] = {}
        group_order: list[str] = []
        group_hashes: dict[str, list[str]] = {}
        group_default_split: dict[str, str] = {}
        entry_hashes: list[str] = []
        traj_cache: dict[str, list[Atoms]] = {}
        for item in raw_entries:
            atoms = _quick_read_entry_atoms(item, sub_base, traj_cache=traj_cache)
            gh = geometry_sha256(atoms)
            entry_hashes.append(gh)
            grp_key = str(item.get("ref_id") or item.get("id"))
            if grp_key not in group_hashes:
                group_order.append(grp_key)
                group_hashes[grp_key] = []
                group_default_split[grp_key] = str(item.get("split", "train"))
            elif not item.get("ref_id"):
                # Prefer the equilibrium parent's declared split as the group's default
                group_default_split[grp_key] = str(item.get("split", "train"))
            group_hashes[grp_key].append(gh)

        intra_seen: dict[str, str] = dict(seen_hashes)
        for grp_key in group_order:
            matched_split = next(
                (intra_seen[h] for h in group_hashes[grp_key] if h in intra_seen),
                None,
            )
            grp_split = matched_split if matched_split is not None else group_default_split[grp_key]
            group_overrides[grp_key] = grp_split
            for h in group_hashes[grp_key]:
                intra_seen.setdefault(h, grp_split)

        kept = 0
        skipped_dup = 0
        split_realigned = 0
        by_split: Counter[str] = Counter()

        for item, gh in zip(raw_entries, entry_hashes):
            has_density = bool(item.get("chgcar") or item.get("deform_npz"))
            item_id = str(item.get("id"))
            is_paired_group = bool(item.get("ref_id")) or (item_id in ref_targets)
            if gh in seen_hashes and not has_density and not is_paired_group:
                skipped_dup += 1
                continue

            grp_key = str(item.get("ref_id") or item_id)
            split = group_overrides.get(grp_key, seen_hashes.get(gh, str(item.get("split", "train"))))
            if split != item.get("split"):
                split_realigned += 1
            seen_hashes[gh] = split

            new_item = dict(item)
            new_item["split"] = split
            for path_key in ("outcar", "vasprun", "structure", "chgcar", "potcar", "deform_npz", "doscar"):
                if new_item.get(path_key):
                    new_item[path_key] = _rel_or_abs(sub_base / new_item[path_key], out_base)
            merged.append(new_item)
            kept += 1
            by_split[split] += 1

        report[dom_name] = dict(
            status="ok",
            active_frames=kept,
            skipped_exact_force_duplicates=skipped_dup,
            split_realigned_to_prevent_leakage=split_realigned,
            by_split=dict(by_split),
        )

    return merged, report


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(
        description="Build and precheck a unified multi-domain superconductor & nanoconfinement manifest for PxD-EPC"
    )
    ap.add_argument("-o", "--output", required=True, help="Output manifest JSON path")
    ap.add_argument(
        "--summary-out",
        default=None,
        help="Optional inventory & split audit report JSON path",
    )
    ap.add_argument(
        "--cdw-root",
        default=None,
        help="Path to Codex `CDW计算` workspace (containing `hchain_tubes`, `nbse2_*`)",
    )
    ap.add_argument(
        "--hydride-suite-dir",
        default=None,
        help="Optional VASP hydride suite root (containing `suite_index.json` and `groups/*/OUTCAR`)",
    )
    ap.add_argument(
        "--hydride-val-groups",
        nargs="+",
        default=["CaH6_185GPa"],
        help="Whole-group validation holdout for 3D hydride suite",
    )
    ap.add_argument(
        "--hydride-test-groups",
        nargs="+",
        default=["LaH10_225GPa"],
        help="Whole-group blind test holdout for 3D hydride suite",
    )
    ap.add_argument(
        "--thincnt-chgcar-dir",
        default=None,
        help="Optional remote/mirrored `hchain_thincnt_20261211` directory with CHGCAR + POTCAR",
    )
    ap.add_argument(
        "--bnh4-chgcar-dir",
        default=None,
        help="Optional remote/mirrored `bn_h4_wall/dft` directory with CHGCAR + POTCAR",
    )
    ap.add_argument(
        "--nbse2-stripe-chg30-dir",
        default=None,
        help="Optional remote/mirrored `nbse2_stripe288_chg30_20261212` directory with completed 640x640x60 CHGCARs",
    )
    ap.add_argument(
        "--nbse2-monolayer3x3-dir",
        default=None,
        help="Optional remote/mirrored 2D `3x3` monolayer CDW NbSe2 VASP directory",
    )
    ap.add_argument(
        "--public-db-root",
        default=None,
        help="Optional path to public pure-PBE databases root (containing 02_mp_vasp_chgcars, 03_nims_phonondb_vasp, 04_alexandria_1d_2d_pbe)",
    )
    ap.add_argument(
        "--verify-load",
        action="store_true",
        help="Parse every entry via `load_samples_from_manifest` and run `validate_samples_dataset`",
    )
    args = ap.parse_args(argv)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_base = out_path.parent

    cdw_root = Path(args.cdw_root) if args.cdw_root else None
    compute_d3_bj = _try_load_dftd3_calculator(cdw_root)

    seen_hashes: dict[str, str] = {}
    all_entries: list[dict[str, Any]] = []
    domain_reports: dict[str, Any] = {}

    if args.hydride_suite_dir:
        h_entries, h_rep = _ingest_hydride_suite(
            Path(args.hydride_suite_dir),
            out_base=out_base,
            val_groups=set(args.hydride_val_groups),
            test_groups=set(args.hydride_test_groups),
            seen_hashes=seen_hashes,
        )
        all_entries.extend(h_entries)
        domain_reports["hydride_3d"] = h_rep

    if cdw_root is not None:
        if not cdw_root.is_dir():
            raise FileNotFoundError(f"--cdw-root directory does not exist: {cdw_root}")
        pbe_entries, pbe_rep = _ingest_eqv3_mix_pbe(
            cdw_root, out_base=out_base, seen_hashes=seen_hashes
        )
        all_entries.extend(pbe_entries)
        domain_reports["eqv3_mix_pbe"] = pbe_rep

        tube_entries, tube_rep = _ingest_confined_vasp_tubes(
            cdw_root,
            out_base=out_base,
            compute_d3_bj=compute_d3_bj,
            seen_hashes=seen_hashes,
            thincnt_chgcar_dir=Path(args.thincnt_chgcar_dir)
            if args.thincnt_chgcar_dir
            else None,
            bnh4_chgcar_dir=Path(args.bnh4_chgcar_dir)
            if args.bnh4_chgcar_dir
            else None,
        )
        all_entries.extend(tube_entries)
        domain_reports["confined_tubes"] = tube_rep

        nb_entries, nb_rep = _ingest_nbse2_cdw(
            cdw_root,
            out_base=out_base,
            seen_hashes=seen_hashes,
            stripe288_chg30_dir=Path(args.nbse2_stripe_chg30_dir)
            if args.nbse2_stripe_chg30_dir
            else None,
            monolayer3x3_dir=Path(args.nbse2_monolayer3x3_dir)
            if args.nbse2_monolayer3x3_dir
            else None,
        )
        all_entries.extend(nb_entries)
        domain_reports["nbse2_cdw"] = nb_rep

    if args.public_db_root:
        pub_root = Path(args.public_db_root)
        if not pub_root.is_dir():
            raise FileNotFoundError(f"--public-db-root directory does not exist: {pub_root}")
        pub_entries, pub_rep = _ingest_public_databases(
            pub_root, out_base=out_base, seen_hashes=seen_hashes
        )
        all_entries.extend(pub_entries)
        domain_reports.update(pub_rep)

    if not all_entries:
        raise ValueError("Zero active samples discovered across all specified dataset roots.")

    out_path.write_text(
        json.dumps(all_entries, indent=2, allow_nan=False), encoding="utf-8"
    )

    split_counts = Counter(e["split"] for e in all_entries)
    domain_split = {
        dom: dict(Counter(e["split"] for e in all_entries if e.get("domain") == dom))
        for dom in sorted({str(e.get("domain")) for e in all_entries})
    }
    summary: dict[str, Any] = dict(
        manifest_path=str(out_path.resolve()),
        total_active_entries=len(all_entries),
        unique_geometries=len(seen_hashes),
        dftd3_available=bool(compute_d3_bj is not None),
        splits=dict(split_counts),
        by_domain_and_split=domain_split,
        domains=domain_reports,
    )

    if args.verify_load:
        loaded = load_samples_from_manifest(out_path)
        validate_samples_dataset(loaded)
        summary["verified_loaded_samples"] = len(loaded)
        summary["verified_total_atoms"] = int(sum(len(s.atoms) for s in loaded))
        summary["verified_with_forces"] = int(
            sum(1 for s in loaded if s.forces is not None)
        )
        summary["verified_with_chgcar"] = int(
            sum(1 for s in loaded if s.deform_density is not None)
        )
        summary["verified_with_dos_ef"] = int(
            sum(1 for s in loaded if s.dos_ef is not None)
        )
        summary["verified_paired_refs"] = int(
            sum(1 for s in loaded if s.ref_id is not None)
        )

    if args.summary_out:
        Path(args.summary_out).write_text(
            json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
        )

    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
