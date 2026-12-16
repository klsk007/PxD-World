"""Download, Filter, Harmonize, and Precheck Open Public Computational Databases for PxD-EPC.

Executes three modular pure-PBE database ingestion stages onto an external storage drive
(e.g. `G:\\antigravity\\PxD Bridge\\public_epc_databases`), keeping all training labels
strictly on a non-magnetic, non-Hubbard (`+U`-free) `GGA-PBE` baseline:

  1. `--stage supercon_mp`:
     - Builds an electron-phonon coupling (EPC) superconductor target catalog (`lambda`,
       `wlog[K]`, `Tc_AllenDynes`, `Tc_Eliashberg`) from Alexandria 2D & 3D DFPT shards
       (`01_supercon_epc_index/supercon_epc_catalog.csv`).
     - Streams Materials Project AWS OpenData (`2023-11-01/summary/` + `chgcars/` + `dos/`),
       strictly excludes magnetic and `MPRelaxSet` Hubbard `+U` systems, verifies PAW PBE
       valence electron conservation (`|Omega * <rho> - sum(ZVAL)| < 0.05 e`) against the
       local PAW radial SAD spline table, subtracts exact reciprocal-space `SAD` to emit
       `CHGCAR.gz` + `deform.npz` (+ matching static-run Fermi-level `dos_ef` when available),
       and validates `02_mp_vasp_chgcars/manifest_mp_chgcar.json`.

  2. `--stage phonondb`:
     - Downloads pure VASP PBE finite-displacement supercell datasets from NIMS MDR
       `phono3py_103compounds_fd_PBE`, extracts equilibrium reference supercells (`F = 0`)
       paired via `ref_id` with 1-atom (`0.03 A`) and 2-atom anharmonic displaced supercells
       for explicit `Delta_F` supervision, and validates
       `03_nims_phonondb_vasp/manifest_phonondb_pbe.json`.

  3. `--stage alexandria_lowdim`:
     - Downloads Alexandria 1D (`pbe_1d`) and 2D (`pbe_2d`) pure VASP PBE shards, filters
       strictly for non-magnetic, `+U`-free 1D chains/nanotubes/ribbons and 2D sheets
       (`B-C-N`, `TMD`, borides, electrides, hydrides, superconductors, and negative controls),
       exports `.extxyz` structures with exact site Hellmann-Feynman forces, and validates
       `04_alexandria_1d_2d_pbe/manifest_alexandria_lowdim.json`.
"""

from __future__ import annotations

import argparse
import bz2
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
import hashlib
import itertools
import json
import lzma
import math
import os
from pathlib import Path
import re
import time
from typing import Any
import urllib.request
import xml.etree.ElementTree as ET

from ase import Atoms
from ase.data import atomic_numbers, chemical_symbols
from ase.io import write as ase_write
import numpy as np
from scipy.interpolate import CubicSpline

from pxd_epc.graph import minimum_image_displacement
from pxd_epc.trainer import load_samples_from_manifest, validate_samples_dataset
from pxd_epc.vasp_io import atomic_superposition, write_chgcar

# Materials Project MPRelaxSet / Alexandria PBE Hubbard +U rule:
# +U is enabled iff (O or F is present) AND any element in _MP_HUBBARD_METALS is present.
_MP_HUBBARD_ANIONS = frozenset({"O", "F"})
_MP_HUBBARD_METALS = frozenset({"V", "Cr", "Mn", "Fe", "Co", "Ni", "Mo", "W"})
_FORBIDDEN_ELEMENTS = frozenset(
    {
        "He",
        "Ne",
        "Ar",
        "Kr",
        "Xe",
        "Rn",
        "Tc",
        "Pm",
        "Po",
        "At",
        "Fr",
        "Ra",
        "Ac",
        "Pa",
        "U",
        "Np",
        "Pu",
    }
)

# Canonical strong-EPC / phonon-mediated superconductors, CDW/Kohn-anomaly metals,
# cage/clathrate/borocarbide superconductors, and A15/B1 compounds.
CANONICAL_SUPERCON_FORMULAS = frozenset(
    {
        "MgB2",
        "AlB2",
        "NbB2",
        "ZrB2",
        "TiB2",
        "TaB2",
        "HfB2",
        "ScB2",
        "YB2",
        "MoB2",
        "WB2",
        "LaB6",
        "YB6",
        "CaB6",
        "SrB6",
        "Nb3Sn",
        "V3Si",
        "Nb3Ge",
        "V3Ga",
        "Nb3Al",
        "Nb3Ga",
        "V3Sn",
        "Cr3Si",
        "Mo3Si",
        "Mo3Ge",
        "NbN",
        "VN",
        "TiN",
        "ZrN",
        "HfN",
        "TaN",
        "MoN",
        "NbC",
        "TaC",
        "TiC",
        "ZrC",
        "HfC",
        "MoC",
        "WC",
        "VC",
        "CaC6",
        "SrC6",
        "BaC6",
        "YbC6",
        "LiC6",
        "Y2C3",
        "La2C3",
        "SrB3C3",
        "LaB3C3",
        "CaB3C3",
        "BaB3C3",
        "YB3C3",
        "BaSi6",
        "Ba8Si46",
        "BaBiO3",
        "BaPbO3",
        "LuNi2B2C",
        "YNi2B2C",
        "ScNi2B2C",
        "MgCNi3",
        "ZrV2",
        "HfV2",
        "LaRu2",
        "CsV3Sb5",
        "KV3Sb5",
        "RbV3Sb5",
        "NbSe2",
        "TaS2",
        "TaSe2",
        "NbS2",
        "NbTe2",
        "TaTe2",
        "TiSe2",
        "TiS2",
        "ZrTe2",
        "PdTe2",
        "PtTe2",
        "IrTe2",
        "SnTe",
        "PbTe",
        "La3In",
        "Nb",
        "V",
        "Ta",
        "Pb",
        "Sn",
        "In",
        "Al",
        "Zn",
        "Ga",
        "La",
        "Re",
    }
)

LOWDIM_AND_HYDRIDE_FORMULAS = frozenset(
    {
        "BN",
        "C",
        "SiC",
        "AlN",
        "GaN",
        "InN",
        "BC3",
        "B4C",
        "MoS2",
        "WS2",
        "MoSe2",
        "WSe2",
        "MoTe2",
        "WTe2",
        "ZrS2",
        "ZrSe2",
        "HfS2",
        "HfSe2",
        "SnS2",
        "SnSe2",
        "Ca2N",
        "Sr2N",
        "Ba2N",
        "Y2C",
        "Sc2C",
        "Ca2C",
        "LiH",
        "NaH",
        "KH",
        "RbH",
        "CsH",
        "MgH2",
        "CaH2",
        "SrH2",
        "BaH2",
        "ScH2",
        "YH2",
        "YH3",
        "LaH2",
        "LaH3",
        "TiH2",
        "ZrH2",
        "HfH2",
        "VH2",
        "NbH",
        "NbH2",
        "PdH",
        "AlH3",
        "GaH3",
        "SiH4",
    }
)

NEGATIVE_CONTROL_FORMULAS = frozenset(
    {
        "Si",
        "Ge",
        "BP",
        "BAs",
        "BSb",
        "AlP",
        "AlAs",
        "AlSb",
        "GaP",
        "GaAs",
        "InP",
        "InAs",
        "MgO",
        "CaO",
        "SrO",
        "BaO",
        "Al2O3",
        "SiO2",
        "TiO2",
        "ZrO2",
        "HfO2",
        "NaCl",
        "KCl",
        "LiF",
        "NaF",
        "KF",
        "CaF2",
        "MgF2",
        "BaF2",
        "Cu",
        "Ag",
        "Au",
        "Pt",
        "Pd",
        "Rh",
        "Ir",
        "Ru",
        "Os",
        "Be",
        "Mg",
        "Ca",
        "Sr",
        "Ba",
        "Sc",
        "Y",
    }
)

LOWDIM_PRIORITY_ELEMENTS = frozenset(
    {
        "H",
        "Li",
        "Be",
        "B",
        "C",
        "N",
        "Mg",
        "Al",
        "Si",
        "P",
        "S",
        "Ca",
        "Sc",
        "Ti",
        "V",
        "Ga",
        "Ge",
        "As",
        "Se",
        "Sr",
        "Y",
        "Zr",
        "Nb",
        "Mo",
        "Pd",
        "In",
        "Sn",
        "Sb",
        "Te",
        "Cs",
        "Ba",
        "La",
        "Hf",
        "Ta",
        "W",
        "Pt",
        "Pb",
        "Bi",
    }
)


def uses_mp_hubbard_u(elements: list[str] | set[str]) -> bool:
    el_set = set(elements)
    return bool(el_set & _MP_HUBBARD_ANIONS) and bool(el_set & _MP_HUBBARD_METALS)


def reduced_formula_from_counts(counts: dict[str, float]) -> str:
    int_counts = {el: int(round(float(v))) for el, v in counts.items() if float(v) > 0}
    g = 0
    for c in int_counts.values():
        g = math.gcd(g, c)
    g = max(g, 1)
    parts = []
    for el in sorted(int_counts):
        c = int_counts[el] // g
        parts.append(f"{el}{c if c > 1 else ''}")
    return "".join(parts)


def reduced_formula_from_string(formula: str) -> str:
    tokens = re.findall(r"([A-Z][a-z]?)([0-9]*)", formula.strip())
    counts: dict[str, float] = defaultdict(float)
    for el, num in tokens:
        if el:
            counts[el] += float(int(num) if num else 1)
    if not counts:
        return formula.strip()
    return reduced_formula_from_counts(counts)


def deterministic_group_split(group_key: str) -> str:
    """Deterministic ~80/10/10 train/val/test split locked by group/chemsys key."""
    # Keep canonical MgB2 / BN / NbSe2 anchor chemistries in train so core physics is learned
    if group_key in {"B-Mg", "B-N", "Nb-Se", "C", "B-C-Sr", "B-C-La", "Nb-Sn", "Si-V"}:
        return "train"
    bucket = int(hashlib.md5(group_key.encode("utf-8")).hexdigest()[:8], 16) % 20
    if bucket in (0, 1):
        return "test"
    if bucket in (2, 3):
        return "val"
    return "train"


def _http_download(url: str, dest: Path, retries: int = 4, timeout: int = 45) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "PxD-EPC-Database-Builder/0.1"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(1 << 18)
                    if not chunk:
                        break
                    out.write(chunk)
            os.replace(tmp, dest)
            return dest
        except Exception as exc:
            last_err = exc
            time.sleep(1.2 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def _http_get_bytes(url: str, retries: int = 4, timeout: int = 35) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "PxD-EPC-Database-Builder/0.1"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed to GET {url} after {retries} attempts: {last_err}")


def _min_mic_distance(atoms: Atoms) -> float:
    n = len(atoms)
    if n == 0:
        return 0.0
    pos = np.asarray(atoms.positions, dtype=np.float64)
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    lat_norms = [float(np.linalg.norm(v)) for v in cell if np.linalg.norm(v) > 1e-6]
    min_d = min(lat_norms) if lat_norms else 99.0
    if n <= 1:
        return min_d
    ii, jj = np.triu_indices(n, k=1)
    disp = minimum_image_displacement(pos[ii], pos[jj], cell)
    pair_min = float(np.min(np.linalg.norm(disp, axis=1)))
    return min(min_d, pair_min)


def _rel_or_abs(target: Path, base_dir: Path) -> str:
    try:
        return os.path.relpath(target.resolve(), base_dir.resolve()).replace("\\", "/")
    except ValueError:
        return str(target.resolve()).replace("\\", "/")


# ---------------------------------------------------------------------------
# Stage 1A: Alexandria 2D & 3D Electron-Phonon Superconductor Catalog
# ---------------------------------------------------------------------------
def build_supercon_epc_catalog(
    db_root: Path, num_3d_shards: int = 6
) -> tuple[Path, set[str], dict[str, Any]]:
    out_dir = db_root / "01_supercon_epc_index"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "supercon_epc_catalog.csv"
    summary_path = out_dir / "supercon_epc_summary.json"
    if csv_path.is_file() and summary_path.is_file() and csv_path.stat().st_size > 0:
        high_epc_cached: set[str] = set()
        with csv_path.open("r", encoding="utf-8") as fp:
            for row in csv.DictReader(fp):
                lam = float(row["lambda_epc"])
                tc_ad = float(row["Tc_AllenDynes_mu010_K"])
                elems = str(row["chemsys"]).split("-")
                if (lam >= 0.70 or tc_ad >= 5.0) and not uses_mp_hubbard_u(elems):
                    high_epc_cached.add(str(row["reduced_formula"]))
        return csv_path, high_epc_cached, json.loads(summary_path.read_text(encoding="utf-8"))

    shard_specs: list[tuple[str, str, Path]] = []
    for idx in range(4):
        url = f"https://alexandria.icams.rub.de/data/pbesol_ph/2d/alexandria_ph_{idx:03d}.json.bz2"
        local = out_dir / f"alexandria_2d_ph_{idx:03d}.json.bz2"
        shard_specs.append(("2D", url, local))
    for idx in range(num_3d_shards):
        url = f"https://alexandria.icams.rub.de/data/pbesol_ph/3d/alexandria_ph_{idx:03d}.json.bz2"
        local = out_dir / f"alexandria_3d_ph_{idx:03d}.json.bz2"
        shard_specs.append(("3D", url, local))

    print(f"[Stage 1A] Downloading {len(shard_specs)} Alexandria 2D/3D EPC shards...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_http_download, url, local, 4, 90) for _, url, local in shard_specs]
        for fut in as_completed(futs):
            fut.result()

    rows: list[dict[str, Any]] = []
    high_epc_reduced_formulas: set[str] = set()
    total_scanned = 0
    for dim, _, local in shard_specs:
        with bz2.open(local, "rt", encoding="utf-8") as fp:
            entries = json.load(fp).get("entries", [])
        total_scanned += len(entries)
        for ent in entries:
            d = ent.get("data", {})
            if d.get("imag", True):
                continue
            tc = d.get("tc") or {}
            lam = float(tc.get("lambda") or 0.0)
            wlog = float(tc.get("wlog[K]") or 0.0)
            tc_ad_arr = tc.get("TcAllenDynes") or []
            tc_el_arr = tc.get("TcEliashberg") or []
            tc_ad = (
                float(tc_ad_arr[5])
                if (len(tc_ad_arr) > 5 and tc_ad_arr[5] is not None)
                else 0.0
            )
            tc_el = (
                float(tc_el_arr[5])
                if (len(tc_el_arr) > 5 and tc_el_arr[5] is not None)
                else 0.0
            )
            if lam < 0.25 and tc_ad < 0.5:
                continue
            elems = sorted({str(x) for x in (d.get("elements") or [])})
            formula = str(d.get("formula") or "")
            red_f = reduced_formula_from_string(formula)
            chemsys = "-".join(elems)
            rows.append(
                dict(
                    dim=dim,
                    mat_id=str(d.get("mat_id", ent.get("entry_id", ""))),
                    formula=formula,
                    reduced_formula=red_f,
                    chemsys=chemsys,
                    nsites=int(d.get("nsites") or 0),
                    lambda_epc=round(lam, 5),
                    wlog_K=round(wlog, 3),
                    Tc_AllenDynes_mu010_K=round(tc_ad, 3),
                    Tc_Eliashberg_mu010_K=round(tc_el, 3),
                )
            )
            if (lam >= 0.70 or tc_ad >= 5.0) and not uses_mp_hubbard_u(elems):
                high_epc_reduced_formulas.add(red_f)

    rows.sort(key=lambda r: (r["Tc_AllenDynes_mu010_K"], r["lambda_epc"]), reverse=True)
    with csv_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=[
                "dim",
                "mat_id",
                "formula",
                "reduced_formula",
                "chemsys",
                "nsites",
                "lambda_epc",
                "wlog_K",
                "Tc_AllenDynes_mu010_K",
                "Tc_Eliashberg_mu010_K",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = dict(
        shards_scanned=len(shard_specs),
        total_dfpt_entries_scanned=total_scanned,
        dynamically_stable_epc_entries=len(rows),
        by_dim=dict(Counter(r["dim"] for r in rows)),
        high_epc_lambda_ge_0p7_count=sum(1 for r in rows if r["lambda_epc"] >= 0.70),
        tc_ge_10K_count=sum(1 for r in rows if r["Tc_AllenDynes_mu010_K"] >= 10.0),
        unique_high_epc_pure_pbe_reduced_formulas=len(high_epc_reduced_formulas),
        top15_by_tc=rows[:15],
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[Stage 1A] Wrote {len(rows)} dynamically stable EPC superconductors to {csv_path} "
        f"({len(high_epc_reduced_formulas)} high-lambda pure-PBE formulas).",
        flush=True,
    )
    return csv_path, high_epc_reduced_formulas, summary


# ---------------------------------------------------------------------------
# Stage 1B: Materials Project Pure-PBE CHGCAR + Static DOS N(E_F) Dataset
# ---------------------------------------------------------------------------
def _list_mp_summary_keys() -> list[str]:
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    keys: list[str] = []
    for ne in (1, 2, 3):
        url = (
            "https://materialsproject-build.s3.amazonaws.com/"
            f"?list-type=2&prefix=collections/2023-11-01/summary/nelements={ne}/"
        )
        tree = ET.fromstring(_http_get_bytes(url, timeout=30))
        for c in tree.findall("s3:Contents", ns):
            k = c.find("s3:Key", ns).text
            if k and k.endswith(".jsonl.gz"):
                keys.append(k)
    # Include quaternary tetragonal I4/mmm (spg 139) for LuNi2B2C / YNi2B2C borocarbide superconductors
    keys.append("collections/2023-11-01/summary/nelements=4/symmetry_number=139.jsonl.gz")
    return sorted(set(keys))


def _scan_one_mp_summary_shard(key: str, chg_set: set[str]) -> list[dict[str, Any]]:
    url = f"https://materialsproject-build.s3.amazonaws.com/{key}"
    raw = gzip.decompress(_http_get_bytes(url, retries=4, timeout=45)).decode("utf-8")
    kept: list[dict[str, Any]] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if d.get("deprecated"):
            continue
        nsites = int(d.get("nsites") or 999)
        if nsites < 1 or nsites > 24:
            continue
        elems = [str(e) for e in (d.get("elements") or [])]
        if not elems or (set(elems) & _FORBIDDEN_ELEMENTS) or uses_mp_hubbard_u(elems):
            continue
        if bool(d.get("is_magnetic", True)):
            continue
        tot_mag = abs(float(d.get("total_magnetization") or 0.0))
        if tot_mag >= 0.02:
            continue
        ordering = str(d.get("ordering") or "NM")
        if ordering not in ("NM", "Unknown", "None", ""):
            continue

        task_ids = [str(t) for t in (d.get("task_ids") or [])]
        chg_hits = [t for t in task_ids if t in chg_set]
        if not chg_hits:
            continue
        chg_hit_set = set(chg_hits)

        dos_task_id = None
        dos_obj = d.get("dos") or {}
        if isinstance(dos_obj, dict):
            tot_dos = (dos_obj.get("total") or {}).get("1") or {}
            if isinstance(tot_dos, dict) and tot_dos.get("task_id"):
                dos_task_id = str(tot_dos["task_id"])

        chosen_task_id = None
        if dos_task_id and dos_task_id in chg_hit_set:
            chosen_task_id = dos_task_id
        if chosen_task_id is None:
            origin_map = {
                str(o.get("name")): str(o.get("task_id"))
                for o in (d.get("origins") or [])
                if isinstance(o, dict) and o.get("task_id")
            }
            for pref in ("electronic_structure", "structure", "energy"):
                cand_t = origin_map.get(pref)
                if cand_t in chg_hit_set:
                    chosen_task_id = cand_t
                    break
        if chosen_task_id is None:
            chosen_task_id = chg_hits[0]

        formula_pretty = str(d.get("formula_pretty") or "")
        kept.append(
            dict(
                material_id=str(d.get("material_id")),
                formula_pretty=formula_pretty,
                reduced_formula=reduced_formula_from_string(formula_pretty),
                chemsys=str(d.get("chemsys") or "-".join(sorted(elems))),
                elements=sorted(elems),
                nsites=nsites,
                energy_above_hull=float(
                    d.get("energy_above_hull") if d.get("energy_above_hull") is not None else 9.9
                ),
                band_gap=float(d.get("band_gap") or 0.0),
                is_metal=bool(d.get("is_metal", False)),
                spg_number=int((d.get("symmetry") or {}).get("number") or 0),
                chosen_task_id=chosen_task_id,
                dos_task_id=dos_task_id,
            )
        )
    return kept


def _build_sad_lookup(
    sad_table_path: Path, pp_json_path: Path
) -> tuple[dict[str, str], dict[str, list[tuple[str, float, CubicSpline]]]]:
    sad_raw = json.loads(sad_table_path.read_text(encoding="utf-8"))["entries"]
    pp_raw = json.loads(pp_json_path.read_text(encoding="utf-8"))

    default_pot: dict[str, str] = {}
    for el, info in pp_raw.items():
        p_str = str(info.get("path_pp", ""))
        parts = [p for p in p_str.replace("\\", "/").split("/") if p]
        if len(parts) >= 2:
            default_pot[el] = parts[-2]

    variants_by_el: dict[str, list[tuple[str, float, CubicSpline]]] = defaultdict(list)
    for pot_name, rec in sad_raw.items():
        base_el = pot_name.split("_")[0]
        m = re.match(r"^([A-Za-z]{1,2})", base_el)
        if not m:
            continue
        el = m.group(1)
        if el not in atomic_numbers:
            continue
        zval = float(rec["zval"])
        gmax = float(rec["gmax"])
        vals = np.asarray(rec["rho_g"], dtype=np.float64)
        if vals.size != 1000:
            continue
        sp = CubicSpline(
            np.arange(1001) * gmax / 1000.0,
            np.r_[vals, 0.0],
            bc_type=((1, 0.0), (1, 0.0)),
            extrapolate=False,
        )
        variants_by_el[el].append((pot_name, zval, sp))

    # Order each element's variants so pp.json default comes first, then plain symbol, then _pv/_sv/_d
    for el, vlist in variants_by_el.items():
        pref = default_pot.get(el, el)
        vlist.sort(key=lambda item: (0 if item[0] == pref else (1 if item[0] == el else 2), item[0]))
    return default_pot, variants_by_el


def _match_paw_splines_for_nelect(
    atoms: Atoms,
    target_nelect: float,
    variants_by_el: dict[str, list[tuple[str, float, CubicSpline]]],
    tol: float = 0.05,
) -> tuple[dict[int, CubicSpline], float, dict[str, str]] | None:
    counts = Counter(atoms.get_chemical_symbols())
    elems = sorted(counts)
    options_per_el = []
    for el in elems:
        vlist = variants_by_el.get(el)
        if not vlist:
            return None
        options_per_el.append(vlist)

    best_combo = None
    best_err = 1e9
    for combo in itertools.product(*options_per_el):
        ne = sum(item[1] * counts[el] for el, item in zip(elems, combo))
        err = abs(ne - target_nelect)
        if err < best_err:
            best_err = err
            best_combo = combo
            if err < 1e-3:
                break
    if best_combo is None or best_err > tol:
        return None

    splines: dict[int, CubicSpline] = {}
    chosen_pots: dict[str, str] = {}
    exact_nelect = 0.0
    for el, (pot_name, zval, sp) in zip(elems, best_combo):
        z = atomic_numbers[el]
        splines[z] = sp
        chosen_pots[el] = pot_name
        exact_nelect += zval * counts[el]
    return splines, float(exact_nelect), chosen_pots


def _atoms_from_pymatgen_dict(struct_dict: dict[str, Any]) -> Atoms:
    lat = np.asarray(struct_dict["lattice"]["matrix"], dtype=np.float64)
    rows = []
    for site in struct_dict["sites"]:
        el = str(site["species"][0]["element"])
        z = int(atomic_numbers[el])
        abc = [float(x) for x in site["abc"]]
        rows.append((z, abc))
    # Group contiguous species blocks so VASP5 CHGCAR headers stay compact and canonical
    rows.sort(key=lambda r: r[0])
    numbers = [r[0] for r in rows]
    scaled = np.asarray([r[1] for r in rows], dtype=np.float64)
    return Atoms(numbers=numbers, scaled_positions=scaled, cell=lat, pbc=True)


def _try_fetch_mp_dos_ef(task_id: str, expected_nelect: float, band_gap: float) -> float | None:
    url = f"https://materialsproject-parsed.s3.amazonaws.com/dos/{task_id}.json.gz"
    try:
        raw = _http_get_bytes(url, retries=2, timeout=25)
    except Exception:
        return None
    obj = json.loads(gzip.decompress(raw).decode("utf-8"))
    d = obj.get("data", obj)
    dens = d.get("densities") or {}
    if "1" not in dens or "-1" in dens:
        # Reject spin-polarized DOS to avoid any spin-channel ambiguity
        return None
    e = np.asarray(d.get("energies") or [], dtype=np.float64)
    dos_tot = np.asarray(dens["1"], dtype=np.float64)
    if e.ndim != 1 or e.size < 50 or dos_tot.shape != e.shape:
        return None
    ef = float(d["efermi"])
    if ef < float(e[0]) - 1e-3 or ef > float(e[-1]) + 1e-3:
        return None
    mask = e <= ef
    if int(np.sum(mask)) < 5:
        return None
    ne_int = float(np.trapezoid(dos_tot[mask], e[mask]))
    if abs(ne_int - expected_nelect) > max(1.75, 0.16 * expected_nelect):
        return None
    nef = float(np.interp(ef, e, dos_tot))
    if not math.isfinite(nef) or nef < 0.0:
        return None
    if band_gap > 0.30 and nef < 2e-2:
        nef = 0.0
    return round(nef, 6)


def _process_one_mp_candidate(
    cand: dict[str, Any],
    samples_dir: Path,
    variants_by_el: dict[str, list[tuple[str, float, CubicSpline]]],
) -> dict[str, Any]:
    mat_id = cand["material_id"]
    task_id = cand["chosen_task_id"]
    formula = cand["formula_pretty"]
    safe_tag = re.sub(r"[^A-Za-z0-9_-]+", "", f"{mat_id}_{formula}")
    s_dir = samples_dir / safe_tag
    chg_out = s_dir / "CHGCAR.gz"
    npz_out = s_dir / "deform.npz"
    meta_out = s_dir / "meta.json"

    if chg_out.is_file() and npz_out.is_file() and meta_out.is_file():
        return json.loads(meta_out.read_text(encoding="utf-8"))

    url = f"https://materialsproject-parsed.s3.amazonaws.com/chgcars/{task_id}.json.gz"
    raw_bytes = _http_get_bytes(url, retries=3, timeout=50)
    obj = json.loads(gzip.decompress(raw_bytes).decode("utf-8"))
    data_root = obj["data"]
    struct_dict = data_root["poscar"]["structure"]
    atoms = _atoms_from_pymatgen_dict(struct_dict)
    if _min_mic_distance(atoms) < 0.72:
        return dict(status="skip_short_bond", material_id=mat_id)

    vol = abs(float(np.linalg.det(atoms.cell.array)))
    v_rho = np.asarray(data_root["data"]["total"]["data"], dtype=np.float64)
    if v_rho.ndim != 3 or v_rho.size == 0 or v_rho.size > 180**3 or not np.isfinite(v_rho).all():
        return dict(status="skip_bad_grid", material_id=mat_id)

    total_rho = (v_rho / vol).astype(np.float32)
    chg_nelect = vol * float(np.mean(total_rho, dtype=np.float64))
    matched = _match_paw_splines_for_nelect(atoms, chg_nelect, variants_by_el, tol=0.05)
    if matched is None:
        return dict(
            status="skip_zval_mismatch",
            material_id=mat_id,
            formula=formula,
            chg_nelect=round(chg_nelect, 4),
        )
    splines, exact_nelect, chosen_pots = matched
    sad_rho = atomic_superposition(
        atoms.cell.array,
        atoms.get_scaled_positions(wrap=True),
        np.asarray(atoms.numbers, dtype=int),
        total_rho.shape,
        splines,
    )
    deform_rho = (total_rho - sad_rho).astype(np.float32)

    dos_ef = None
    if cand.get("dos_task_id") == task_id:
        dos_ef = _try_fetch_mp_dos_ef(task_id, exact_nelect, float(cand.get("band_gap", 0.0)))

    s_dir.mkdir(parents=True, exist_ok=True)
    write_chgcar(
        chg_out,
        atoms,
        total_rho,
        comment=f"MP pure-PBE {mat_id} ({formula}) task={task_id}",
    )
    np.savez_compressed(
        npz_out,
        deformation_density=deform_rho,
        nelect=np.float64(exact_nelect),
    )

    meta = dict(
        status="ok",
        material_id=mat_id,
        task_id=task_id,
        formula=formula,
        reduced_formula=cand["reduced_formula"],
        chemsys=cand["chemsys"],
        category=cand["category"],
        nsites=len(atoms),
        grid_shape=list(total_rho.shape),
        nelect=exact_nelect,
        chg_nelect=round(chg_nelect, 6),
        dos_ef=dos_ef,
        chosen_pots=chosen_pots,
        chgcar_path=str(chg_out),
        deform_npz_path=str(npz_out),
    )
    meta_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def build_mp_chgcar_dataset(
    db_root: Path,
    pp_json_path: Path,
    high_epc_formulas: set[str],
    target_total: int = 220,
) -> dict[str, Any]:
    mp_dir = db_root / "02_mp_vasp_chgcars"
    samples_dir = mp_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    chg_index_path = mp_dir / "mp_chgcars_index.txt"
    sad_table_path = mp_dir / "paw_pbe_sad_table.json"
    if not chg_index_path.is_file() or not sad_table_path.is_file():
        raise FileNotFoundError(
            f"Expected {chg_index_path} and {sad_table_path} to exist in {mp_dir}"
        )

    chg_set = set(chg_index_path.read_text(encoding="utf-8").split())
    _, variants_by_el = _build_sad_lookup(sad_table_path, pp_json_path)
    supported_els = set(variants_by_el)

    cand_cache = mp_dir / "mp_pure_pbe_candidates.jsonl"
    if not cand_cache.is_file() or cand_cache.stat().st_size == 0:
        keys = _list_mp_summary_keys()
        print(
            f"[Stage 1B] Streaming {len(keys)} MP 2023-11-01 summary shards to filter pure-PBE CHGCAR candidates...",
            flush=True,
        )
        all_cands: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = {pool.submit(_scan_one_mp_summary_shard, k, chg_set): k for k in keys}
            done = 0
            for fut in as_completed(futs):
                all_cands.extend(fut.result())
                done += 1
                if done % 100 == 0 or done == len(keys):
                    print(
                        f"  scanned {done}/{len(keys)} shards -> {len(all_cands)} pure-PBE candidates",
                        flush=True,
                    )
        all_cands.sort(key=lambda c: (c["energy_above_hull"], c["nsites"], c["material_id"]))
        with cand_cache.open("w", encoding="utf-8") as fp:
            for c in all_cands:
                fp.write(json.dumps(c) + "\n")
    else:
        print(f"[Stage 1B] Loading cached MP pure-PBE candidates from {cand_cache}...", flush=True)
        all_cands = [
            json.loads(line)
            for line in cand_cache.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    # Filter to elements covered by paw_pbe_sad_table.json and energy_above_hull <= 0.16 eV/atom
    usable = [
        c
        for c in all_cands
        if set(c["elements"]).issubset(supported_els) and c["energy_above_hull"] <= 0.16
    ]
    # Prefer entries whose DOS task_id == chosen_task_id, then lowest energy_above_hull
    usable.sort(
        key=lambda c: (
            0 if c.get("dos_task_id") == c.get("chosen_task_id") else 1,
            round(c["energy_above_hull"], 3),
            c["nsites"],
            c["material_id"],
        )
    )

    selected: list[dict[str, Any]] = []
    seen_mat: set[str] = set()
    formula_quota: Counter[str] = Counter()

    def _add_bucket(
        category: str,
        pred,
        limit: int,
        max_per_formula: int = 3,
    ):
        added = 0
        for cap in range(1, max_per_formula + 1):
            for c in usable:
                if added >= limit:
                    return
                mid = c["material_id"]
                rf = c["reduced_formula"]
                if mid in seen_mat or formula_quota[rf] >= cap:
                    continue
                if not pred(c):
                    continue
                c_copy = dict(c, category=category)
                selected.append(c_copy)
                seen_mat.add(mid)
                formula_quota[rf] += 1
                added += 1

    canon_red = {reduced_formula_from_string(f) for f in CANONICAL_SUPERCON_FORMULAS}
    lowdim_red = {reduced_formula_from_string(f) for f in LOWDIM_AND_HYDRIDE_FORMULAS}
    neg_red = {reduced_formula_from_string(f) for f in NEGATIVE_CONTROL_FORMULAS}

    _add_bucket(
        "sc_canonical",
        lambda c: c["reduced_formula"] in canon_red or c["formula_pretty"] in CANONICAL_SUPERCON_FORMULAS,
        limit=int(round(target_total * 0.22)),
        max_per_formula=3,
    )
    _add_bucket(
        "sc_alexandria_epc",
        lambda c: c["reduced_formula"] in high_epc_formulas and c["is_metal"],
        limit=int(round(target_total * 0.28)),
        max_per_formula=3,
    )
    _add_bucket(
        "lowdim_hosts_hydrides",
        lambda c: (
            c["reduced_formula"] in lowdim_red
            or c["formula_pretty"] in LOWDIM_AND_HYDRIDE_FORMULAS
            or ("H" in c["elements"] and set(c["elements"]).issubset(LOWDIM_PRIORITY_ELEMENTS))
        ),
        limit=int(round(target_total * 0.18)),
        max_per_formula=3,
    )
    _add_bucket(
        "neg_control",
        lambda c: (
            c["reduced_formula"] in neg_red
            or c["formula_pretty"] in NEGATIVE_CONTROL_FORMULAS
            or (not c["is_metal"] and c["band_gap"] >= 0.4)
        ),
        limit=int(round(target_total * 0.16)),
        max_per_formula=2,
    )
    _add_bucket(
        "sc_metallic_epc_pool",
        lambda c: (
            c["is_metal"]
            and set(c["elements"]).issubset(LOWDIM_PRIORITY_ELEMENTS)
            and bool(
                set(c["elements"])
                & {"B", "C", "N", "H", "Si", "P", "S", "Se", "Te", "Nb", "V", "Ta", "Mo", "W", "Ti", "Zr", "La", "Y", "Ca", "Sr", "Ba", "Mg", "Pd", "Pt", "Sn", "Sb", "Bi"}
            )
        ),
        limit=max(50, target_total - len(selected)),
        max_per_formula=3,
    )

    print(
        f"[Stage 1B] Selected {len(selected)} MP pure-PBE crystals across buckets "
        f"{dict(Counter(c['category'] for c in selected))}. Downloading CHGCAR + DOS & computing PAW SAD...",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    skip_reasons: Counter[str] = Counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {
            pool.submit(_process_one_mp_candidate, cand, samples_dir, variants_by_el): cand
            for cand in selected
        }
        done = 0
        for fut in as_completed(futs):
            cand = futs[fut]
            done += 1
            try:
                res = fut.result()
            except Exception as exc:
                skip_reasons[f"error:{type(exc).__name__}"] += 1
                continue
            if res.get("status") == "ok":
                results.append(res)
            else:
                skip_reasons[str(res.get("status", "skip_unknown"))] += 1
            if done % 25 == 0 or done == len(selected):
                print(
                    f"  processed {done}/{len(selected)} MP CHGCARs (ok={len(results)}, skipped={sum(skip_reasons.values())})",
                    flush=True,
                )

    results.sort(key=lambda r: (r["category"], r["chemsys"], r["material_id"]))
    manifest_path = mp_dir / "manifest_mp_chgcar.json"
    manifest_entries: list[dict[str, Any]] = []
    for r in results:
        split = deterministic_group_split(r["chemsys"])
        entry: dict[str, Any] = dict(
            id=f"mpchg_{r['material_id']}_{r['reduced_formula']}",
            domain="mp_vasp_chgcar",
            sub_domain=r["category"],
            chemsys=r["chemsys"],
            chgcar=_rel_or_abs(Path(r["chgcar_path"]), mp_dir),
            deform_npz=_rel_or_abs(Path(r["deform_npz_path"]), mp_dir),
            nelect=float(r["nelect"]),
            include_energy=False,
            include_stress=False,
            split=split,
        )
        if r.get("dos_ef") is not None:
            entry["dos_ef"] = float(r["dos_ef"])
        manifest_entries.append(entry)

    manifest_path.write_text(json.dumps(manifest_entries, indent=2), encoding="utf-8")
    loaded = load_samples_from_manifest(manifest_path)
    validate_samples_dataset(loaded)

    summary = dict(
        manifest_path=str(manifest_path),
        total_candidates_cached=len(all_cands),
        selected_attempted=len(selected),
        verified_ok=len(loaded),
        with_exact_dos_ef=sum(1 for s in loaded if s.dos_ef is not None),
        by_split=dict(Counter(e["split"] for e in manifest_entries)),
        by_category=dict(Counter(e["sub_domain"] for e in manifest_entries)),
        skip_reasons=dict(skip_reasons),
    )
    (mp_dir / "summary_mp_chgcar.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[Stage 1B] Verified {len(loaded)} MP CHGCAR samples -> {manifest_path}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Stage 2: NIMS phono3py_103compounds_fd_PBE Supercell Paired Delta_F Dataset
# ---------------------------------------------------------------------------
PREFERRED_PHONONDB_COMPOUNDS = [
    "wurtzite-BN",
    "zincblende-BN",
    "wurtzite-AlN",
    "wurtzite-GaN",
    "wurtzite-InN",
    "diamond-C",
    "diamond-Si",
    "diamond-Ge",
    "wurtzite-SiC",
    "zincblende-SiC",
    "zincblende-BP",
    "zincblende-BAs",
    "wurtzite-BP",
    "wurtzite-BAs",
    "zincblende-AlP",
    "zincblende-AlAs",
    "zincblende-GaP",
    "zincblende-GaAs",
    "zincblende-InP",
    "rocksalt-MgO",
    "rocksalt-CaO",
    "rocksalt-SrO",
    "rocksalt-BaO",
    "wurtzite-BeO",
    "wurtzite-ZnO",
    "wurtzite-ZnS",
    "zincblende-ZnSe",
    "wurtzite-CdS",
    "rocksalt-NaCl",
    "rocksalt-KCl",
    "rocksalt-LiF",
    "rocksalt-NaF",
]


def _parse_nims_pbe_readme(readme_text: str) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for line in readme_text.splitlines():
        if not line.strip().startswith("|") or "---" in line or "Compound name" in line:
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) < 3:
            continue
        comp = cols[0]
        m = re.search(r"\((https://mdr\.nims\.go\.jp/filesets/[^)]+/download)\)", cols[2])
        if comp and m:
            items.append((comp, m.group(1)))
    return items


def _extract_vec3(line: str) -> list[float]:
    lb = line.index("[")
    rb = line.index("]", lb)
    return [float(x) for x in line[lb + 1 : rb].split(",")]


def _parse_phono3py_supercell_and_displacements(
    xz_path: Path, max_displaced: int = 10
) -> tuple[Atoms, list[tuple[str, Atoms, np.ndarray]]]:
    """Preserve the two-value interface for callers that only need displacements."""
    ref_atoms, frames, _ = _parse_phono3py_with_equilibrium_forces(xz_path, max_displaced)
    return ref_atoms, frames


def _parse_phono3py_with_equilibrium_forces(
    xz_path: Path, max_displaced: int = 10
) -> tuple[Atoms, list[tuple[str, Atoms, np.ndarray]], np.ndarray]:
    """Stream-parse `supercell` and `displacement_pairs` from `phono3py_params.yaml.xz`."""
    with lzma.open(xz_path, "rt", encoding="utf-8") as fp:
        lines = fp.read().splitlines()

    n_lines = len(lines)
    i = 0
    # Locate top-level `supercell:`
    while i < n_lines and lines[i] != "supercell:":
        i += 1
    if i >= n_lines:
        raise ValueError(f"Missing top-level 'supercell:' in {xz_path}")
    i += 1

    lattice: list[list[float]] = []
    symbols: list[str] = []
    frac_coords: list[list[float]] = []

    while i < n_lines:
        line = lines[i]
        if line and not line.startswith(" ") and not line.startswith("-"):
            break
        s = line.strip()
        if s == "lattice:":
            lattice = [_extract_vec3(lines[i + 1]), _extract_vec3(lines[i + 2]), _extract_vec3(lines[i + 3])]
            i += 4
            continue
        if s.startswith("- symbol:"):
            sym = s.split(":", 1)[1].split("#")[0].strip()
            coord_line = lines[i + 1].strip()
            if not coord_line.startswith("coordinates:"):
                raise ValueError(f"Expected coordinates after symbol in {xz_path} at line {i + 1}")
            symbols.append(sym)
            frac_coords.append(_extract_vec3(coord_line))
            i += 2
            continue
        i += 1

    if len(lattice) != 3 or not symbols:
        raise ValueError(f"Incomplete supercell block in {xz_path}")

    ref_atoms = Atoms(
        symbols=symbols,
        scaled_positions=np.asarray(frac_coords, dtype=np.float64),
        cell=np.asarray(lattice, dtype=np.float64),
        pbc=True,
    )
    natoms = len(ref_atoms)

    # Locate top-level `displacement_pairs:` (or fallback `phonon_displacements:` if equal atom count)
    disp_start = None
    for idx_l, l_val in enumerate(lines):
        if l_val == "displacement_pairs:":
            disp_start = idx_l + 1
            break
    if disp_start is None:
        raise ValueError(f"Missing 'displacement_pairs:' in {xz_path}")

    one_atom_frames: list[tuple[str, Atoms, np.ndarray]] = []
    two_atom_frames: list[tuple[str, Atoms, np.ndarray]] = []
    eq_forces_samples: list[np.ndarray] = []

    i = disp_start
    cur_a1: int | None = None
    cur_d1: np.ndarray | None = None

    while i < n_lines:
        line = lines[i]
        if line and not line.startswith(" ") and not line.startswith("-"):
            break
        # Top-level 1-atom displacement entry: `- atom:    1` (indent 0)
        if line.startswith("- atom:"):
            cur_a1 = int(line.split(":", 1)[1].strip()) - 1
            i += 1
            if "[" in lines[i]:
                cur_d1 = np.asarray(_extract_vec3(lines[i]), dtype=np.float64)
            else:
                i += 1
                cur_d1 = np.asarray(_extract_vec3(lines[i]), dtype=np.float64)
            i += 1
            disp_id = int(lines[i].split(":", 1)[1].strip())
            i += 1  # `  forces:`
            if lines[i].strip() != "forces:":
                raise ValueError(f"Expected 'forces:' at line {i} in {xz_path}, got {lines[i]!r}")
            i += 1
            f_rows = [_extract_vec3(lines[i + k]) for k in range(natoms)]
            i += natoms
            f_arr = np.asarray(f_rows, dtype=np.float32)
            if f_arr.shape == (natoms, 3) and np.isfinite(f_arr).all():
                if float(np.linalg.norm(f_arr.sum(axis=0))) < 0.08:
                    disp_atoms = ref_atoms.copy()
                    pos = np.asarray(disp_atoms.positions, dtype=np.float64)
                    pos[cur_a1] = pos[cur_a1] + cur_d1
                    disp_atoms.set_positions(pos)
                    one_atom_frames.append((f"d1_id{disp_id:03d}", disp_atoms, f_arr))
            continue

        # Nested 2-atom paired entry: `  - atom:    ...` (indent 2)
        if line.startswith("  - atom:") and cur_a1 is not None and cur_d1 is not None:
            a2 = int(line.split(":", 1)[1].strip()) - 1
            i += 1
            while i < n_lines and not lines[i].strip().startswith("displacement:"):
                i += 1
            if "[" in lines[i]:
                d2 = np.asarray(_extract_vec3(lines[i]), dtype=np.float64)
            else:
                i += 1
                d2 = np.asarray(_extract_vec3(lines[i]), dtype=np.float64)
            i += 1
            disp_id = int(lines[i].split(":", 1)[1].strip())
            i += 1
            if lines[i].strip() == "forces:":
                i += 1
                if len(two_atom_frames) < max_displaced * 4 or (
                    a2 == cur_a1 and float(np.linalg.norm(cur_d1 + d2)) < 1e-6
                ):
                    f_rows = [_extract_vec3(lines[i + k]) for k in range(natoms)]
                    f_arr = np.asarray(f_rows, dtype=np.float32)
                    if f_arr.shape == (natoms, 3) and np.isfinite(f_arr).all():
                        if float(np.linalg.norm(f_arr.sum(axis=0))) < 0.08:
                            if a2 == cur_a1 and float(np.linalg.norm(cur_d1 + d2)) < 1e-6:
                                # Exact same-atom +u/-u cancellation recovers true DFT equilibrium
                                # residual forces F(0) (essential for non-centrosymmetric wurtzite cells).
                                eq_forces_samples.append(f_arr.astype(np.float64))
                            elif len(two_atom_frames) < max_displaced * 4:
                                disp_atoms = ref_atoms.copy()
                                pos = np.asarray(disp_atoms.positions, dtype=np.float64)
                                pos[cur_a1] = pos[cur_a1] + cur_d1
                                pos[a2] = pos[a2] + d2
                                disp_atoms.set_positions(pos)
                                two_atom_frames.append(
                                    (f"d2_id{disp_id:04d}", disp_atoms, f_arr)
                                )
                i += natoms
                if (
                    len(one_atom_frames) >= max_displaced
                    and len(two_atom_frames) >= max_displaced * 3
                    and eq_forces_samples
                ):
                    break
                continue
        i += 1

    eq_forces = (
        np.mean(eq_forces_samples, axis=0).astype(np.float64)
        if eq_forces_samples
        else np.zeros((natoms, 3), dtype=np.float64)
    )
    chosen: list[tuple[str, Atoms, np.ndarray]] = list(one_atom_frames[: max(4, max_displaced // 2)])
    need = max_displaced - len(chosen)
    if need > 0 and two_atom_frames:
        stride = max(1, len(two_atom_frames) // need)
        chosen.extend(two_atom_frames[::stride][:need])
    return ref_atoms, chosen[:max_displaced], eq_forces


def build_nims_phonondb_pbe_dataset(
    db_root: Path, max_compounds: int = 30, displaced_per_compound: int = 10
) -> dict[str, Any]:
    ph_dir = db_root / "03_nims_phonondb_vasp"
    raw_dir = ph_dir / "raw"
    xyz_dir = ph_dir / "extxyz"
    raw_dir.mkdir(parents=True, exist_ok=True)
    xyz_dir.mkdir(parents=True, exist_ok=True)

    readme_url = (
        "https://raw.githubusercontent.com/atztogo/phonondb/main/"
        "mdr/phono3py_103compounds_fd_PBE/README.md"
    )
    readme_path = ph_dir / "phono3py_103compounds_fd_PBE_README.md"
    _http_download(readme_url, readme_path)
    all_compounds = _parse_nims_pbe_readme(readme_path.read_text(encoding="utf-8"))
    by_name = dict(all_compounds)

    chosen_list: list[tuple[str, str]] = []
    for name in PREFERRED_PHONONDB_COMPOUNDS:
        if name in by_name and len(chosen_list) < max_compounds:
            chosen_list.append((name, by_name[name]))
    for name, url in all_compounds:
        if len(chosen_list) >= max_compounds:
            break
        if name not in {n for n, _ in chosen_list}:
            # Exclude any compound that could trigger +U if any existed
            formula_part = name.split("-", 1)[-1]
            elems = re.findall(r"[A-Z][a-z]?", formula_part)
            if not uses_mp_hubbard_u(elems):
                chosen_list.append((name, url))

    print(
        f"[Stage 2] Downloading & extracting {len(chosen_list)} NIMS pure-PBE supercell phonon datasets...",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(_http_download, url, raw_dir / f"{comp}_phono3py_params.yaml.xz", 4, 90)
            for comp, url in chosen_list
        ]
        for fut in as_completed(futs):
            fut.result()

    manifest_entries: list[dict[str, Any]] = []
    compound_stats: list[dict[str, Any]] = []
    for comp, _ in chosen_list:
        xz_path = raw_dir / f"{comp}_phono3py_params.yaml.xz"
        ref_atoms, disp_frames, eq_forces = _parse_phono3py_with_equilibrium_forces(
            xz_path, max_displaced=displaced_per_compound
        )
        if _min_mic_distance(ref_atoms) < 0.75 or not disp_frames:
            continue
        chemsys = "-".join(sorted(set(ref_atoms.get_chemical_symbols())))
        split = deterministic_group_split(f"ph3_{comp}")

        frames_to_write: list[Atoms] = []
        eq_frame = ref_atoms.copy()
        eq_frame.arrays["forces"] = np.asarray(eq_forces, dtype=np.float64)
        eq_frame.info["config_type"] = "phono3py_pbe_eq"
        frames_to_write.append(eq_frame)

        for tag, d_atoms, f_arr in disp_frames:
            fr = d_atoms.copy()
            fr.arrays["forces"] = np.asarray(f_arr, dtype=np.float64)
            fr.info["config_type"] = tag
            frames_to_write.append(fr)

        xyz_path = xyz_dir / f"{comp}.extxyz"
        ase_write(str(xyz_path), frames_to_write, format="extxyz")
        rel_xyz = _rel_or_abs(xyz_path, ph_dir)

        ref_id = f"nims_pbe_{comp}_eq"
        manifest_entries.append(
            dict(
                id=ref_id,
                domain="nims_phonondb_pbe",
                sub_domain=comp,
                chemsys=chemsys,
                outcar=rel_xyz,
                frame="0",
                include_energy=False,
                include_stress=False,
                split=split,
            )
        )
        for f_idx, (tag, _, _) in enumerate(disp_frames, start=1):
            manifest_entries.append(
                dict(
                    id=f"nims_pbe_{comp}_{tag}",
                    domain="nims_phonondb_pbe",
                    sub_domain=comp,
                    chemsys=chemsys,
                    outcar=rel_xyz,
                    frame=str(f_idx),
                    ref_id=ref_id,
                    include_energy=False,
                    include_stress=False,
                    split=split,
                )
            )
        compound_stats.append(
            dict(
                compound=comp,
                chemsys=chemsys,
                split=split,
                natoms_supercell=len(ref_atoms),
                frames=1 + len(disp_frames),
            )
        )

    manifest_path = ph_dir / "manifest_phonondb_pbe.json"
    manifest_path.write_text(json.dumps(manifest_entries, indent=2), encoding="utf-8")
    loaded = load_samples_from_manifest(manifest_path)
    validate_samples_dataset(loaded)

    summary = dict(
        manifest_path=str(manifest_path),
        compounds_ingested=len(compound_stats),
        verified_samples=len(loaded),
        paired_delta_f_samples=sum(1 for s in loaded if s.ref_id is not None),
        total_atoms=sum(len(s.atoms) for s in loaded),
        by_split=dict(Counter(e["split"] for e in manifest_entries)),
        compounds=compound_stats,
    )
    (ph_dir / "summary_phonondb_pbe.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"[Stage 2] Verified {len(loaded)} NIMS pure-PBE supercell phonon frames "
        f"({summary['paired_delta_f_samples']} paired Delta_F frames) -> {manifest_path}",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Stage 3: Alexandria 1D & 2D Pure VASP PBE Low-Dimensional Force Dataset
# ---------------------------------------------------------------------------
def _extract_alexandria_entry(
    ent: dict[str, Any], dim_tag: str
) -> dict[str, Any] | None:
    d = ent.get("data") or {}
    nsites = int(d.get("nsites") or 0)
    if nsites < 1 or nsites > 48:
        return None
    elems = [str(e) for e in (d.get("elements") or [])]
    if not elems or (set(elems) & _FORBIDDEN_ELEMENTS) or uses_mp_hubbard_u(elems):
        return None
    if abs(float(d.get("total_mag") or 0.0)) >= 1e-3:
        return None
    ehull = float(d.get("e_above_hull") if d.get("e_above_hull") is not None else 9.9)
    if ehull > 0.30:
        return None

    struct = ent.get("structure") or {}
    sites = struct.get("sites") or []
    if len(sites) != nsites:
        return None

    lat = np.asarray(struct["lattice"]["matrix"], dtype=np.float64)
    numbers: list[int] = []
    scaled: list[list[float]] = []
    forces: list[list[float]] = []

    for s in sites:
        el = str(s["species"][0]["element"])
        if el not in atomic_numbers:
            return None
        props = s.get("properties") or {}
        if abs(float(props.get("magmom") or 0.0)) >= 1e-2:
            return None
        f_vec = props.get("forces")
        if not isinstance(f_vec, list) or len(f_vec) != 3:
            return None
        fv = [float(x) for x in f_vec]
        if not all(math.isfinite(x) for x in fv):
            return None
        numbers.append(int(atomic_numbers[el]))
        scaled.append([float(x) for x in s["abc"]])
        forces.append(fv)

    f_arr = np.asarray(forces, dtype=np.float64)
    max_f = float(np.max(np.linalg.norm(f_arr, axis=1)))
    if max_f > 20.0:
        return None
    # Check acoustic sum rule / absence of corrupted forces
    if float(np.linalg.norm(f_arr.sum(axis=0))) > max(0.15, 0.02 * nsites):
        return None

    atoms = Atoms(
        numbers=numbers,
        scaled_positions=np.asarray(scaled, dtype=np.float64),
        cell=lat,
        pbc=True,
    )
    if _min_mic_distance(atoms) < 0.72:
        return None

    atoms.arrays["forces"] = f_arr
    mat_id = str(d.get("mat_id") or ent.get("entry_id"))
    formula = str(d.get("formula") or atoms.get_chemical_formula())
    chemsys = "-".join(sorted(set(elems)))
    el_set = set(elems)

    # Categorize low-dimensional physics relevance
    if el_set.issubset({"B", "C", "N", "H", "Si"}):
        bucket = f"{dim_tag}_bcn_h_tube_sheet"
    elif bool(el_set & {"S", "Se", "Te"}) and bool(
        el_set & {"Mo", "W", "Nb", "Ta", "Ti", "Zr", "Hf", "V", "Pd", "Pt", "Sn"}
    ):
        bucket = f"{dim_tag}_tmd_chalcogenide"
    elif "H" in el_set or "B" in el_set or (
        float(d.get("dos_ef") or 0.0) > 0.25 and el_set.issubset(LOWDIM_PRIORITY_ELEMENTS)
    ):
        bucket = f"{dim_tag}_supercon_hydride_metal"
    else:
        bucket = f"{dim_tag}_neg_control"

    atoms.info["mat_id"] = mat_id
    atoms.info["bucket"] = bucket
    return dict(
        mat_id=mat_id,
        dim=dim_tag,
        formula=formula,
        reduced_formula=reduced_formula_from_string(formula),
        chemsys=chemsys,
        bucket=bucket,
        ehull=ehull,
        max_f=max_f,
        nsites=nsites,
        atoms=atoms,
    )


def build_alexandria_lowdim_pbe_dataset(
    db_root: Path, target_1d: int = 2500, target_2d: int = 9500
) -> dict[str, Any]:
    import shutil

    ax_dir = db_root / "04_alexandria_1d_2d_pbe"
    raw_dir = ax_dir / "raw"
    xyz_dir = ax_dir / "extxyz"
    raw_dir.mkdir(parents=True, exist_ok=True)
    xyz_dir.mkdir(parents=True, exist_ok=True)

    a1d_bz2 = raw_dir / "alexandria_1d_000.json.bz2"
    a2d_0_bz2 = raw_dir / "alexandria_2d_000.json.bz2"
    a2d_1_bz2 = raw_dir / "alexandria_2d_001.json.bz2"
    print("[Stage 3] Ensuring Alexandria 1D & 2D pure-PBE shards are downloaded...", flush=True)
    _http_download(
        "https://alexandria.icams.rub.de/data/pbe_1d/alexandria_1d_000.json.bz2",
        a1d_bz2,
        retries=4,
        timeout=90,
    )
    _http_download(
        "https://alexandria.icams.rub.de/data/pbe_2d/alexandria_2d_000.json.bz2",
        a2d_0_bz2,
        retries=4,
        timeout=120,
    )
    _http_download(
        "https://alexandria.icams.rub.de/data/pbe_2d/alexandria_2d_001.json.bz2",
        a2d_1_bz2,
        retries=4,
        timeout=120,
    )

    def _select_from_shards(
        bz2_paths: list[Path], dim_tag: str, target_n: int
    ) -> list[dict[str, Any]]:
        cands: list[dict[str, Any]] = []
        for bp in bz2_paths:
            with bz2.open(bp, "rt", encoding="utf-8") as fp:
                entries = json.load(fp).get("entries", [])
            for ent in entries:
                rec = _extract_alexandria_entry(ent, dim_tag=dim_tag)
                if rec is not None:
                    cands.append(rec)
        # Prefer entries with non-zero residual Hellmann-Feynman forces & low hull energy
        cands.sort(
            key=lambda r: (
                0 if 0.005 <= r["max_f"] <= 12.0 else 1,
                round(r["ehull"], 3),
                r["nsites"],
                r["mat_id"],
            )
        )
        quotas = {
            f"{dim_tag}_bcn_h_tube_sheet": int(round(target_n * 0.25)),
            f"{dim_tag}_tmd_chalcogenide": int(round(target_n * 0.28)),
            f"{dim_tag}_supercon_hydride_metal": int(round(target_n * 0.32)),
            f"{dim_tag}_neg_control": int(round(target_n * 0.15)),
        }
        picked: list[dict[str, Any]] = []
        seen_id: set[str] = set()
        chemsys_cnt: Counter[str] = Counter()
        for b_name, q in quotas.items():
            cnt = 0
            for max_per_cs in (3, 10, 35, 200):
                for r in cands:
                    if cnt >= q:
                        break
                    if r["bucket"] != b_name or r["mat_id"] in seen_id:
                        continue
                    if chemsys_cnt[r["chemsys"]] >= max_per_cs:
                        continue
                    picked.append(r)
                    seen_id.add(r["mat_id"])
                    chemsys_cnt[r["chemsys"]] += 1
                    cnt += 1
                if cnt >= q:
                    break
        # Top up from remaining pure-PBE candidates if any narrow bucket had fewer items
        for r in cands:
            if len(picked) >= target_n:
                break
            if r["mat_id"] not in seen_id:
                picked.append(r)
                seen_id.add(r["mat_id"])
        return picked

    picked_1d = _select_from_shards([a1d_bz2], "1d", target_1d)
    picked_2d = _select_from_shards([a2d_0_bz2, a2d_1_bz2], "2d", target_2d)
    all_picked = picked_1d + picked_2d

    # Clean old single-file directories if present and pack into 6 HPC-friendly `.extxyz` shards
    for legacy_sub in ("1d", "2d"):
        leg_p = xyz_dir / legacy_sub
        if leg_p.is_dir():
            shutil.rmtree(leg_p)

    grouped_frames: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in all_picked:
        split = deterministic_group_split(f"alex_{r['chemsys']}")
        r["split"] = split
        grouped_frames[(r["dim"], split)].append(r)

    manifest_entries: list[dict[str, Any]] = []
    for (dim_tag, split), recs in sorted(grouped_frames.items()):
        shard_file = xyz_dir / f"packed_{dim_tag}_{split}.extxyz"
        ase_write(str(shard_file), [rec["atoms"] for rec in recs], format="extxyz")
        rel_p = _rel_or_abs(shard_file, ax_dir)
        for f_idx, rec in enumerate(recs):
            manifest_entries.append(
                dict(
                    id=f"alex_{rec['dim']}_{rec['mat_id']}",
                    domain="alexandria_lowdim_pbe",
                    sub_domain=rec["bucket"],
                    chemsys=rec["chemsys"],
                    outcar=rel_p,
                    frame=str(f_idx),
                    include_energy=False,
                    include_stress=False,
                    split=split,
                )
            )

    manifest_path = ax_dir / "manifest_alexandria_lowdim.json"
    manifest_path.write_text(json.dumps(manifest_entries, indent=2), encoding="utf-8")
    loaded = load_samples_from_manifest(manifest_path)
    validate_samples_dataset(loaded)

    summary = dict(
        manifest_path=str(manifest_path),
        selected_1d=len(picked_1d),
        selected_2d=len(picked_2d),
        verified_samples=len(loaded),
        total_atoms=sum(len(s.atoms) for s in loaded),
        by_split=dict(Counter(e["split"] for e in manifest_entries)),
        by_bucket=dict(Counter(e["sub_domain"] for e in manifest_entries)),
    )
    (ax_dir / "summary_alexandria_lowdim.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"[Stage 3] Verified {len(loaded)} Alexandria 1D+2D pure-PBE samples -> {manifest_path}",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Stage 4: Gauge-Invariant Pure-PBE Bloch Band Spectra for Wannier Head
# ---------------------------------------------------------------------------
# Unified 46-element Wannier orbital basis & active valence electron counts.
# Preserves 100% compatibility with Hyd81 (`H: s [1e]`, `S: spd [6e]`, `Ca: spd [2e]`, `La: spdf [9e]`),
# and guarantees `ZVAL_PAW - Z_wannier` is an exact non-negative even integer (`2 * n_semicore_bands`).
UNIFIED_WANNIER_SPECS: dict[str, tuple[tuple[int, ...], float]] = {
    "H": ((0,), 1.0),
    "Li": ((0, 1), 1.0),
    "Na": ((0, 1), 1.0),
    "K": ((0, 1), 1.0),
    "Rb": ((0, 1), 1.0),
    "Cs": ((0, 1), 1.0),
    "Be": ((0, 1), 2.0),
    "Mg": ((0, 1, 2), 2.0),
    "Ca": ((0, 1, 2), 2.0),
    "Sr": ((0, 1, 2), 2.0),
    "Ba": ((0, 1, 2), 2.0),
    "Sc": ((0, 1, 2), 3.0),
    "Y": ((0, 1, 2), 3.0),
    "La": ((0, 1, 2, 3), 9.0),
    "Ti": ((0, 1, 2), 4.0),
    "Zr": ((0, 1, 2), 4.0),
    "Hf": ((0, 1, 2), 4.0),
    "V": ((0, 1, 2), 5.0),
    "Nb": ((0, 1, 2), 5.0),
    "Ta": ((0, 1, 2), 5.0),
    "Cr": ((0, 1, 2), 6.0),
    "Mo": ((0, 1, 2), 6.0),
    "W": ((0, 1, 2), 6.0),
    "Ru": ((0, 1, 2), 8.0),
    "Os": ((0, 1, 2), 8.0),
    "Rh": ((0, 1, 2), 9.0),
    "Ir": ((0, 1, 2), 9.0),
    "Ni": ((0, 1, 2), 10.0),
    "Pd": ((0, 1, 2), 10.0),
    "Pt": ((0, 1, 2), 10.0),
    "Cu": ((0, 1, 2), 11.0),
    "Ag": ((0, 1, 2), 11.0),
    "Au": ((0, 1, 2), 11.0),
    "Zn": ((0, 1, 2), 12.0),
    "Cd": ((0, 1, 2), 12.0),
    "B": ((0, 1), 3.0),
    "Al": ((0, 1, 2), 3.0),
    "Ga": ((0, 1, 2), 3.0),
    "In": ((0, 1, 2), 3.0),
    "C": ((0, 1), 4.0),
    "Si": ((0, 1, 2), 4.0),
    "Ge": ((0, 1, 2), 4.0),
    "Sn": ((0, 1, 2), 4.0),
    "Pb": ((0, 1, 2), 4.0),
    "N": ((0, 1), 5.0),
    "P": ((0, 1, 2), 5.0),
    "As": ((0, 1, 2), 5.0),
    "Sb": ((0, 1, 2), 5.0),
    "Bi": ((0, 1, 2), 5.0),
    "O": ((0, 1), 6.0),
    "S": ((0, 1, 2), 6.0),
    "Se": ((0, 1, 2), 6.0),
    "Te": ((0, 1, 2), 6.0),
    "F": ((0, 1), 7.0),
    "Cl": ((0, 1, 2), 7.0),
    "Br": ((0, 1, 2), 7.0),
    "I": ((0, 1, 2), 7.0),
}

_SHELL_LABEL = {0: "s", 1: "p", 2: "d", 3: "f"}


def _wannier_counts_for_atoms(
    atoms: Atoms,
    paw_zval_by_el: dict[str, float],
) -> tuple[int, float, int] | None:
    """Return `(num_wann, nelect_wannier, n_semicore_bands)` or None if unsupported/inconsistent."""
    num_wann = 0
    nelect_w = 0.0
    nelect_paw = 0.0
    for sym in atoms.get_chemical_symbols():
        if sym not in UNIFIED_WANNIER_SPECS or sym not in paw_zval_by_el:
            return None
        shells, zw = UNIFIED_WANNIER_SPECS[sym]
        num_wann += sum(2 * ell + 1 for ell in shells)
        nelect_w += zw
        nelect_paw += paw_zval_by_el[sym]
    diff = nelect_paw - nelect_w
    diff_int = int(round(diff))
    if diff < -1e-3 or abs(diff - diff_int) > 1e-2 or (diff_int % 2) != 0:
        return None
    return num_wann, float(nelect_w), diff_int // 2


def _scan_one_mp_band_shard(key: str) -> list[dict[str, Any]]:
    url = f"https://materialsproject-build.s3.amazonaws.com/{key}"
    raw = gzip.decompress(_http_get_bytes(url, retries=4, timeout=45)).decode("utf-8")
    kept: list[dict[str, Any]] = []
    allowed_els = set(UNIFIED_WANNIER_SPECS)
    for line in raw.splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if d.get("deprecated"):
            continue
        nsites = int(d.get("nsites") or 999)
        if nsites < 1 or nsites > 20:
            continue
        elems = [str(e) for e in (d.get("elements") or [])]
        if not elems or not set(elems).issubset(allowed_els) or uses_mp_hubbard_u(elems):
            continue
        if bool(d.get("is_magnetic", True)) or abs(float(d.get("total_magnetization") or 0.0)) >= 0.02:
            continue
        bs = d.get("bandstructure") or {}
        if not isinstance(bs, dict):
            continue
        bs_task = None
        bs_mode = None
        for mode in ("setyawan_curtarolo", "hinuma", "latimer_munro"):
            info = bs.get(mode)
            if isinstance(info, dict) and info.get("task_id"):
                if str(info.get("magnetic_ordering") or "NM") in ("NM", "None", "Unknown"):
                    bs_task = str(info["task_id"])
                    bs_mode = mode
                    break
        if not bs_task:
            continue
        formula_pretty = str(d.get("formula_pretty") or "")
        kept.append(
            dict(
                material_id=str(d.get("material_id")),
                formula_pretty=formula_pretty,
                reduced_formula=reduced_formula_from_string(formula_pretty),
                chemsys=str(d.get("chemsys") or "-".join(sorted(elems))),
                elements=sorted(elems),
                nsites=nsites,
                energy_above_hull=float(
                    d.get("energy_above_hull") if d.get("energy_above_hull") is not None else 9.9
                ),
                band_gap=float(d.get("band_gap") or 0.0),
                is_metal=bool(d.get("is_metal", False)),
                bs_task_id=bs_task,
                bs_mode=bs_mode,
            )
        )
    return kept


def _process_one_mp_band_candidate(
    cand: dict[str, Any],
    npz_root: Path,
    default_paw_zval: dict[str, float],
) -> dict[str, Any]:
    mat_id = cand["material_id"]
    task_id = cand["bs_task_id"]
    formula = cand["formula_pretty"]
    split = deterministic_group_split(cand["chemsys"])
    safe_tag = re.sub(r"[^A-Za-z0-9_-]+", "", f"{mat_id}_{formula}")
    out_npz = npz_root / split / f"{safe_tag}.npz"
    out_meta = npz_root / split / f"{safe_tag}.json"
    if out_npz.is_file() and out_meta.is_file():
        return json.loads(out_meta.read_text(encoding="utf-8"))

    url = f"https://materialsproject-parsed.s3.amazonaws.com/bandstructures/{task_id}.json.gz"
    raw = _http_get_bytes(url, retries=3, timeout=35)
    obj = json.loads(gzip.decompress(raw).decode("utf-8"))
    bdata = obj.get("data", obj)
    if bool(bdata.get("is_spin_polarized", False)):
        return dict(status="skip_spin_polarized", material_id=mat_id)
    bands_dict = bdata.get("bands") or {}
    if "1" not in bands_dict or "-1" in bands_dict:
        return dict(status="skip_no_unpolarized_bands", material_id=mat_id)
    struct_dict = bdata.get("structure")
    if not isinstance(struct_dict, dict):
        return dict(status="skip_missing_structure", material_id=mat_id)

    atoms = _atoms_from_pymatgen_dict(struct_dict)
    if _min_mic_distance(atoms) < 0.72:
        return dict(status="skip_short_bond", material_id=mat_id)

    w_info = _wannier_counts_for_atoms(atoms, default_paw_zval)
    if w_info is None:
        return dict(status="skip_semicore_mismatch", material_id=mat_id)
    num_wann, nelect_w, n_semicore = w_info

    kpts = np.asarray(bdata.get("kpoints") or [], dtype=np.float32)
    # MP bands["1"] has shape (nbands, nkpts) -> transpose to (nkpts, nbands)
    eigs_raw = np.asarray(bands_dict["1"], dtype=np.float32)
    if eigs_raw.ndim != 2 or kpts.ndim != 2 or kpts.shape[1] != 3 or eigs_raw.shape[1] != kpts.shape[0]:
        return dict(status="skip_bad_band_shape", material_id=mat_id)
    eigs_kn = np.ascontiguousarray(eigs_raw.T)  # (Nk, Nb)
    if not np.isfinite(eigs_kn).all() or not np.isfinite(kpts).all():
        return dict(status="skip_nonfinite_bands", material_id=mat_id)
    if eigs_kn.shape[1] <= n_semicore + 1:
        return dict(status="skip_too_few_bands", material_id=mat_id)

    ef = float(bdata["efermi"])
    active_eigs = eigs_kn[:, n_semicore:]
    # Check injective Wannier subspace capacity up to E_F + 2.5 eV
    max_states_in_win = int(np.max(np.sum(active_eigs <= (ef + 2.5), axis=1)))
    if num_wann < max_states_in_win or max_states_in_win == 0:
        return dict(status="skip_capacity_or_empty_window", material_id=mat_id)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        numbers=np.asarray(atoms.numbers, dtype=np.int32),
        cell=np.asarray(atoms.cell.array, dtype=np.float64),
        scaled_positions=np.asarray(atoms.get_scaled_positions(wrap=True), dtype=np.float64),
        k_points=kpts,
        dft_eigs=active_eigs,
        fermi_eV=np.float64(ef),
        n_semicore_bands=np.int32(n_semicore),
        num_wann=np.int32(num_wann),
        nelect_wannier=np.float64(nelect_w),
    )
    rec = dict(
        status="ok",
        id=f"mpband_{mat_id}_{cand['reduced_formula']}",
        material_id=mat_id,
        bs_task_id=task_id,
        formula=formula,
        reduced_formula=cand["reduced_formula"],
        chemsys=cand["chemsys"],
        category=cand["category"],
        split=split,
        nsites=len(atoms),
        nkpts=int(kpts.shape[0]),
        nbands_active=int(active_eigs.shape[1]),
        n_semicore_bands=int(n_semicore),
        num_wann=int(num_wann),
        nelect_wannier=float(nelect_w),
        fermi_eV=round(ef, 6),
        band_npz=str(out_npz),
    )
    out_meta.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def build_mp_wannier_bands_dataset(
    db_root: Path,
    pp_json_path: Path,
    high_epc_formulas: set[str],
    target_bands: int = 4000,
) -> dict[str, Any]:
    wb_dir = db_root / "05_wannier_band_spectra"
    npz_root = wb_dir / "npz"
    npz_root.mkdir(parents=True, exist_ok=True)

    sad_table_path = db_root / "02_mp_vasp_chgcars" / "paw_pbe_sad_table.json"
    default_pot, variants_by_el = _build_sad_lookup(sad_table_path, pp_json_path)
    default_paw_zval: dict[str, float] = {}
    for el, vlist in variants_by_el.items():
        if vlist:
            default_paw_zval[el] = float(vlist[0][1])

    # Export unified WannierBasisSpec JSON (directly compatible with `WannierBasisSpec.from_dict`)
    basis_json = {
        "shells": {el: list(sh) for el, (sh, _) in sorted(UNIFIED_WANNIER_SPECS.items())},
        "valence_electrons": {el: zw for el, (_, zw) in sorted(UNIFIED_WANNIER_SPECS.items())},
        "fermi_aligned": False,
        "default_mp_paw_pots": {
            el: default_pot.get(el, el) for el in sorted(UNIFIED_WANNIER_SPECS) if el in default_paw_zval
        },
    }
    (wb_dir / "unified_wannier_basis_spec.json").write_text(
        json.dumps(basis_json, indent=2), encoding="utf-8"
    )

    cand_cache = wb_dir / "mp_pure_pbe_band_candidates.jsonl"
    if not cand_cache.is_file() or cand_cache.stat().st_size == 0:
        keys = _list_mp_summary_keys()
        print(
            f"[Stage 4] Scanning {len(keys)} MP summary shards for pure-PBE Kohn-Sham bandstructures...",
            flush=True,
        )
        all_cands: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = [pool.submit(_scan_one_mp_band_shard, k) for k in keys]
            for fut in as_completed(futs):
                all_cands.extend(fut.result())
        all_cands.sort(key=lambda c: (c["energy_above_hull"], c["nsites"], c["material_id"]))
        with cand_cache.open("w", encoding="utf-8") as fp:
            for c in all_cands:
                fp.write(json.dumps(c) + "\n")
    else:
        print(f"[Stage 4] Loading cached MP band candidates from {cand_cache}...", flush=True)
        all_cands = [
            json.loads(line)
            for line in cand_cache.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    usable = [c for c in all_cands if c["energy_above_hull"] <= 0.16]
    canon_red = {reduced_formula_from_string(f) for f in CANONICAL_SUPERCON_FORMULAS}
    lowdim_red = {reduced_formula_from_string(f) for f in LOWDIM_AND_HYDRIDE_FORMULAS}

    selected: list[dict[str, Any]] = []
    seen_mat: set[str] = set()
    formula_cnt: Counter[str] = Counter()

    def _pick(cat: str, pred, limit: int, max_per_f: int = 4):
        added = 0
        for cap in range(1, max_per_f + 1):
            for c in usable:
                if added >= limit:
                    return
                mid = c["material_id"]
                rf = c["reduced_formula"]
                if mid in seen_mat or formula_cnt[rf] >= cap:
                    continue
                if not pred(c):
                    continue
                selected.append(dict(c, category=cat))
                seen_mat.add(mid)
                formula_cnt[rf] += 1
                added += 1

    _pick(
        "sc_canonical_and_epc",
        lambda c: c["reduced_formula"] in canon_red or c["reduced_formula"] in high_epc_formulas,
        limit=int(round(target_bands * 0.35)),
        max_per_f=4,
    )
    _pick(
        "lowdim_hosts_and_hydrides",
        lambda c: c["reduced_formula"] in lowdim_red or "H" in c["elements"] or "B" in c["elements"],
        limit=int(round(target_bands * 0.25)),
        max_per_f=4,
    )
    _pick(
        "neg_control_gapped",
        lambda c: not c["is_metal"] and c["band_gap"] >= 0.3,
        limit=int(round(target_bands * 0.15)),
        max_per_f=2,
    )
    _pick(
        "metallic_fermi_surfaces",
        lambda c: c["is_metal"] and set(c["elements"]).issubset(LOWDIM_PRIORITY_ELEMENTS),
        limit=max(100, target_bands - len(selected)),
        max_per_f=4,
    )

    print(
        f"[Stage 4] Downloading & packaging {len(selected)} pure-PBE Bloch band spectra "
        f"{dict(Counter(c['category'] for c in selected))}...",
        flush=True,
    )
    ok_records: list[dict[str, Any]] = []
    skips: Counter[str] = Counter()
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [
            pool.submit(_process_one_mp_band_candidate, cand, npz_root, default_paw_zval)
            for cand in selected
        ]
        done = 0
        for fut in as_completed(futs):
            done += 1
            try:
                res = fut.result()
            except Exception as exc:
                skips[f"error:{type(exc).__name__}"] += 1
                continue
            if res.get("status") == "ok":
                ok_records.append(res)
            else:
                skips[str(res.get("status", "skip_unknown"))] += 1
            if done % 400 == 0 or done == len(selected):
                print(
                    f"  processed {done}/{len(selected)} bandstructures (ok={len(ok_records)}, skipped={sum(skips.values())})",
                    flush=True,
                )

    ok_records.sort(key=lambda r: (r["split"], r["category"], r["material_id"]))
    manifest_entries = []
    for r in ok_records:
        item = dict(r)
        item.pop("status", None)
        item["band_npz"] = _rel_or_abs(Path(r["band_npz"]), wb_dir)
        manifest_entries.append(item)

    manifest_path = wb_dir / "manifest_wannier_bands.json"
    manifest_path.write_text(json.dumps(manifest_entries, indent=2), encoding="utf-8")
    summary = dict(
        manifest_path=str(manifest_path),
        basis_spec_path=str(wb_dir / "unified_wannier_basis_spec.json"),
        total_band_candidates_cached=len(all_cands),
        attempted=len(selected),
        verified_band_spectra=len(manifest_entries),
        total_kpoints=sum(int(e["nkpts"]) for e in manifest_entries),
        by_split=dict(Counter(e["split"] for e in manifest_entries)),
        by_category=dict(Counter(e["category"] for e in manifest_entries)),
        skip_reasons=dict(skips),
    )
    (wb_dir / "summary_wannier_bands.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"[Stage 4] Packaged {len(manifest_entries)} pure-PBE Bloch band spectra -> {manifest_path}",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Stage 5: Stage Ready-to-Upload Supercomputer `num_iter = 0` Wannier Bundle
# ---------------------------------------------------------------------------
def _auto_kgrid(atoms: Atoms, target_dk: float = 0.22) -> tuple[int, int, int]:
    rec_lengths = np.linalg.norm(2.0 * np.pi * np.linalg.inv(atoms.cell.array).T, axis=1)
    lat_lengths = np.linalg.norm(atoms.cell.array, axis=1)
    kgrid = []
    for rl, ll in zip(rec_lengths, lat_lengths):
        if ll >= 18.0:
            kgrid.append(1)
        else:
            n = max(2, min(12, int(math.ceil(rl / target_dk))))
            if n % 2 == 1 and n > 3:
                n += 1
            kgrid.append(n)
    return (kgrid[0], kgrid[1], kgrid[2])


def _write_vasp_poscar(path: Path, atoms: Atoms, comment: str) -> list[str]:
    symbols: list[str] = []
    counts: list[int] = []
    for z_val, grp in itertools.groupby(atoms.numbers.tolist()):
        symbols.append(chemical_symbols[int(z_val)])
        counts.append(len(list(grp)))
    frac = atoms.get_scaled_positions(wrap=True)
    lines = [comment, "   1.00000000000000"]
    for row in atoms.cell.array:
        lines.append(f"  {row[0]:20.12f} {row[1]:20.12f} {row[2]:20.12f}")
    lines.append("  " + "  ".join(symbols))
    lines.append("  " + "  ".join(map(str, counts)))
    lines.append("Direct")
    for s in frac:
        lines.append(f"  {s[0]:16.12f} {s[1]:16.12f} {s[2]:16.12f}")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return symbols


def _write_w90_job_files(
    job_dir: Path,
    atoms: Atoms,
    species_order: list[str],
    chosen_pots: dict[str, str],
    num_wann: int,
    n_semicore_bands: int,
    is_nscf_from_chgcar: bool,
    chgcar_rel_source: str | None = None,
):
    job_dir.mkdir(parents=True, exist_ok=True)
    _write_vasp_poscar(job_dir / "POSCAR", atoms, comment=job_dir.name)
    kx, ky, kz = _auto_kgrid(atoms)
    (job_dir / "KPOINTS").write_text(
        f"Automatic Gamma-centered mesh\n0\nGamma\n {kx} {ky} {kz}\n 0 0 0\n",
        encoding="ascii",
    )
    nbands = max(num_wann + n_semicore_bands + 12, int(math.ceil((num_wann + n_semicore_bands) * 1.45)))
    if nbands % 4 != 0:
        nbands += 4 - (nbands % 4)
    incar_lines = [
        f"SYSTEM = {job_dir.name}",
        "ENCUT = 520.0",
        "PREC = Accurate",
        "EDIFF = 1E-7",
        "NELM = 120",
        "IBRION = -1",
        "NSW = 0",
        "ISPIN = 1",
        "ISMEAR = 1",
        "SIGMA = 0.20",
        "LREAL = .FALSE.",
        "ADDGRID = .TRUE.",
        "LASPH = .TRUE.",
        f"ICHARG = {11 if is_nscf_from_chgcar else 2}",
        f"NBANDS = {nbands}",
        "LWANNIER90 = .TRUE.",
        "LWRITE_MMN_AMN = .TRUE.",
        "LWAVE = .FALSE.",
        "LCHARG = .FALSE.",
    ]
    (job_dir / "INCAR").write_text("\n".join(incar_lines) + "\n", encoding="ascii")

    # Wannier90 zero-iteration (`num_iter = 0`) Lowdin spherical-harmonic template
    proj_lines = []
    for sym in species_order:
        shells, _ = UNIFIED_WANNIER_SPECS[sym]
        sh_str = ";".join(_SHELL_LABEL[ell] for ell in shells)
        proj_lines.append(f"  {sym}: {sh_str}")
    n_active_dft = nbands - n_semicore_bands
    win_lines = [
        f"num_bands = {n_active_dft}",
        f"num_wann = {num_wann}",
        "num_iter = 0",
        "dis_num_iter = 0",
        "write_hr = .true.",
        "write_xyz = .true.",
        "use_bloch_phases = .false.",
    ]
    if n_semicore_bands > 0:
        win_lines.append(
            f"exclude_bands = 1-{n_semicore_bands}" if n_semicore_bands > 1 else "exclude_bands = 1"
        )
    win_lines.append("begin projections")
    win_lines.extend(proj_lines)
    win_lines.append("end projections")
    (job_dir / "wannier90.win.template").write_text("\n".join(win_lines) + "\n", encoding="ascii")

    pot_list = [chosen_pots[sym] for sym in species_order]
    meta_payload: dict[str, Any] = dict(
        species_order=species_order,
        potcar_blocks=pot_list,
        kgrid=[kx, ky, kz],
        nbands_vasp=nbands,
        n_semicore_bands=n_semicore_bands,
        num_wann=num_wann,
        mode="nscf_icharg11" if is_nscf_from_chgcar else "scf_phonon_pair",
    )
    if chgcar_rel_source is not None:
        meta_payload["chgcar_gz_source"] = chgcar_rel_source
    (job_dir / "job_spec.json").write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")


def _generate_optical_and_strain_perturbations(
    ref_atoms: Atoms, seed_key: str, n_modes: int = 11
) -> list[tuple[str, Atoms]]:
    """Generate deterministic zero-COM optical displacements (+/-0.02 A) and +/-1% shear/axial strains."""
    rng = np.random.default_rng(
        int(hashlib.md5(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    )
    n = len(ref_atoms)
    out: list[tuple[str, Atoms]] = []

    if n >= 2:
        n_disp_pairs = min(4, max(1, (n_modes - 2) // 2))
        for m_i in range(n_disp_pairs):
            raw_u = rng.normal(size=(n, 3))
            raw_u -= raw_u.mean(axis=0, keepdims=True)
            max_norm = float(np.max(np.linalg.norm(raw_u, axis=1)))
            u_vec = (0.022 / max(max_norm, 1e-8)) * raw_u
            for sign_tag, sgn in (("p", 1.0), ("m", -1.0)):
                if len(out) >= n_modes:
                    break
                pert = ref_atoms.copy()
                pert.set_positions(pert.positions + sgn * u_vec)
                if _min_mic_distance(pert) >= 0.78:
                    out.append((f"opt{m_i + 1:02d}_{sign_tag}", pert))

    # Fill remaining slots with small volume-preserving / axial strains (+/-1.0%)
    strain_defs = [
        ("strain_xx_p", np.diag([1.01, 0.995, 0.995])),
        ("strain_xx_m", np.diag([0.99, 1.005, 1.005])),
        ("strain_zz_p", np.diag([0.995, 0.995, 1.01])),
        ("strain_zz_m", np.diag([1.005, 1.005, 0.99])),
        ("strain_xy_p", np.array([[1.0, 0.01, 0.0], [0.01, 1.0, 0.0], [0.0, 0.0, 1.0]])),
    ]
    frac = ref_atoms.get_scaled_positions(wrap=True)
    for stag, def_grad in strain_defs:
        if len(out) >= n_modes:
            break
        pert = ref_atoms.copy()
        new_cell = ref_atoms.cell.array @ def_grad.T
        pert.set_cell(new_cell, scale_atoms=False)
        pert.set_scaled_positions(frac)
        if _min_mic_distance(pert) >= 0.78:
            out.append((stag, pert))
    return out[:n_modes]


def prepare_hpc_wannier_export_bundle(
    db_root: Path,
    pp_json_path: Path,
    nscf_limit: int = 500,
    phonon_families: int = 55,
    modes_per_family: int = 11,
) -> dict[str, Any]:
    """Generate supercomputer-ready `num_iter = 0` VASP+Wannier90 job folders (zero local DFT runs!)."""
    from pxd_epc.vasp_io import _read_vasp_header_from_stream

    bundle_dir = db_root / "06_hpc_wannier_export_bundle"
    part_a_dir = bundle_dir / "partA_nscf_from_mp_chgcar"
    part_b_dir = bundle_dir / "partB_phonon_perturbed_pairs"
    part_a_dir.mkdir(parents=True, exist_ok=True)
    part_b_dir.mkdir(parents=True, exist_ok=True)

    mp_dir = db_root / "02_mp_vasp_chgcars"
    sad_table_path = mp_dir / "paw_pbe_sad_table.json"
    sad_entries = json.loads(sad_table_path.read_text(encoding="utf-8"))["entries"]
    paw_zval_by_pot = {k: float(v["zval"]) for k, v in sad_entries.items()}

    meta_files = sorted((mp_dir / "samples").glob("*/meta.json"))
    metas = [json.loads(p.read_text(encoding="utf-8")) for p in meta_files]
    metas = [m for m in metas if m.get("status") == "ok" and int(m.get("nsites", 99)) <= 16]

    # Prioritize canonical superconductors -> Alexandria high-lambda -> low-dim hosts/hydrides -> metallic EPC
    cat_rank = {
        "sc_canonical": 0,
        "sc_alexandria_epc": 1,
        "lowdim_hosts_hydrides": 2,
        "sc_metallic_epc_pool": 3,
        "neg_control": 4,
    }
    metas.sort(key=lambda m: (cat_rank.get(m.get("category", ""), 9), m["nsites"], m["material_id"]))

    part_a_jobs: list[dict[str, Any]] = []
    eligible_for_part_b: list[tuple[dict[str, Any], Atoms, list[str], int, int]] = []

    for m in metas:
        if len(part_a_jobs) >= nscf_limit:
            break
        chg_p = Path(m["chgcar_path"])
        if not chg_p.is_file():
            continue
        with gzip.open(chg_p, "rt", encoding="latin1") as fp:
            atoms, _ = _read_vasp_header_from_stream(fp, chg_p)
        chosen_pots: dict[str, str] = m["chosen_pots"]
        local_paw_zval = {
            el: paw_zval_by_pot[pot]
            for el, pot in chosen_pots.items()
            if pot in paw_zval_by_pot
        }
        w_info = _wannier_counts_for_atoms(atoms, local_paw_zval)
        if w_info is None:
            continue
        num_wann, nelect_w, n_semicore = w_info
        species_order = [
            chemical_symbols[int(z_val)]
            for z_val, _ in itertools.groupby(atoms.numbers.tolist())
        ]
        tag = f"{m['material_id']}_{m['reduced_formula']}"
        jdir = part_a_dir / tag
        rel_chg = _rel_or_abs(chg_p, jdir)
        _write_w90_job_files(
            jdir,
            atoms=atoms,
            species_order=species_order,
            chosen_pots=chosen_pots,
            num_wann=num_wann,
            n_semicore_bands=n_semicore,
            is_nscf_from_chgcar=True,
            chgcar_rel_source=rel_chg,
        )
        split = deterministic_group_split(m["chemsys"])
        part_a_jobs.append(
            dict(
                job_id=f"w90_nscf_{tag}",
                part="partA_nscf",
                job_dir=_rel_or_abs(jdir, bundle_dir),
                material_id=m["material_id"],
                formula=m["formula"],
                chemsys=m["chemsys"],
                category=m["category"],
                split=split,
                nsites=len(atoms),
                num_wann=num_wann,
                nelect_wannier=nelect_w,
                n_semicore_bands=n_semicore,
            )
        )
        if len(atoms) <= 12 and m.get("category") != "neg_control":
            eligible_for_part_b.append((m, atoms, species_order, num_wann, n_semicore))

    # Select diverse formulas for Part B (`1 ref + modes_per_family` perturbed SCF+W90 single points)
    part_b_jobs: list[dict[str, Any]] = []
    seen_b_formulas: set[str] = set()
    chosen_b_families = 0
    for m, ref_atoms, species_order, num_wann, n_semicore in eligible_for_part_b:
        if chosen_b_families >= phonon_families:
            break
        rf = m["reduced_formula"]
        if rf in seen_b_formulas:
            continue
        seen_b_formulas.add(rf)
        chosen_b_families += 1

        fam_tag = f"{m['material_id']}_{rf}"
        fam_dir = part_b_dir / fam_tag
        split = deterministic_group_split(m["chemsys"])
        ref_id = f"w90_ph_{fam_tag}_ref"

        # Equilibrium reference
        _write_w90_job_files(
            fam_dir / "ref",
            atoms=ref_atoms,
            species_order=species_order,
            chosen_pots=m["chosen_pots"],
            num_wann=num_wann,
            n_semicore_bands=n_semicore,
            is_nscf_from_chgcar=False,
        )
        part_b_jobs.append(
            dict(
                job_id=ref_id,
                part="partB_phonon_scf",
                family=fam_tag,
                cfg="ref",
                ref_id=None,
                job_dir=_rel_or_abs(fam_dir / "ref", bundle_dir),
                chemsys=m["chemsys"],
                split=split,
                nsites=len(ref_atoms),
                num_wann=num_wann,
                n_semicore_bands=n_semicore,
            )
        )
        for p_tag, p_atoms in _generate_optical_and_strain_perturbations(
            ref_atoms, seed_key=fam_tag, n_modes=modes_per_family
        ):
            _write_w90_job_files(
                fam_dir / p_tag,
                atoms=p_atoms,
                species_order=species_order,
                chosen_pots=m["chosen_pots"],
                num_wann=num_wann,
                n_semicore_bands=n_semicore,
                is_nscf_from_chgcar=False,
            )
            part_b_jobs.append(
                dict(
                    job_id=f"w90_ph_{fam_tag}_{p_tag}",
                    part="partB_phonon_scf",
                    family=fam_tag,
                    cfg=p_tag,
                    ref_id=ref_id,
                    job_dir=_rel_or_abs(fam_dir / p_tag, bundle_dir),
                    chemsys=m["chemsys"],
                    split=split,
                    nsites=len(p_atoms),
                    num_wann=num_wann,
                    n_semicore_bands=n_semicore,
                )
            )

    # Write HPC driver shell script (for hpc-cluster / Slurm clusters; never run locally)
    runner_sh = """#!/usr/bin/env bash
set -euo pipefail
# Supercomputer Batch Runner for Zero-Iteration (`num_iter = 0`) Equivariant Wannier90 Exports
# Compatible with Slurm / LSF / PBS clusters with VASP+Wannier90 binaries on PATH or via env vars.

POTCAR_ROOT="${POTCAR_ROOT:-potcar/PBE}"
VASP_W90_BIN="${VASP_W90_BIN:-vasp_std_w90}"
W90_BIN="${W90_BIN:-wannier90.x}"
NP_RANKS="${NP_RANKS:-16}"

run_one_job() {
  local jdir="$1"
  if [[ -f "${jdir}/WANNIER_DONE" ]]; then
    return 0
  fi
  pushd "${jdir}" >/dev/null

  # 1. Assemble POTCAR on HPC from potcar_blocks in job_spec.json
  python3 -c '
import gzip, json, os, shutil
from pathlib import Path
spec = json.loads(Path("job_spec.json").read_text())
pot_root = Path(os.environ["POTCAR_ROOT"])
with open("POTCAR", "wb") as out:
    for blk in spec["potcar_blocks"]:
        shutil.copyfileobj(open(pot_root / blk / "POTCAR", "rb"), out)
if spec.get("chgcar_gz_source") and not Path("CHGCAR").is_file():
    src = Path(spec["chgcar_gz_source"])
    with gzip.open(src, "rb") as fin, open("CHGCAR", "wb") as fout:
        shutil.copyfileobj(fin, fout)
'

  # 2. Prepare wannier90.win template -> VASP LWANNIER90 generates amn/mmn/eig & kpoint block -> wannier90.x (num_iter=0)
  cp -f wannier90.win.template wannier90.win
  mpirun -np "${NP_RANKS}" "${VASP_W90_BIN}" > vasp.stdout 2>&1
  # Ensure zero-iteration Lowdin flags remain present after VASP appends unit_cell_cart & kpoints
  grep -q "^write_hr" wannier90.win || echo "write_hr = .true." >> wannier90.win
  "${W90_BIN}" wannier90 > wannier90.stdout 2>&1
  test -s wannier90_hr.dat
  rm -f CHGCAR WAVECAR wannier90.mmn wannier90.amn
  date -Iseconds > WANNIER_DONE
  popd >/dev/null
}

TARGET_ROOT="${1:-partA_nscf_from_mp_chgcar}"
while IFS= read -r -d '' spec_file; do
  run_one_job "$(dirname "${spec_file}")"
done < <(find "${TARGET_ROOT}" -name "job_spec.json" -print0 | sort -z)
"""
    sh_path = bundle_dir / "run_hpc_wannier_export.sh"
    sh_path.write_text(runner_sh, encoding="utf-8", newline="\n")

    all_jobs = part_a_jobs + part_b_jobs
    index_path = bundle_dir / "hpc_wannier_jobs_index.json"
    index_path.write_text(json.dumps(all_jobs, indent=2), encoding="utf-8")

    summary = dict(
        bundle_dir=str(bundle_dir),
        runner_script=str(sh_path),
        jobs_index=str(index_path),
        partA_nscf_equilibrium_jobs=len(part_a_jobs),
        partB_phonon_families=chosen_b_families,
        partB_scf_perturbed_jobs=len(part_b_jobs),
        partB_paired_delta_H_jobs=sum(1 for j in part_b_jobs if j["ref_id"] is not None),
        total_staged_hpc_wannier_jobs=len(all_jobs),
        plus_existing_hyd81_on_hpc-cluster=63,
        grand_total_num_iter0_frames_when_exported=len(all_jobs) + 63,
        by_split=dict(Counter(j["split"] for j in all_jobs)),
    )
    (bundle_dir / "summary_hpc_wannier_bundle.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"[Stage 5] Staged {len(all_jobs)} supercomputer Wannier90 (num_iter=0) jobs "
        f"(Part A NSCF={len(part_a_jobs)}, Part B Phonon-Pairs={len(part_b_jobs)}) -> {bundle_dir}",
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(
        description="Fetch, filter, convert, and precheck public pure-PBE computational databases for PxD-EPC"
    )
    ap.add_argument(
        "--db-root",
        default=os.environ.get("PXD_PUBLIC_DB_ROOT", "public_epc_databases"),
        help="Target directory for public EPC databases",
    )
    ap.add_argument(
        "--pp-json",
        default=os.environ.get("PXD_PP_JSON", "pp.json"),
        help="Path to Materials Project PAW PBE pseudopotential mapping pp.json",
    )
    ap.add_argument(
        "--stage",
        choices=[
            "supercon_mp",
            "phonondb",
            "alexandria_lowdim",
            "wannier_bands",
            "prepare_hpc_wannier",
            "all",
        ],
        required=True,
        help="Which public database stage to execute",
    )
    ap.add_argument("--mp-target", type=int, default=1600)
    ap.add_argument("--phonondb-compounds", type=int, default=103)
    ap.add_argument("--phonondb-displaced", type=int, default=84)
    ap.add_argument("--alex-1d-target", type=int, default=2500)
    ap.add_argument("--alex-2d-target", type=int, default=9500)
    ap.add_argument("--bands-target", type=int, default=4000)
    ap.add_argument("--hpc-nscf-limit", type=int, default=500)
    ap.add_argument("--hpc-phonon-families", type=int, default=55)
    ap.add_argument("--hpc-modes-per-family", type=int, default=11)
    args = ap.parse_args(argv)

    db_root = Path(args.db_root)
    db_root.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}

    if args.stage in ("supercon_mp", "all"):
        _, high_epc_formulas, sc_rep = build_supercon_epc_catalog(db_root)
        mp_rep = build_mp_chgcar_dataset(
            db_root=db_root,
            pp_json_path=Path(args.pp_json),
            high_epc_formulas=high_epc_formulas,
            target_total=args.mp_target,
        )
        report["supercon_epc_catalog"] = sc_rep
        report["mp_vasp_chgcar"] = mp_rep

    if args.stage in ("phonondb", "all"):
        report["nims_phonondb_pbe"] = build_nims_phonondb_pbe_dataset(
            db_root=db_root,
            max_compounds=args.phonondb_compounds,
            displaced_per_compound=args.phonondb_displaced,
        )

    if args.stage in ("alexandria_lowdim", "all"):
        report["alexandria_lowdim_pbe"] = build_alexandria_lowdim_pbe_dataset(
            db_root=db_root,
            target_1d=args.alex_1d_target,
            target_2d=args.alex_2d_target,
        )

    if args.stage in ("wannier_bands", "all"):
        _, high_epc_formulas, _ = build_supercon_epc_catalog(db_root)
        report["mp_wannier_bands"] = build_mp_wannier_bands_dataset(
            db_root=db_root,
            pp_json_path=Path(args.pp_json),
            high_epc_formulas=high_epc_formulas,
            target_bands=args.bands_target,
        )

    if args.stage in ("prepare_hpc_wannier", "all"):
        report["hpc_wannier_export_bundle"] = prepare_hpc_wannier_export_bundle(
            db_root=db_root,
            pp_json_path=Path(args.pp_json),
            nscf_limit=args.hpc_nscf_limit,
            phonon_families=args.hpc_phonon_families,
            modes_per_family=args.hpc_modes_per_family,
        )

    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
