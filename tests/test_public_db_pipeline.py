"""Unit tests for public pure-PBE computational database filtering, phono3py parsing, and cross-source manifest merging."""

from __future__ import annotations

import importlib.util
import json
import lzma
from pathlib import Path
import sys

from ase import Atoms
from ase.io import write as ase_write
import numpy as np

from pxd_epc.trainer import load_samples_from_manifest, validate_samples_dataset
from pxd_epc.vasp_io import write_chgcar

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _load_script_module(script_name: str):
    path = _SCRIPTS_DIR / script_name
    spec = importlib.util.spec_from_file_location(script_name[:-3], path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_mp_hubbard_u_filter_and_phono3py_stream_parser(tmp_path: Path):
    fetch_mod = _load_script_module("fetch_public_epc_databases.py")

    # Non-Hubbard pure-PBE superconductors/hosts
    assert not fetch_mod.uses_mp_hubbard_u(["Mg", "B"])
    assert not fetch_mod.uses_mp_hubbard_u(["Ba", "Bi", "O"])
    assert not fetch_mod.uses_mp_hubbard_u(["Cs", "V", "Sb"])
    assert not fetch_mod.uses_mp_hubbard_u(["Mo", "S"])
    # MPRelaxSet Hubbard +U oxides/fluorides must be excluded
    assert fetch_mod.uses_mp_hubbard_u(["Fe", "O"])
    assert fetch_mod.uses_mp_hubbard_u(["La", "Ni", "O"])
    assert fetch_mod.uses_mp_hubbard_u(["Co", "F"])
    assert fetch_mod.uses_mp_hubbard_u(["Ba", "Mo", "O"])

    # Synthetic phono3py_params.yaml.xz with 1-atom and nested paired_with 2-atom displacements
    yaml_text = """phono3py:
  version: "3.3.1"
supercell:
  lattice:
  - [ 4.0000000000, 0.0000000000, 0.0000000000 ]
  - [ 0.0000000000, 4.0000000000, 0.0000000000 ]
  - [ 0.0000000000, 0.0000000000, 4.0000000000 ]
  points:
  - symbol: B
    coordinates: [ 0.0000000000, 0.0000000000, 0.0000000000 ]
  - symbol: N
    coordinates: [ 0.5000000000, 0.5000000000, 0.5000000000 ]
displacement_pairs:
- atom:    1
  displacement:
    [  0.0300000000,  0.0000000000,  0.0000000000 ]
  displacement_id: 1
  forces:
  - [ -0.6000000000,  0.0000000000,  0.0000000000 ]
  - [  0.6000000000,  0.0000000000,  0.0000000000 ]
  paired_with:
  - atom:    2
    pair_distance: 3.46410162
    displacement:
      [  0.0000000000, -0.0200000000,  0.0000000000 ]
    displacement_id: 2
    forces:
    - [ -0.5800000000, -0.2500000000,  0.0000000000 ]
    - [  0.5800000000,  0.2500000000,  0.0000000000 ]
"""
    xz_file = tmp_path / "synthetic_phono3py_params.yaml.xz"
    with lzma.open(xz_file, "wt", encoding="utf-8") as fp:
        fp.write(yaml_text)

    ref_atoms, frames = fetch_mod._parse_phono3py_supercell_and_displacements(
        xz_file, max_displaced=4
    )
    assert len(ref_atoms) == 2
    assert len(frames) == 2
    tag1, a1, f1 = frames[0]
    tag2, a2, f2 = frames[1]
    assert tag1 == "d1_id001"
    assert np.allclose(a1.positions[0], [0.03, 0.0, 0.0])
    assert np.allclose(a1.positions[1], [2.0, 2.0, 2.0])
    assert np.allclose(f1[0], [-0.6, 0.0, 0.0])
    assert tag2 == "d2_id0002"
    assert np.allclose(a2.positions[0], [0.03, 0.0, 0.0])
    assert np.allclose(a2.positions[1], [2.0, 1.98, 2.0])
    assert np.allclose(f2[1], [0.58, 0.25, 0.0])


def test_public_db_cross_source_dedup_and_split_realignment(tmp_path: Path):
    build_mod = _load_script_module("build_multidomain_epc_manifest.py")

    pub_root = tmp_path / "public_dbs"
    mp_dir = pub_root / "02_mp_vasp_chgcars"
    ph_dir = pub_root / "03_nims_phonondb_vasp"
    ax_dir = pub_root / "04_alexandria_1d_2d_pbe"
    for d in (mp_dir, ph_dir, ax_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Shared crystal geometry already assigned to "val" in local seen_hashes
    shared_atoms = Atoms(
        symbols=["Mg", "B", "B"],
        scaled_positions=[[0.0, 0.0, 0.0], [1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5]],
        cell=[[3.08, 0.0, 0.0], [-1.54, 2.667, 0.0], [0.0, 0.0, 3.52]],
        pbc=True,
    )
    seen_hashes = {build_mod.geometry_sha256(shared_atoms): "val"}

    # 1) MP CHGCAR with identical geometry originally marked "train" -> must realign to "val" (kept for density)
    rho = np.full((8, 8, 8), 14.0 / abs(np.linalg.det(shared_atoms.cell.array)), dtype=np.float32)
    chg_p = mp_dir / "samples" / "mp-763_MgB2" / "CHGCAR.gz"
    npz_p = mp_dir / "samples" / "mp-763_MgB2" / "deform.npz"
    write_chgcar(chg_p, shared_atoms, rho)
    np.savez_compressed(
        npz_p,
        deformation_density=np.zeros((8, 8, 8), dtype=np.float32),
        nelect=np.float64(14.0),
    )
    (mp_dir / "manifest_mp_chgcar.json").write_text(
        json.dumps(
            [
                dict(
                    id="mpchg_mp-763_BMg2",
                    domain="mp_vasp_chgcar",
                    chgcar="samples/mp-763_MgB2/CHGCAR.gz",
                    deform_npz="samples/mp-763_MgB2/deform.npz",
                    nelect=14.0,
                    dos_ef=0.7105,
                    include_energy=False,
                    include_stress=False,
                    split="train",
                )
            ]
        ),
        encoding="utf-8",
    )

    # 2) NIMS PhononDB paired group whose eq geometry collides with "val" -> whole pair must realign to "val"
    eq_fr = shared_atoms.copy()
    eq_fr.arrays["forces"] = np.zeros((3, 3), dtype=np.float64)
    disp_fr = shared_atoms.copy()
    disp_fr.positions[1, 0] += 0.03
    disp_fr.arrays["forces"] = np.array([[0.2, 0.0, 0.0], [-0.4, 0.0, 0.0], [0.2, 0.0, 0.0]])
    ph_xyz = ph_dir / "MgB2.extxyz"
    ase_write(str(ph_xyz), [eq_fr, disp_fr], format="extxyz")
    (ph_dir / "manifest_phonondb_pbe.json").write_text(
        json.dumps(
            [
                dict(
                    id="nims_MgB2_eq",
                    domain="nims_phonondb_pbe",
                    outcar="MgB2.extxyz",
                    frame="0",
                    include_energy=False,
                    include_stress=False,
                    split="train",
                ),
                dict(
                    id="nims_MgB2_d1",
                    domain="nims_phonondb_pbe",
                    outcar="MgB2.extxyz",
                    frame="1",
                    ref_id="nims_MgB2_eq",
                    include_energy=False,
                    include_stress=False,
                    split="train",
                ),
                # Intra-manifest collision where displaced child appears BEFORE its equilibrium parent
                dict(
                    id="nims_intra_d1",
                    domain="nims_phonondb_pbe",
                    outcar="MgB2.extxyz",
                    frame="1",
                    ref_id="nims_intra_eq",
                    include_energy=False,
                    include_stress=False,
                    split="train",
                ),
                dict(
                    id="nims_intra_eq",
                    domain="nims_phonondb_pbe",
                    outcar="MgB2.extxyz",
                    frame="0",
                    include_energy=False,
                    include_stress=False,
                    split="train",
                ),
            ]
        ),
        encoding="utf-8",
    )

    # 3) Alexandria force-only duplicate of shared_atoms (must be skipped) + distinct 1D structure (must be kept)
    dup_xyz = ax_dir / "dup.extxyz"
    ase_write(str(dup_xyz), eq_fr, format="extxyz")
    uniq_atoms = Atoms(
        symbols=["B", "N"],
        positions=[[0.0, 5.0, 5.0], [0.0, 5.0, 6.32]],
        cell=[12.0, 12.0, 2.51],
        pbc=True,
    )
    uniq_atoms.arrays["forces"] = np.array([[0.0, 0.0, 0.05], [0.0, 0.0, -0.05]])
    uniq_xyz = ax_dir / "uniq.extxyz"
    ase_write(str(uniq_xyz), uniq_atoms, format="extxyz")
    (ax_dir / "manifest_alexandria_lowdim.json").write_text(
        json.dumps(
            [
                dict(
                    id="alex_dup",
                    domain="alexandria_lowdim_pbe",
                    outcar="dup.extxyz",
                    frame="0",
                    include_energy=False,
                    include_stress=False,
                    split="train",
                ),
                dict(
                    id="alex_uniq",
                    domain="alexandria_lowdim_pbe",
                    outcar="uniq.extxyz",
                    frame="0",
                    include_energy=False,
                    include_stress=False,
                    split="train",
                ),
            ]
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "merged"
    out_dir.mkdir()
    merged_entries, rep = build_mod._ingest_public_databases(pub_root, out_dir, seen_hashes)
    assert len(merged_entries) == 6  # 1 MP + 4 NIMS paired (2 groups) + 1 unique Alexandria (dup skipped)
    assert rep["alexandria_lowdim_pbe"]["skipped_exact_force_duplicates"] == 1

    by_id = {e["id"]: e for e in merged_entries}
    assert by_id["mpchg_mp-763_BMg2"]["split"] == "val"
    assert by_id["nims_MgB2_eq"]["split"] == "val"
    assert by_id["nims_MgB2_d1"]["split"] == "val"
    assert by_id["nims_intra_eq"]["split"] == "val"
    assert by_id["nims_intra_d1"]["split"] == "val"
    assert by_id["alex_uniq"]["split"] == "train"

    merged_manifest = out_dir / "manifest.json"
    merged_manifest.write_text(json.dumps(merged_entries, indent=2), encoding="utf-8")
    loaded = load_samples_from_manifest(merged_manifest)
    validate_samples_dataset(loaded)
    assert len(loaded) == 6
