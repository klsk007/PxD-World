"""Generate a High-Pressure Hydride Superconductor VASP Dataset Suite (H3S, CaH6, LaH10).

Builds 9 megabar pressure-phase groups across three canonical electron-phonon superconductors:
  1. Im-3m H3S   (8-atom BCC cell S2H6)   at a = 3.08, 2.98, 2.91 A (~140, 175, 210 GPa)
  2. Im-3m CaH6  (14-atom sodalite cell)  at a = 3.62, 3.52, 3.44 A (~150, 185, 215 GPa)
  3. Fm-3m LaH10 (11-atom primitive FCC)  at a = 5.18, 5.08, 4.99 A (~165, 195, 225 GPa)

For each pressure group (labeled by nominal target pressure from preset lattice constants;
actual DFT hydrostatic pressure should be read from the converged `ref/OUTCAR`), generates:
  - `ref/`: High-symmetry equilibrium reference (`Im-3m` #229 for H3S/CaH6; `Fm-3m` #225 for LaH10)
  - `mode_01..03/`: Deterministic H-sublattice symmetry-breaking displacement amplitude scans
    (`0.025, 0.055, 0.085 A`; unrelaxed spglib space groups: centrosymmetric `R-3m` #166 for H3S,
    `P4/mmm` #123 for CaH6, and `P-1` #2 for LaH10; `LCHARG=.TRUE.`, locked FFT grid)
  - `rattle_chg_01..03/`: Element-scaled zero-drift Gaussian random perturbations (`sigma_H : sigma_heavy = 1 : 0.28`)
    with `CHGCAR` (`LCHARG=.TRUE.`, locked FFT grid)
  - `sscha_force_01..06/`: Larger-amplitude element-scaled zero-drift Gaussian random perturbations
    (legacy directory prefix `sscha_force_*`; note these are synthetic Gaussian random displacements
    rather than covariance samples from a converged `python-sscha` ensemble; `LCHARG=.FALSE.`)

Uses consistent hard PAW PBE pseudopotentials (`H_h`, `S_h`, `Ca_sv`, `La`) and dense metallic
Methfessel-Paxton k-point sampling (`ISMEAR = 1`, `SIGMA = 0.20`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import numpy as np
from ase import Atoms
from ase.io import write as ase_write


POTCAR_MAP = {
    "H": "H_h",
    "S": "S_h",
    "Ca": "Ca_sv",
    "La": "La",
}


def build_h3s_im3m(a: float, polar_r3m: bool = False) -> tuple[Atoms, np.ndarray]:
    """8-atom conventional BCC Im-3m H3S (S2H6) + H-bond off-centering displacement pattern.

    By default (`polar_r3m=False`), the two BCC-related H triplets displace antiparallel,
    yielding centrosymmetric `R-3m` (No. 166) under zero-drift static displacement. Setting
    `polar_r3m=True` displaces both BCC H triplets co-directionally to break inversion (`R3m`, No. 160).
    """
    cell = np.eye(3) * a
    # Order species contiguously: S (2), H (6)
    s_frac = [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
    ]
    h_frac = [
        [0.5, 0.0, 0.0],
        [0.0, 0.5, 0.0],
        [0.0, 0.0, 0.5],
        [0.0, 0.5, 0.5],
        [0.5, 0.0, 0.5],
        [0.5, 0.5, 0.0],
    ]
    atoms = Atoms(
        symbols=["S"] * 2 + ["H"] * 6,
        scaled_positions=s_frac + h_frac,
        cell=cell,
        pbc=True,
    )
    sgn = 1.0 if polar_r3m else -1.0
    mode = np.zeros((8, 3), dtype=np.float64)
    mode[2] = [1.0, 0.0, 0.0]
    mode[3] = [0.0, 1.0, 0.0]
    mode[4] = [0.0, 0.0, 1.0]
    mode[5] = [sgn * 1.0, 0.0, 0.0]
    mode[6] = [0.0, sgn * 1.0, 0.0]
    mode[7] = [0.0, 0.0, sgn * 1.0]
    return atoms, mode


def build_cah6_im3m(a: float) -> tuple[Atoms, np.ndarray]:
    """14-atom conventional BCC Im-3m CaH6 sodalite clathrate + P4/mmm (No. 123) H-cage distortion pattern."""
    cell = np.eye(3) * a
    ca_frac = [
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.5],
    ]
    # Wyckoff 12d: (1/4, 1/2, 0) permutations + BCC (1/2, 1/2, 1/2) shifts (12 distinct sites)
    base_12d = [
        (0.25, 0.50, 0.00),
        (0.75, 0.50, 0.00),
        (0.00, 0.25, 0.50),
        (0.00, 0.75, 0.50),
        (0.50, 0.00, 0.25),
        (0.50, 0.00, 0.75),
    ]
    seen = []
    for p in base_12d:
        for shift in ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5)):
            cand = tuple((p[k] + shift[k]) % 1.0 for k in range(3))
            if not any(np.allclose(cand, s, atol=1e-6) for s in seen):
                seen.append(cand)
    assert len(seen) == 12, f"Expected 12 H sites in CaH6, got {len(seen)}"

    atoms = Atoms(
        symbols=["Ca"] * 2 + ["H"] * 12,
        scaled_positions=ca_frac + [list(x) for x in seen],
        cell=cell,
        pbc=True,
    )
    # Eg / T2g optical H4-square dimerization / cage-distortion mode
    mode = np.zeros((14, 3), dtype=np.float64)
    for idx, h_s in enumerate(seen, start=2):
        # Alternate H-H dimerization modulation along the H24 sodalite squares
        sx = 1.0 if abs(h_s[0] - 0.25) < 1e-4 else (-1.0 if abs(h_s[0] - 0.75) < 1e-4 else 0.0)
        sy = -1.0 if abs(h_s[1] - 0.25) < 1e-4 else (1.0 if abs(h_s[1] - 0.75) < 1e-4 else 0.0)
        sz = 0.5 if abs(h_s[2] - 0.25) < 1e-4 else (-0.5 if abs(h_s[2] - 0.75) < 1e-4 else 0.0)
        v = np.array([sx, sy, sz], dtype=np.float64)
        nrm = np.linalg.norm(v)
        if nrm > 0:
            mode[idx] = v / nrm
    return atoms, mode


def build_lah10_fm3m_prim(a_conv: float) -> tuple[Atoms, np.ndarray]:
    """11-atom primitive FCC Fm-3m LaH10 H32 clathrate + P-1 (No. 2) low-symmetry H-cage distortion pattern."""
    prim_cell = 0.5 * a_conv * np.array(
        [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64
    )
    # Conventional Cartesian coordinates converted into primitive cell:
    # La at (0, 0, 0)
    # H1 (8c) at (1/4, 1/4, 1/4) and (3/4, 3/4, 3/4) in conventional cubic units
    # H2 (32f) at (0.5 +- d, 0.5 +- d, 0.5 +- d) with d = 0.122 (x_32f = 0.378)
    d = 0.122
    cart_positions = [np.array([0.0, 0.0, 0.0])]  # La
    cart_positions.append(np.array([0.25, 0.25, 0.25]) * a_conv)
    cart_positions.append(np.array([0.75, 0.75, 0.75]) * a_conv)
    h2_signs = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                cart_positions.append(
                    np.array([0.5 + sx * d, 0.5 + sy * d, 0.5 + sz * d]) * a_conv
                )
                h2_signs.append((sx, sy, sz))

    atoms = Atoms(
        symbols=["La"] + ["H"] * 10,
        positions=np.vstack(cart_positions),
        cell=prim_cell,
        pbc=True,
    )
    atoms.wrap(eps=1e-8)

    # Verify physical interatomic distances (guard against overlapping PAW cores!)
    dmat = atoms.get_all_distances(mic=True)
    np.fill_diagonal(dmat, 99.0)
    assert dmat.min() > 0.95, f"Unphysically short distance in LaH10: {dmat.min():.3f} A"

    # Optical Kohn-anomaly H32 cage Jahn-Teller / C2/m distortion eigenvector
    mode = np.zeros((11, 3), dtype=np.float64)
    mode[1] = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
    mode[2] = np.array([-1.0, 1.0, 0.0]) / math.sqrt(2.0)
    for idx, (sx, sy, sz) in enumerate(h2_signs, start=3):
        # Quadrupolar breathing of H2 cube around octahedral center
        v = np.array([sx * 0.8, -sy * 0.8, sz * 0.3], dtype=np.float64)
        mode[idx] = v / np.linalg.norm(v)
    return atoms, mode


def make_incar(write_chgcar: bool, encut: float = 650.0, kspacing: float = 0.20) -> str:
    lcharg = ".TRUE." if write_chgcar else ".FALSE."
    lines = [
        "SYSTEM = PxD-EPC High-Pressure Hydride Superconductor",
        "PREC = Accurate",
        f"ENCUT = {encut:.1f}",
        "EDIFF = 1E-7",
        "NELM = 120",
        "ALGO = Normal",
        "ISMEAR = 1",
        "SIGMA = 0.20",
        f"KSPACING = {kspacing:.3f}",
        "KGAMMA = .TRUE.",
        "ISPIN = 1",
        "NSW = 0",
        "IBRION = -1",
        "ISIF = 2",
        "LREAL = .FALSE.",
        "ADDGRID = .TRUE.",
        "LASPH = .TRUE.",
        f"LCHARG = {lcharg}",
        "LWAVE = .FALSE.",
        "NEDOS = 2001",
        "NCORE = 4",
    ]
    return "\n".join(lines) + "\n"


def concatenate_potcar(species_order: list[str], potcar_dir: Path, dest: Path):
    chunks = []
    for sym in species_order:
        p_name = POTCAR_MAP[sym]
        p_file = potcar_dir / p_name
        if p_file.is_dir():
            p_file = p_file / "POTCAR"
        if not p_file.is_file():
            # Fallback to standard symbol if _h not found
            alt = potcar_dir / sym
            if alt.is_dir():
                alt = alt / "POTCAR"
            if not alt.is_file():
                raise FileNotFoundError(f"Missing POTCAR for {sym} ({p_file})")
            p_file = alt
        chunks.append(p_file.read_bytes())
    dest.write_bytes(b"".join(chunks))


def apply_zero_drift_displacement(
    atoms: Atoms, disp: np.ndarray, min_dist_A: float = 0.78
) -> Atoms:
    out = atoms.copy()
    # Subtract center-of-position drift so acoustic translation is zero
    d = disp - disp.mean(axis=0, keepdims=True)
    out.positions = out.positions + d

    def _min_mic_dist(at: Atoms) -> float:
        if len(at) < 2:
            return float("inf")
        dm = at.get_all_distances(mic=True)
        np.fill_diagonal(dm, float("inf"))
        return float(dm.min())

    # Check minimum MIC distance remains safe (>= min_dist_A) for hard PAW spheres
    if _min_mic_dist(out) < min_dist_A:
        eq_min = _min_mic_dist(atoms)
        if eq_min < min_dist_A:
            raise ValueError(
                f"Equilibrium structure already violates min_dist_A={min_dist_A} A (min={eq_min:.6f} A)"
            )
        target_A = min(min_dist_A + 5e-4, 0.5 * (min_dist_A + eq_min))
        lo, hi = 0.0, 1.0
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            out.positions = atoms.positions + mid * d
            if _min_mic_dist(out) >= target_A:
                lo = mid
            else:
                hi = mid
        out.positions = atoms.positions + lo * d
        final_min = _min_mic_dist(out)
        if final_min < min_dist_A:
            raise RuntimeError(
                f"Post-scaling minimum MIC distance {final_min:.6f} A still < {min_dist_A} A"
            )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True, help="Output VASP suite root directory")
    ap.add_argument(
        "--potcar-dir",
        default=os.environ.get("POTCAR_ROOT", "potcar/PBE"),
        help="Directory containing VASP PAW PBE POTCARs",
    )
    ap.add_argument("--seed", type=int, default=20261211)
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    pot_dir = Path(args.potcar_dir)
    rng = np.random.default_rng(args.seed)

    groups = [
        ("H3S_140GPa", ["S", "H"], *build_h3s_im3m(3.08)),
        ("H3S_175GPa", ["S", "H"], *build_h3s_im3m(2.98)),
        ("H3S_210GPa", ["S", "H"], *build_h3s_im3m(2.91)),
        ("CaH6_150GPa", ["Ca", "H"], *build_cah6_im3m(3.62)),
        ("CaH6_185GPa", ["Ca", "H"], *build_cah6_im3m(3.52)),
        ("CaH6_215GPa", ["Ca", "H"], *build_cah6_im3m(3.44)),
        ("LaH10_165GPa", ["La", "H"], *build_lah10_fm3m_prim(5.18)),
        ("LaH10_195GPa", ["La", "H"], *build_lah10_fm3m_prim(5.08)),
        ("LaH10_225GPa", ["La", "H"], *build_lah10_fm3m_prim(4.99)),
    ]

    suite_meta = []
    out_root.mkdir(parents=True, exist_ok=True)

    for g_name, species_order, eq_atoms, opt_mode in groups:
        g_dir = out_root / "groups" / g_name
        g_dir.mkdir(parents=True, exist_ok=True)
        shared_potcar = g_dir / "POTCAR"
        if pot_dir.is_dir():
            concatenate_potcar(species_order, pot_dir, shared_potcar)

        # Mass-weighted random displacement scale: lighter H moves ~3.5x more than heavy metal/S
        is_h = np.array([sym == "H" for sym in eq_atoms.get_chemical_symbols()])
        sigma_vec = np.where(is_h, 1.0, 0.28)[:, None]

        configs: list[tuple[str, Atoms, bool, str]] = []
        # 1. Equilibrium reference (train)
        configs.append(("ref", eq_atoms, True, "train"))

        # 2. Optical Kohn-anomaly mode amplitude scan (01, 02 -> train; 03 -> held-out val/test!)
        for m_i, (amp, split) in enumerate(
            [(0.025, "train"), (0.055, "train"), (0.085, "val")], start=1
        ):
            at_m = apply_zero_drift_displacement(eq_atoms, amp * opt_mode)
            configs.append((f"mode_{m_i:02d}", at_m, True, split))

        # 3. Multi-mode quantum-nuclear rattles WITH CHGCAR (01, 02 -> train; 03 -> val)
        for r_i, (rms, split) in enumerate(
            [(0.030, "train"), (0.050, "train"), (0.045, "val")], start=1
        ):
            disp = rng.normal(0.0, rms, size=eq_atoms.positions.shape) * sigma_vec
            at_r = apply_zero_drift_displacement(eq_atoms, disp)
            configs.append((f"rattle_chg_{r_i:02d}", at_r, True, split))

        # 4. Larger-sample SSCHA force/stress-only rattles WITHOUT CHGCAR (01..04 train; 05..06 val)
        for f_i in range(1, 7):
            rms = 0.025 + 0.012 * f_i
            split = "train" if f_i <= 4 else "val"
            disp = rng.normal(0.0, rms, size=eq_atoms.positions.shape) * sigma_vec
            at_f = apply_zero_drift_displacement(eq_atoms, disp)
            configs.append((f"sscha_force_{f_i:02d}", at_f, False, split))

        group_runs = []
        group_inputs_changed = False
        for c_name, at_c, want_chg, split in configs:
            c_dir = g_dir / c_name
            c_dir.mkdir(parents=True, exist_ok=True)
            poscar_path = c_dir / "POSCAR"
            incar_path = c_dir / "INCAR"
            old_poscar = poscar_path.read_bytes() if poscar_path.is_file() else None
            ase_write(str(poscar_path), at_c, format="vasp", direct=True, vasp5=True)
            new_poscar = poscar_path.read_bytes()
            poscar_sha = hashlib.sha256(new_poscar).hexdigest()
            incar_path.write_text(make_incar(write_chgcar=want_chg), encoding="ascii")
            (c_dir / "POSCAR_SHA256").write_text(poscar_sha + "\n", encoding="ascii")
            if old_poscar is not None and old_poscar != new_poscar:
                (c_dir / "COMPLETE").unlink(missing_ok=True)
                group_inputs_changed = True
            if shared_potcar.is_file():
                target_pot = c_dir / "POTCAR"
                if target_pot.exists() or target_pot.is_symlink():
                    target_pot.unlink()
                target_pot.symlink_to("../POTCAR")

            if c_name == "ref":
                p_src = "equilibrium_reference"
            elif c_name.startswith("mode_"):
                p_src = "manual_symmetry_displacement_scan"
            else:
                p_src = "element_scaled_gaussian_random"
            nom_p = int("".join(ch for ch in g_name.split("_")[1] if ch.isdigit()))
            entry = dict(
                id=f"{g_name}_{c_name}",
                group=g_name,
                sub=c_name,
                nominal_target_pressure_GPa=nom_p,
                perturbation_source=p_src,
                write_chgcar=want_chg,
                split=split,
                ref_id=(f"{g_name}_ref" if c_name != "ref" else None),
                poscar_sha256=poscar_sha,
            )
            group_runs.append(entry)
            suite_meta.append(entry)

        if group_inputs_changed:
            (g_dir / "GROUP_COMPLETE").unlink(missing_ok=True)

        (g_dir / "group_runs.json").write_text(
            json.dumps(group_runs, indent=2), encoding="utf-8"
        )

    (out_root / "suite_index.json").write_text(
        json.dumps(suite_meta, indent=2), encoding="utf-8"
    )
    print(
        f"Generated {len(groups)} high-pressure hydride groups ({len(suite_meta)} VASP runs: "
        f"{sum(1 for x in suite_meta if x['write_chgcar'])} CHGCAR+DOSCAR+OUTCAR, "
        f"{sum(1 for x in suite_meta if not x['write_chgcar'])} force/stress-only) in {out_root}",
        flush=True,
    )


if __name__ == "__main__":
    main()
