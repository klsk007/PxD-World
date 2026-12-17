"""Matched NM and unconstrained spin-polarized SCFs and an NM projection.

Only qe_run.sh starts pw.x. Repeating 'audit' uses existing files exclusively.
Adapted from gnome_supercond_screen/qe_scf.py for ordered 1- and 2-f.u. cells.
"""
from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import socket
from time import perf_counter
from xml.etree import ElementTree as ET

import numpy as np
from ase.io import read
from scipy.constants import physical_constants
from scipy.optimize import brentq
from scipy.special import log_ndtr, logsumexp

ROOT = Path(__file__).resolve().parent
BOHR_A = .529177210903


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def dump(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
    temp.replace(path)


def fft_grid(lengths, ecutrho):
    """Even, smooth grids containing both signs of the entire G sphere."""
    def smooth(n):
        for p in (2, 3, 5):
            while n % p == 0:
                n //= p
        return n == 1

    grid = []
    for limit in np.asarray(lengths) * np.sqrt(ecutrho) / (np.pi * BOHR_A):
        n = 2 * (int(limit / 2) + 1)
        while not smooth(n):
            n += 2
        grid.append(n)
    return grid


def prepare(tag):
    out = ROOT / "qe" / tag
    if any((out / p).exists() for p in ("pw.claim", "scf.out", "out/eq.save", "result.json")):
        raise FileExistsError(f"Preserving previous calculation {tag}")
    geom = ROOT / "gpu" / tag / "relaxed.traj"
    row = json.loads((geom.parent / "result.json").read_text())
    gate = row
    larger = ROOT/"ifc_222"/tag/"result.json"
    if larger.is_file():
        gate = json.loads(larger.read_text())
        if gate["structure_sha256"] != digest(geom) or gate["repetitions"] != [2, 2, 2]:
            raise ValueError("Mismatched larger phonon supercell")
    if (not gate["dynamically_stable"] or not row["converged"] or row["fmax_eV_A"] >= 0.008
            or digest(geom) != row["files_sha256"][geom.name]):
        raise ValueError("Need stable, matching relaxed structure")
    atoms = read(geom)
    symbols = atoms.get_chemical_symbols()
    if (len(atoms) not in (9, 18) or symbols.count("H")*3 != len(atoms)*2
            or np.linalg.det(atoms.cell.array) <= 0
            or not np.isfinite(np.r_[atoms.cell.array, atoms.positions]).all()):
        raise ValueError("Expected a finite right-handed cell")
    library_path = ROOT / "pseudo.json"
    if not library_path.exists():
        library_path = ROOT.parent / "gnome_supercond_screen" / "pseudo.json"
    library = json.loads(library_path.read_text())
    pseudo = {s: library[s] for s in dict.fromkeys(symbols)}
    for s, meta in pseudo.items():
        raw = (ROOT / "pseudo" / f"{s}.upf").read_bytes()
        h = ET.fromstring(raw).find("PP_HEADER").attrib
        if (sha256(raw).hexdigest() != meta["sha256"] or float(h["z_valence"]) != meta["z_valence"]
                or (h["element"].strip(), h["pseudo_type"], h["relativistic"],
                    h["functional"], h["has_so"]) != (s, "NC", "scalar", "PBE", "F")):
            raise ValueError(f"UPF mismatch for {s}")
    ne = sum(pseudo[s]["z_valence"] for s in symbols)
    if not ne.is_integer():
        raise ValueError("Expected integer number of electrons")
    ne = int(ne)
    occ = (ne + 1) // 2
    nbnd = occ + max(12, (occ + 2) // 3)
    ecut = 96
    grid = fft_grid(atoms.cell.lengths(), 4 * ecut)
    text = f"""&CONTROL
 calculation = 'scf'
 prefix = 'eq'
 outdir = './out'
 pseudo_dir = '../../pseudo'
 tstress = .true.
 tprnfor = .true.
 disk_io = 'low'
/
&SYSTEM
 ibrav = 0
 nat = {len(atoms)}
 ntyp = {len(pseudo)}
 nbnd = {nbnd}
 ecutwfc = {ecut}
 ecutrho = {4 * ecut}
 occupations = 'smearing'
 smearing = 'gaussian'
 degauss = 0.020
 nr1 = {grid[0]}, nr2 = {grid[1]}, nr3 = {grid[2]}
 nosym = .true.
 noinv = .true.
/
&ELECTRONS
 conv_thr = 1.0d-10
 electron_maxstep = 200
 mixing_beta = 0.35
/
ATOMIC_SPECIES
"""
    for s in pseudo:
        text += f" {s} {atoms.get_masses()[symbols.index(s)]:.12f} {s}.upf\n"
    text += "CELL_PARAMETERS (angstrom)\n"
    for vector in atoms.cell.array:
        text += " " + " ".join(f"{x:.15f}" for x in vector) + "\n"
    text += "ATOMIC_POSITIONS (crystal)\n"
    for s, pos in zip(symbols, atoms.get_scaled_positions(wrap=False)):
        text += f" {s} " + " ".join(f"{x:.16f}" for x in pos) + "\n"
    fu = len(atoms) // 9
    mesh = [6 // fu, 6, 6]
    text += f"K_POINTS (automatic)\n {mesh[0]} 6 6   0 0 0\n"
    seeds = {s: 0.10 for s in pseudo if s in {"Zr", "Nb", "Ru"}}
    spin = " nspin = 2\n" + "".join(
        f" starting_magnetization({i}) = {seeds[s]:.3f}\n"
        for i, s in enumerate(pseudo, 1) if s in seeds)
    fm = (text.replace("prefix = 'eq'", "prefix = 'fm'")
          .replace("disk_io = 'low'", "disk_io = 'nowf'")
          .replace("&SYSTEM\n", "&SYSTEM\n" + spin))
    # XML complex projections are used for all widths, avoiding PDOS grid interpolation.
    proj = """&PROJWFC
 prefix = 'eq'
 outdir = './out'
 ngauss = 0
 degauss = 0.020
 Emin = -15.0
 Emax = 25.0
 DeltaE = 0.02
 filpdos = 'pdos'
/
"""
    record = dict(id=tag, pseudo=pseudo, nelec=ne, nbnd=nbnd, fft_grid=grid,
                  formula_units=fu, k_mesh=mesh, ecutwfc_Ry=ecut, ecutrho_Ry=4 * ecut,
                  gaussian_mRy=20, structure_sha256=digest(geom),
                  initial_polarization=seeds, spin_in_sha256=sha256(fm.encode()).hexdigest(),
                  proj_in_sha256=sha256(proj.encode()).hexdigest(),
                  scf_in_sha256=sha256(text.encode()).hexdigest(),
                  script_sha256=digest(Path(__file__)))
    out.mkdir(parents=True, exist_ok=True)
    (out / "scf.in").write_bytes(text.encode())
    (out / "spin.in").write_bytes(fm.encode())
    (out / "proj.in").write_bytes(proj.encode())
    dump(out / "input.json", record)
    return record


def electronic(energies, nelec, qe_fermi):
    """Direct quadrature on complete uniform k mesh, fixed total electron count.

    A positive unsmeared indirect gap disqualifies a material even when
    the broadening produces sizeable Gaussian tails at the Fermi level.
    Odd electron counts require a partially filled spin-degenerate band.
    """
    from v22_dense import RY, gaussian_fermi

    bands = np.sort(energies, axis=1)
    n = int(nelec) // 2
    gap = direct = vbm = cbm = None
    if nelec == 2*n:
        vbm, cbm = float(bands[:, n-1].max()), float(bands[:, n].min())
        gap = cbm - vbm
        direct = float((bands[:, n] - bands[:, n-1]).min())
    widths = np.array([15, 20, 25])
    sigmas = widths * (RY / 1000)
    if gap is not None and gap > 0:
        # Balance electron and hole tails in log space even for a wide gap.
        levels = []
        for w in sigmas:
            def imbalance(mu):
                holes = logsumexp(log_ndtr(np.sqrt(2) * (bands[:, :n] - mu) / w))
                electrons = logsumexp(log_ndtr(np.sqrt(2) * (mu - bands[:, n:]) / w))
                return holes - electrons
            levels.append(brentq(imbalance, bands.min() - 10*w, bands.max() + 10*w))
        delta = (np.exp(-((bands[..., None] - levels) / sigmas)**2)
                 / (np.sqrt(np.pi) * sigmas))
        dos = delta.sum(axis=1).mean(axis=0)
    else:
        levels, _, dos = gaussian_fermi(energies, nelec, sigmas)
    rows = [dict(sigma_mRy=int(w), gaussian_fermi_eV=float(ef),
                 dos_per_spin_eV=float(d), dos_both_spins_eV=float(2*d))
            for w, ef, d in zip(widths, levels, dos)]
    crossings = np.flatnonzero((bands.min(axis=0) < qe_fermi)
                               & (bands.max(axis=0) > qe_fermi)) + 1
    physical_gap = 0. if gap is None else max(0., gap)
    passes = bool(physical_gap == 0 and crossings.size and dos[1] > 0)
    status = "metal" if passes else ("sampled_gap" if physical_gap else "no_resolved_crossing")
    return dict(metallic=passes, classification=status, band_gap_eV=physical_gap,
                signed_indirect_gap_eV=gap, min_direct_gap_eV=direct,
                valence_max_eV=vbm, conduction_min_eV=cbm, odd_nelec=bool(nelec % 2),
                bands_straddling_qe_fermi_one_based=crossings.tolist(),
                qe_fermi_eV=float(qe_fermi), N_EF_states_eV_cell=float(2*dos[1]),
                dos=rows, gaussian_tail_diagnostic_only=physical_gap > 0,
                min_top_band_margin_eV=float(bands[:, -1].min() - max(levels)))


def projected(out, wave, dos, fu):
    """Integrate squared Löwdin coefficients at each charge-neutral Fermi level."""
    from v22_dense import RY
    report = (out / "proj.out").read_text()
    if "JOB DONE." not in report:
        raise ValueError("Incomplete projwfc.x calculation")
    labels = re.findall(r"state\s*#\s*(\d+):\s*atom\s+(\d+)\s*\(\s*(\w+)\s*\),"
                        r"\s*wfc\s+\d+\s*\(l=\s*(\d+)", report)
    xml = out / "out/eq.save/atomic_proj.xml"
    tree = ET.parse(xml)
    head = tree.find("HEADER")
    if (int(head.get("NUMBER_OF_BANDS")) != wave.nb or int(head.get("NUMBER_OF_K-POINTS")) != wave.nk
            or int(head.get("NUMBER_OF_ATOMIC_WFC")) != len(labels)
            or int(head.get("NUMBER_OF_SPIN_COMPONENTS")) != 1):
        raise ValueError("Inconsistent projection dimensions")
    names = {}
    for i, atom, sym, ang in labels:
        if wave.symbols[int(atom)-1] != sym or int(i) in names:
            raise ValueError("Inconsistent Löwdin projector labels")
        names[int(i)] = sym + "_" + "spdf"[int(ang)]
    if list(names.values()).count("H_s") != 6*fu:
        raise ValueError("Incorrect H projection count")
    blocks = tree.find("EIGENSTATES")
    arr = np.asarray([np.fromstring(row.text, sep=" ") for row in blocks.findall("E")])
    np.testing.assert_allclose(arr * RY, wave.energies, rtol=1e-7, atol=1e-8)
    weights = [float(k.get("Weight")) for k in blocks.findall("K-POINT")]
    np.testing.assert_allclose(weights, 2*wave.weights, rtol=1e-7)
    projected = {name: np.zeros_like(wave.energies) for name in sorted(set(names.values()))}
    projs = blocks.findall("PROJS")
    if len(projs) != wave.nk:
        raise ValueError("Missing k points in projection file")
    for k, group in enumerate(projs):
        if [int(p.get("index")) for p in group] != list(range(1, len(names)+1)):
            raise ValueError("Incomplete orbital projection list")
        for p in group:
            values = np.fromstring(p.text, sep=" ").reshape(wave.nb, 2)
            projected[names[int(p.get("index"))]][k] += np.sum(values**2, axis=1)
    sums = sum(projected.values())
    if not np.isfinite(sums).all() or sums.max() > 1 + 1e-6:
        raise ValueError("Non-orthogonal or invalid projection weights")
    for row in dos:
        w = row["sigma_mRy"] * RY / 1000
        x = (wave.energies - row["gaussian_fermi_eV"]) / w
        kernel = 2*np.exp(-x**2) * wave.weights[:, None] / (np.sqrt(np.pi)*w)
        np.testing.assert_allclose(kernel.sum(), row["dos_both_spins_eV"], atol=1e-10)
        pdos = {name: float((kernel * a).sum()/fu) for name, a in projected.items()}
        row.update(dos_both_spins_eV_fu=float(kernel.sum()/fu),
                   orbital_PDOS_states_eV_fu=pdos, H_PDOS_states_eV_fu=pdos["H_s"],
                   unprojected_states_eV_fu=float(kernel.sum()/fu - sum(pdos.values())))
    return {"weight_" + key: a for key, a in projected.items()}


def spin_audit(out, record, nm, energy_Ha):
    """Compare collinear solution and spin-degenerate solution on the same cell."""
    from pxd_epc.realspace_qe import HARTREE_EV
    xml = out / "out/fm.save/data-file-schema.xml"
    tree = ET.parse(xml)
    log = (out / "spin.out").read_text()
    fm = tree.find("output")
    scf = fm.find("convergence_info/scf_conv")
    if (log.count("Program PWSCF") != 1 or "JOB DONE." not in log
            or scf.findtext("convergence_achieved") != "true"
            or tree.findtext("input/control_variables/calculation").strip() != "scf"
            or fm.findtext("magnetization/lsda") != "true"
            or fm.findtext("magnetization/noncolin") != "false"
            or float(fm.findtext("band_structure/nelec")) != record["nelec"]
            or any(int(fm.findtext(f"band_structure/nbnd_{s}")) != record["nbnd"] for s in ("up", "dw"))):
        raise ValueError("Incomplete or mismatched collinear SCF")
    for path in ("atomic_structure/cell/*", "atomic_structure/atomic_positions/atom",
                 "band_structure/ks_energies/k_point", "basis_set/ecutwfc", "basis_set/ecutrho"):
        def array(output):
            return np.asarray([np.fromstring(p.text, sep=" ") for p in output.findall(path)])
        np.testing.assert_allclose(array(fm), array(nm), atol=1e-10, rtol=0)
    fu = record["formula_units"]
    total = float(fm.findtext("magnetization/total"))
    absolute = float(fm.findtext("magnetization/absolute"))
    for name, mag in (("total", total), ("absolute", absolute)):
        rounded = re.findall(rf"{name} magnetization\s*=\s*([-.+0-9Ee]+)", log)
        np.testing.assert_allclose(float(rounded[-1]), mag, atol=0.0051, rtol=0)
    if abs(total) > absolute + 1e-6 or absolute < 0:
        raise ValueError("Invalid integrated moment")
    energy = float(fm.findtext("total_energy/etot"))
    delta = (energy - energy_Ha)*HARTREE_EV*1000/fu
    classification = ("nonmagnetic" if absolute/fu < .01 else
                      "weak" if absolute/fu < .10 else "magnetic")
    return dict(converged=True, nspin=2, classification=classification,
                absolute_thresholds_muB_fu=[.01, .1],
                initial_polarization=record["initial_polarization"],
                total_magnetization_muB_cell=total, absolute_magnetization_muB_cell=absolute,
                total_magnetization_muB_fu=total/fu, absolute_magnetization_muB_fu=absolute/fu,
                energy_Ha=energy, delta_E_meV_fu=delta, energy_definition="QE etot including smearing",
                scf_iterations=int(scf.findtext("n_scf_steps")),
                scf_error_Ha=float(scf.findtext("scf_error")),
                pw_wall_s=float(tree.findtext("timing_info/total/wall")), xml_sha256=digest(xml))


def audit(tag):
    start = perf_counter()
    from pxd_epc.realspace_qe import QEWave, HARTREE_EV

    out = ROOT / "qe" / tag
    record = json.loads((out / "input.json").read_text())
    source = ROOT / "gpu" / tag / "relaxed.traj"
    save = out / "out" / "eq.save"
    log = (out / "scf.out").read_text()
    xml = save / "data-file-schema.xml"
    tree = ET.parse(xml)
    output = tree.find("output")
    scf = output.find("convergence_info/scf_conv")
    if (log.count("Program PWSCF") != 1 or "JOB DONE." not in log
            or tree.findtext("input/control_variables/calculation").strip() != "scf"
            or scf.findtext("convergence_achieved") != "true"
            or any(output.findtext(f"algorithmic_info/{s}") != "false" for s in ("paw", "uspp"))):
        raise ValueError("Incomplete or non-NC calculation")
    if (digest(source) != record["structure_sha256"]
            or digest(out / "scf.in") != record["scf_in_sha256"]
            or digest(out / "spin.in") != record["spin_in_sha256"]
            or digest(out / "proj.in") != record["proj_in_sha256"]
            or any(digest(save / f"{s}.upf") != row["sha256"]
                   for s, row in record["pseudo"].items())):
        raise ValueError("Input hashes differ from the calculation")
    wave = QEWave(save)
    atoms = read(source)
    mesh = np.array(record["k_mesh"])
    scaled = wave.kpoints * mesh
    if (atoms.get_chemical_symbols() != wave.symbols or wave.shape != tuple(record["fft_grid"])
            or wave.nelec != record["nelec"] or wave.nb != record["nbnd"]
            or wave.nk != np.prod(mesh) or np.unique(np.rint(scaled) % mesh, axis=0).shape[0] != wave.nk):
        raise ValueError("Structure, k mesh, FFT grid or band count mismatch")
    np.testing.assert_allclose(wave.cell, atoms.cell.array, atol=1e-6, rtol=0)
    offset = (wave.positions - atoms.positions) @ np.linalg.inv(wave.cell)
    np.testing.assert_allclose(offset, np.rint(offset), atol=5e-7, rtol=0)
    np.testing.assert_allclose(scaled, np.rint(scaled), atol=1e-7, rtol=0)
    np.testing.assert_allclose(wave.weights, 1/wave.nk, atol=1e-9, rtol=0)
    charge = wave.density().mean() * abs(np.linalg.det(wave.cell))
    pressures = np.fromstring(output.findtext("stress"), sep=" ").reshape(3, 3)
    pressures *= physical_constants["Hartree energy"][0] / (BOHR_A * 1e-10)**3 / 1e9
    forces = np.fromstring(output.findtext("forces"), sep=" ").reshape(len(atoms), 3)
    forces *= HARTREE_EV / BOHR_A
    result = electronic(wave.energies, wave.nelec, wave.fermi)
    fu = record["formula_units"]
    orbital = projected(out, wave, result["dos"], fu)
    result.update(id=tag, converged=True, input=record, equilibrium_scf_runs=2,
                  nm_scf_runs=1, spin_scf_runs=1, fu_per_cell=fu,
                  N_EF_states_eV_fu=result["N_EF_states_eV_cell"]/fu,
                  H_PDOS_EF_states_eV_fu=result["dos"][1]["H_PDOS_states_eV_fu"],
                  pdos_method="projwfc.x Lowdin weights on the full NM SCF k mesh, both spins",
                  displaced_dft_probes=0, pressure_GPa=float(np.trace(pressures)/3),
                  stress_compression_positive_GPa=pressures.tolist(),
                  fmax_eV_A=float(np.linalg.norm(forces, axis=1).max()),
                  qe_version=re.search(r"Program PWSCF v\.(\S+)", log).group(1),
                  scf_iterations=int(scf.findtext("n_scf_steps")),
                  scf_error_Ha=float(scf.findtext("scf_error")),
                  energy_Ha=float(output.findtext("total_energy/etot")),
                  pw_wall_s=float(tree.findtext("timing_info/total/wall")),
                  wave_norm_max_error=wave.norm_error, integrated_electrons=float(charge))
    claim = out / "pw.claim"
    result["spin"] = spin_audit(out, record, output, result["energy_Ha"])
    st, en = (float((claim / name).read_text()) for name in ("start", "end"))
    nm_end, spin_end = (float((claim / name).read_text()) for name in ("nm_end", "spin_end"))
    result["mpi_timings_s"] = dict(nm=nm_end-st, spin=spin_end-nm_end, proj=en-spin_end)
    result.update(mpi_wall_s=en-st, hostname=(claim / "host").read_text().strip(),
                  job_id=(claim / "job").read_text().strip(),
                  start_utc=datetime.fromtimestamp(st, timezone.utc).isoformat(),
                  end_utc=datetime.fromtimestamp(en, timezone.utc).isoformat())
    eig = wave.energies-wave.fermi
    result["band_ranges_within_1eV"] = [
        dict(band_one_based=j+1, min_rel_eV=float(col.min()), max_rel_eV=float(col.max()))
        for j, col in enumerate(eig.T) if col.min() <= 1.0 and col.max() >= -1.0]
    np.savez_compressed(out / "bands.npz", kpoints=wave.kpoints, kweights=wave.weights,
                        energies_eV=wave.energies, energies_rel_eV=eig, forces_eV_A=forces, **orbital)
    result["sha256"] = {p.name: digest(p) for p in
                        [xml, save / "charge-density.hdf5", save / "atomic_proj.xml", out / "spin.out",
                         out / "proj.out", out / "scf.out", out / "bands.npz", out / "input.json"]}
    result["audit_wall_s"] = perf_counter() - start
    dump(out / "result.json", result)
    return result


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["prepare", "audit"])
    ap.add_argument("tag")
    args = ap.parse_args()
    if not re.fullmatch("[A-Za-z][a-zA-Z0-9]*", args.tag):
        ap.error("Expected a formula")
    if args.action == "audit" and "login" in socket.gethostname().lower():
        ap.error("Submit with jsub")
    print(json.dumps({"prepare": prepare, "audit": audit}[args.action](args.tag), indent=2))
