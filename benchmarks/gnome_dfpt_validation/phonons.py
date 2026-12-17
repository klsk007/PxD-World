"""QE 7.6 phonons, executed from runs/<formula> on the compute node.

Run prepare, q2r.x < q2r.in, matdyn.x on grid.in, path.in, dos.in (in
that order, one MPI rank), then collect. The grid and DOS calculations
also write interpolated linewidths and Eliashberg functions for epc.py.
See QEF/q-e tag qe-7.6, PHonon/PH/{do_q2r,matdyn,write_eigenvectors,dyndia}.f90.
"""
import argparse
import itertools
import json
import re
from pathlib import Path

import numpy as np

CM_TO_MEV = 0.12398419843320026  # 100 h c / e in meV
NAT = 9
NMODES = 3 * NAT
MESH = 12
N_DOS = 4001


def read_structure(filename):
    """Read primitive basis, actual atom order and isotopic masses from PW."""
    lines = [s.split("!")[0].strip() for s in Path(filename).read_text().splitlines()]
    lines = [s for s in lines if s]

    def card(name, count):
        i = next(i for i, s in enumerate(lines) if s.upper().startswith(name))
        return [s.split() for s in lines[i+1:i+1+count]]

    cell = np.array(card("CELL_PARAMETERS", 3), float)
    masses = {s[0]: float(s[1]) for s in card("ATOMIC_SPECIES", 4)}
    symbols = np.array([s[0] for s in card("ATOMIC_POSITIONS", NAT)])
    mass = np.array([masses[s] for s in symbols])
    if np.sum(symbols == "H") != 6 or len(mass) != NAT or np.min(mass) <= 0:
        raise ValueError("Unexpected hydride species or masses")
    # generate.py uses ibrav=0 with explicit angstrom vectors, no celldm(1).
    at = cell / np.linalg.norm(cell[0])
    return at, symbols, mass


def sampling(at):
    """Return reciprocal fractional coordinates, distances and path breaks."""
    grid = np.array(list(itertools.product(np.fft.fftfreq(MESH), repeat=3)))
    # Cartesian conventional FCC coordinates in 2 pi / a_c, for the
    # orientation chosen by generate.py. Convert using the actual cell.
    if not np.allclose(at, (1 - np.eye(3)) / np.sqrt(2), atol=1e-6, rtol=0):
        raise ValueError("Relaxed cell no longer in the requested FCC orientation")
    points = dict(G=[0, 0, 0], X=[0, 1, 0], W=[0.5, 1, 0],
                  K=[0.75, 0.75, 0], L=[0.5, 0.5, 0.5], U=[0.25, 1, 0.25])
    q, x, ticks, labels, segments = [], [], [], [], []
    distance = 0.
    for part in ("GXWKGLUWLK", "UX"):
        start = len(q)
        if labels:
            labels[-1] += "|" + part[0]
        else:
            ticks.append(distance)
            labels.append("Γ")
        q.append(points[part[0]])
        x.append(distance)
        for u, v in zip(part, part[1:]):
            length = float(np.linalg.norm(np.subtract(points[v], points[u])))
            n = 4 * int(np.ceil(16 * length))
            q.extend(np.linspace(points[u], points[v], n+1)[1:])
            x.extend(np.linspace(distance, distance+length, n+1)[1:].tolist())
            distance += length
            ticks.append(distance)
            labels.append("Γ" if v == "G" else v)
        segments.append([start, len(q)])
    path = np.array(q) @ at.T / np.sqrt(2)
    plot = dict(x=x, ticks=ticks, labels=labels, segments=segments,
                x_unit="2pi/a_conventional", q_frac=path.tolist())
    return grid, path, plot


def inputs(at, dyn="dyn", epc=True):
    grid, path, _ = sampling(at)
    coupling = " la2F=.true., el_ph_nsigma=10,\n" if epc else ""
    # A nonempty q2r prefix would prepend '<prefix>.save/' to fildyn.
    result = {"q2r.in": f"&input\n fildyn='{dyn}', flfrc='phonon.fc', zasr='crystal',\n{coupling}/\n"}
    head = "&input\n flfrc='phonon.fc', asr='crystal',\n"
    for label, qs in [("grid", grid), ("path", path)]:
        result[label + ".in"] = (
            head + (coupling if label == "grid" else "")
            + f" flfrq='{label}.freq', flvec='{label}.modes',\n"
            + " dos=.false., q_in_cryst_coord=.true., q_in_band_form=.false.,\n"
            + f"/\n{len(qs)}\n"
            + "".join(" ".join(f"{x:.15f}" for x in q) + "\n" for q in qs))
    result["dos.in"] = (
        head + coupling + " dos=.true., flfrq='dos.freq', flvec=' ', fldos='phonon.dos',\n"
        + f" nk1={MESH}, nk2={MESH}, nk3={MESH}, ndos={N_DOS}, degauss=0.0,\n/\n")
    return result


def modes(filename, count, at):
    """Read normalized complex *displacements* from flvec or a ph.x dyn file."""
    q = np.empty((count, 3))
    freq = np.empty((count, NMODES))
    disp = np.empty((count, NMODES, NAT, 3), complex)
    iq, mode = -1, 0
    with Path(filename).open() as f:
        for line in f:
            if "diagonalizing the dynamical matrix" in line.lower():
                if iq >= 0 and mode != NMODES:
                    raise ValueError(f"{filename} incomplete q-point {iq+1}")
                iq += 1
                mode = 0
                qline = next(row for row in f if row.strip().startswith("q ="))
                qc = np.array(qline.split("=")[1].strip(" ()\t\n").split(), float)
                q[iq] = qc @ at.T
            elif line.lstrip().startswith("freq"):
                m = re.match(r"\s*freq\s*\(\s*(\d+)\)\s*=.*=\s*([-.\d]+)\s*\[cm-1\]", line)
                if not m or iq < 0 or int(m[1]) != mode + 1:
                    raise ValueError(f"{filename} malformed mode: {line}")
                freq[iq, mode] = float(m[2])
                rows = [next(f).strip(" ()\t\n").split() for _ in range(NAT)]
                a = np.array(rows, float)
                disp[iq, mode] = a[:, ::2] + 1j * a[:, 1::2]
                mode += 1
    if iq != count - 1 or mode != NMODES or not np.isfinite(freq).all():
        raise ValueError(f"{filename} expected {count} complete q-points")
    if not np.allclose((abs(disp)**2).sum(axis=(2, 3)), 1, atol=2e-5, rtol=0):
        raise ValueError(f"{filename} invalid flvec normalization")
    return q, freq, disp


def analyze(q, freq, disp, symbols, mass, *, direct=False):
    # Project mass-weighted eigenvectors on three normalized rigid
    # translations. Negative optical modes may precede them at Gamma.
    gamma = np.flatnonzero(np.linalg.norm(q - np.rint(q), axis=1) < 1e-7)
    if not len(gamma):
        raise ValueError("Gamma missing")
    selected = np.ones(freq.shape, bool)
    translations = []
    for i in gamma:
        z = disp[i] * np.sqrt(mass)[None, :, None]
        z /= np.sqrt((abs(z)**2).sum(axis=(1, 2)))[:, None, None]
        overlap = (abs((z * np.sqrt(mass / mass.sum())[None, :, None]).sum(axis=1))**2).sum(axis=1)
        idx = np.sort(np.argsort(-overlap)[:3])
        if not direct and (np.min(overlap[idx]) < .999 or np.max(abs(freq[i, idx])) > .1):
            raise ValueError("Crystal ASR did not recover three pure translations")
        selected[i, idx] = False
        translations.append(dict(q_index_1based=int(i+1), modes_1based=(idx+1).tolist(),
                                 overlap=overlap[idx].tolist(), cm1=freq[i, idx].tolist()))

    def fractions(w):
        return {s: float(w[symbols == s].sum()/w.sum()) for s in sorted(set(symbols.tolist()))}

    def mode(i, j):
        w = (abs(disp[i, j])**2).sum(axis=1)
        mw = fractions(w * mass)
        f = float(freq[i, j])
        return dict(q_index_1based=int(i+1), q_frac=q[i].tolist(), mode_1based=int(j+1),
                    cm1=f, meV=f*CM_TO_MEV, mass_weight=mw, displacement_weight=fractions(w),
                    dominant="H" if mw["H"] >= .5 else "metal",
                    on_dfpt_grid=bool(np.allclose(4*q[i], np.rint(4*q[i]), atol=1e-6, rtol=0)))

    i, j = np.unravel_index(np.where(selected, freq, np.inf).argmin(), freq.shape)
    imag = [mode(k, m) for k, m in np.argwhere(selected & (freq < 0))]
    return dict(n_q=len(q), n_modes_checked=int(selected.sum()), minimum=mode(i, j),
                n_imaginary=len(imag), imaginary=imag, translations=translations,
                gamma_translations_1based=translations[0]["modes_1based"],
                gamma_translation_overlap=translations[0]["overlap"],
                gamma_cm1=freq[gamma[0]].tolist())


def read_dos(filename):
    # QE 7.6 format is 2ES18.10,1000ES12.4. Use only the total DOS.
    with Path(filename).open() as f:
        a = np.array([[float(s[:18]), float(s[18:36])] for s in f
                      if s.strip() and not s.lstrip().startswith("#")])
    if a.shape != (N_DOS, 2) or not np.all(np.diff(a[:, 0]) > 0):
        raise ValueError("Incomplete or non-monotonic matdyn DOS")
    energy = a[:, 0] * CM_TO_MEV
    density = a[:, 1] / CM_TO_MEV
    valid = np.isfinite(density)
    integ = float(np.sum(np.diff(energy) * (density[1:] + density[:-1]) / 2)) if valid.all() else None
    return dict(energy_meV=energy.tolist(), states_per_meV=[float(v) if ok else None
                for v, ok in zip(density, valid)], integral=integ, n_nonfinite=int((~valid).sum()),
                normalized_to_27_within_1pct=bool(integ is not None and abs(integ/NMODES-1) < .01))


def collect(at, symbols, mass, dyn):
    grid_q, path_q, plot = sampling(at)
    with Path(dyn+"0").open() as f:
        if tuple(map(int, next(f).split())) != (4, 4, 4):
            raise ValueError("Expected 4x4x4 DFPT grid")
        nq = int(next(f))
    raw = [modes(dyn+str(i), 1, at) for i in range(1, nq+1)]
    qc, fc, dc = (np.concatenate(block) for block in zip(*raw))
    if not np.allclose(4*qc, np.rint(4*qc), atol=1e-6, rtol=0):
        raise ValueError("Raw ph.x q points off coarse mesh")
    qc = np.rint(4*qc)/4
    direct = analyze(qc, fc, dc, symbols, mass, direct=True)
    direct.update(q_frac=qc.tolist(), frequencies_cm1=fc.tolist(), asr="as printed by ph.x")
    qg, fg, dg = modes("grid.modes", MESH**3, at)
    qp, fp, dp = modes("path.modes", len(path_q), at)
    if not (np.allclose(qg, grid_q, atol=1e-6, rtol=0)
            and np.allclose(qp, path_q, atol=1e-6, rtol=0)):
        raise ValueError("Mismatch of QE and requested reciprocal vectors")
    grid = analyze(grid_q, fg, dg, symbols, mass)
    path = analyze(path_q, fp, dp, symbols, mass)
    path.update(plot, frequencies_meV=(fp*CM_TO_MEV).tolist())
    idx = np.rint(qc*MESH).astype(int) % MESH
    # Compare signed, sorted frequencies on coincident q points, including
    # the raw acoustic residual. These are not eigenvector-matched shifts.
    direct["matdyn_crystal_asr_cm1"] = fg[np.ravel_multi_index(idx.T, (MESH,)*3)].tolist()
    out = dict(direct=direct, grid=grid, path=path, dos=read_dos("phonon.dos"),
               min_12_meV=grid["minimum"]["meV"], min_path_meV=path["minimum"]["meV"],
               stable_on_sampled_points=all(s["minimum"]["cm1"] > 0 for s in (grid, path, direct)),
               gamma_translations_1based=grid["gamma_translations_1based"],
               grid_shape=[MESH]*3, dfpt_shape=[4]*3, asr="crystal", cm1_to_meV=CM_TO_MEV,
               notes=["Negative values represent imaginary frequencies, expressed with a minus sign.",
                      "Only Gamma translations are excluded, via mass-weighted overlap with rigid shifts.",
                      "q_frac is in the PW primitive reciprocal basis. Grid and path are interpolated.",
                      "Weights are squared amplitudes per species. Degenerate modes admit basis rotations.",
                      "Positive frequencies on sampled points cannot exclude unsampled instabilities."])
    Path("stability.json").write_text(json.dumps(out, allow_nan=False) + "\n")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "collect"])
    parser.add_argument("--scf", default="scf.in")
    parser.add_argument("--dyn", default="dyn")
    parser.add_argument("--phonons-only", action="store_true", help="Omit EPC interpolation")
    args = parser.parse_args()
    structure = read_structure(args.scf)
    if args.action == "prepare":
        for name, data in inputs(structure[0], args.dyn, not args.phonons_only).items():
            Path(name).write_text(data)
    else:
        out = collect(*structure, args.dyn)
        for name in ["direct", "grid", "path"]:
            print(name, "minimum", out[name]["minimum"], "imaginary", out[name]["n_imaginary"])


if __name__ == "__main__":
    main()
