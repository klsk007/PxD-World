"""Run from a material directory after phonons.py has produced stability.json.

Read QE 7.6 matdyn's mode linewidths (GHz) and unsmeared frequencies (cm^-1)
on the same unshifted 12^3 mesh. The reference for units and normalizations is
https://github.com/QEF/q-e/tree/qe-7.6/PHonon/PH
(elphon.f90 elphsum, do_q2r.f90 gammaq2r, matdyn.f90 a2Fdos).

Compare the discrete sum with three independent outputs from QE: raw ph.x
values on the 4^3 stars, matdyn's direct sum and the tetrahedron spectrum.
Only the electronic delta functions are Gaussian-smeared in the moments.
"""
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


# QE 7.6 Modules/constants.f90
RY_J = 4.3597447222071e-18 / 2
EV_J = 1.602176634e-19
RY_EV = RY_J / EV_J
RY_MEV = 1000 * RY_EV
MEV_K = EV_J / 1000 / 1.380649e-23
RY_GHZ = RY_J / 6.62607015e-34 / 1e9
RY_CM = RY_GHZ * 1e9 / (2.99792458e8 * 100)
MU = 0.10
SIGMAS = list(range(5, 51, 5))
PLOT = np.arange(2501) / 10
ELPH = Path("elph_dir")


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def moments(energy, partial_lambda, stable):
    """Retain negative interpolated linewidths in signed sums and quantify them."""
    energy, w = np.asarray(energy).ravel(), np.asarray(partial_lambda).ravel()
    check(np.isfinite(w).all() and np.isfinite(energy).all(), "Nonfinite EPC data")
    check(not np.any(w[energy <= 0]), "Nonpositive energy with nonzero weight")
    e, w = energy[w != 0], w[w != 0]
    lam = float(w.sum())
    bands = np.bincount(np.searchsorted([30, 100], e, side="right"), w, minlength=3)
    np.testing.assert_allclose(bands.sum(), lam, rtol=1e-10, atol=1e-10)
    out = dict(lambda_epc=lam, lambda_by_band=bands.tolist(),
               lambda_fraction_by_band=(bands / lam).tolist() if lam > 0 else None,
               negative_lambda=float(w[w < 0].sum()), negative_terms=int((w < 0).sum()),
               omega_log_K=None, omega_2_K=None, f1=None, f2=None, tc_allen_dynes_K=None)
    if lam <= 0:
        return out
    meanlog = float(np.sum(w * np.log(e)) / lam)
    mean2 = float(np.sum(w * e**2) / lam)
    if not (mean2 > 0 and math.log(e.min()) - 1e-9 <= meanlog <= math.log(e.max()) + 1e-9):
        return out
    log_k = math.exp(meanlog) * MEV_K
    rms_k = math.sqrt(mean2) * MEV_K
    ratio = rms_k / log_k
    if ratio < 1 - 1e-10:
        return out
    f1 = (1 + (lam / (2.46 * (1 + 3.8 * MU)))**1.5)**(1 / 3)
    f2 = 1 + (ratio - 1) * lam**2 / (lam**2 + (1.82 * (1 + 6.3 * MU) * ratio)**2)
    den = lam - MU * (1 + 0.62 * lam)
    tc = log_k * f1 * f2 / 1.2 * math.exp(-1.04 * (1 + lam) / den) if den > 0 else None
    out.update(omega_log_K=log_k, omega_2_K=rms_k, f1=f1, f2=f2)
    if stable:
        out["tc_allen_dynes_K"] = tc
    else:
        out["diagnostic_positive_frequencies_only_tc_K"] = tc
    return out


def plot_curve(energy, areas):
    # 0.1 meV histogram, normalized Gaussian of standard deviation 2 meV,
    # truncated at 4 standard deviations. Used only for visual comparison.
    hist, _ = np.histogram(energy.ravel(), np.arange(-1, 2501) / 10 + 0.05,
                           weights=areas.ravel())
    g = np.exp(-0.5 * (np.arange(-80, 81) / 20)**2)
    curve = np.convolve(hist * 10, g / g.sum(), mode="same")
    return curve.tolist(), float(areas[energy >= 250.05].sum())


def fit_file():
    """Verify the dense PW file and independently check ph.x's N(E_F)."""
    raw = np.fromstring(Path("out/audit.a2Fsave").read_text(), sep=" ")
    nb, nk = map(int, raw[:2])
    end = 2 + (nb + 4) * nk
    mesh = raw[end:end + 3].astype(int).tolist()
    check(mesh in ([16]*3, [12]*3), f"Unexpected dense k mesh {mesh}")
    wk = raw[end - nk:end]
    et = raw[2:2 + nb*nk].reshape(nk, nb)
    check(np.all(wk > 0) and np.isclose(wk.sum(), 2), "Expected both spins in wk")
    nelec = float(re.search(r"number of electrons\s*=\s*([0-9.]+)",
                            Path("fit.out").read_text()).group(1))
    info = dict(k_mesh=mesh, irreducible_k=nk, nbnd=nb, electrons=nelec, sum_wk=float(wk.sum()))

    def replay(width, ef, per_spin):
        x = (et - ef) / width
        charge = 0.5 * np.sum(wk[:, None] * np.array([math.erfc(v) for v in x.ravel()]).reshape(x.shape))
        dos = np.sum(wk[:, None] * np.exp(-x*x)) / (width * np.sqrt(np.pi))
        np.testing.assert_allclose(charge, nelec, rtol=0, atol=2e-5)
        np.testing.assert_allclose(dos, 2 * per_spin, rtol=1e-6, atol=1e-8)
        return dict(recomputed_N_EF_both_eV=float(dos / RY_EV),
                    charge_residual_e=float(charge - nelec),
                    top_band_min_minus_EF_in_sigma=float(np.min(x[:, -1])))
    return info, replay


def dos_mesh_check(xml="out_nm/audit.save/data-file-schema.xml"):
    """Isolate the k quadrature change using one NM 12^3 SCF potential.

    In the unshifted cubic mesh each point-group star is either entirely
    inside or entirely outside the nested 6^3 set. The subset therefore
    preserves the star multiplicities, with an eightfold weight rescaling.
    """
    output = ET.parse(xml).find("output")
    rec = np.array([np.fromstring(b.text, sep=" ") for b in output.find("basis_set/reciprocal_lattice")])
    band = output.find("band_structure")
    mp = band.find("starting_k_points/monkhorst_pack").attrib
    check(all(int(mp[f"nk{i}"]) == 12 and int(mp[f"k{i}"]) == 0 for i in range(1, 4)),
          "Expected unshifted 12^3 NM check")
    nelec = float(band.findtext("nelec"))
    ks = band.findall("ks_energies")
    which = [k.find("k_point") for k in ks]
    k_frac = np.array([np.fromstring(k.text, sep=" ") for k in which]) @ np.linalg.inv(rec)
    # XML eigenvalues and Fermi energy in Ha, QE Gaussian widths in Ry.
    energies = 2 * np.array([np.fromstring(k.findtext("eigenvalues"), sep=" ") for k in ks])
    weights = np.array([float(k.attrib["weight"]) for k in which])
    replay = {str(s): {} for s in SIGMAS}
    counts = {}
    for n in (6, 12):
        take = np.max(abs(n * k_frac - np.rint(n * k_frac)), axis=1) < 1.e-6
        counts[str(n)] = int(take.sum())
        e, w = energies[take], weights[take] * (12 / n)**3
        np.testing.assert_allclose(w.sum(), 2., atol=1e-9)
        np.testing.assert_allclose(w * n**3 / 2, np.rint(w * n**3 / 2), atol=1e-7)
        for s in SIGMAS:
            width = s / 1000
            lo, hi = float(e.min()), float(e.max())
            while hi - lo > 1.e-13:
                mid = (lo + hi) / 2
                x = (e - mid) / width
                occ = np.fromiter(map(math.erfc, x.flat), dtype=float, count=x.size).reshape(e.shape)
                if 0.5 * np.sum(w[:, None] * occ) < nelec:
                    lo = mid
                else:
                    hi = mid
            ef = 0.5 * (lo + hi)
            if (n, s) == (12, 20):
                np.testing.assert_allclose(ef, 2 * float(band.findtext("fermi_energy")), atol=1e-7)
            dos = np.sum(w[:, None] * np.exp(-((e-ef) / width)**2)) / (width * np.sqrt(np.pi))
            replay[str(s)][str(n)] = dict(gaussian_fermi_eV=ef * RY_EV, N_EF_both_eV=dos / RY_EV)
    return dict(source=str(xml), irreducible_k=counts, results=replay,
                method="Each width and mesh has a charge-neutral Gaussian EF. Both 6^3 and 12^3 "
                       "use eigenvalues of the same relaxed 12^3 NM SCF. The 6^3 subset isolates "
                       "quadrature effects. Its residual vs the archived 6^3 also includes geometry "
                       "and SCF potential changes.")


def read_plot(filename, n_qcols):
    """QE writes 3 q coordinates (plus optional weight), then 6f10.4 rows."""
    with Path(filename).open() as f:
        head = re.search(r"nbnd=\s*(\d+),\s*nks=\s*(\d+)", next(f))
        nm, nq = map(int, head.groups())
        check((nm, nq) == (27, 12**3), f"Bad {filename} dimensions")
        q = np.empty((nq, 3))
        vals = np.empty((nq, nm))
        for j in range(nq):
            qline = next(f).strip("\r\n")[10:]
            xyz = [float(qline[i:i+10]) for i in range(0, n_qcols*10, 10)]
            q[j] = xyz[:3]
            for start in range(0, nm, 6):
                line = next(f)
                vals[j, start:start+6] = [float(line[i:i+10])
                                          for i in range(0, 10 * min(6, nm - start), 10)]
    check(np.isfinite(vals).all(), f"Invalid values in {filename}")
    return q, vals


def coarse(stability):
    """Ph.x prints λ to 4 decimals, zeroing |ω| below 20 cm^-1.

    The second line of each a2Fq2r file gives the star size, including -q.
    This avoids assumptions about inversion, star counts, or q ordering.
    """
    grid = Path("dyn0").read_text().split()
    check(grid[:3] == ["4"]*3, "Expected 4x4x4 DFPT mesh")
    qlist = np.array(grid[4:], float).reshape(int(grid[3]), 3)
    lam = np.zeros((10, len(qlist), 27))
    freqs = np.zeros((len(qlist), 27))
    star = np.zeros(len(qlist), int)
    headers = np.zeros((10, len(qlist), 3))
    for iq, q in enumerate(qlist):
        path = ELPH / f"elph.inp_lambda.{iq+1}"
        with path.open() as f:
            info = next(f).split()
            np.testing.assert_allclose(np.array(info[:3], float), q, atol=1e-6)
            check(info[3:] == ["10", "27"], f"Unexpected header in {path}")
            w2 = np.array(" ".join(next(f) for _ in range(5)).split(), float)
            freqs[iq] = np.sign(w2) * np.sqrt(np.abs(w2)) * RY_MEV
            for j, sigma in enumerate(SIGMAS):
                with (ELPH / f"a2Fq2r.{51+j}.{iq+1}").open() as h:
                    headers[j, iq] = np.array(next(h).split(), float)
                    nstar = int(next(h))
                check(not j or star[iq] == nstar, "Star size changed with sigma")
                star[iq] = nstar
                width, ef, dos = headers[j, iq]
                check(abs(width * 1000 - sigma) < 1e-8 and dos > 0, "EPC broadening/DOS")
                g = next(f).split()
                check(float(g[2]) == sigma / 1000 and int(g[-1]) == 0, "Wrong Gaussian")
                data = next(f)
                quoted = data.split("=")[1].split()[0]
                if "*" not in quoted:
                    np.testing.assert_allclose(float(quoted), dos, atol=1e-6)
                for m in range(27):
                    row = re.match(r"\s*lambda\(\s*(\d+)\)=\s*(\S+)\s+gamma=\s*(\S+)\s+GHz", next(f))
                    check(row and int(row[1]) == m + 1, f"Mode sequence in {path}")
                    if "*" in row[2]:
                        # A large lambda may overflow QE's narrow F8.4 field.
                        check("*" not in row[3], f"Both lambda and gamma overflow in {path}")
                        lam[j, iq, m] = float(row[3]) / (RY_GHZ * np.pi * dos * w2[m])
                    else:
                        lam[j, iq, m] = float(row[2])
    check(star.sum() == 64 and np.all(star > 0), "Star weights do not cover 4^3")
    np.testing.assert_allclose(headers, np.broadcast_to(headers[:, :1], headers.shape),
                               rtol=1e-7, atol=1e-8)
    gamma, = np.flatnonzero(np.linalg.norm(qlist, axis=1) < 1e-6)
    trans = np.asarray(stability["direct"]["gamma_translations_1based"]) - 1
    weighted = lam * (star[None, :, None] / 64)
    keep = freqs > 0
    keep[gamma, trans] = False
    meta = dict(q_2pi_alat=qlist.tolist(), multiplicities=star.tolist(),
                gamma_translations_1based=(trans+1).tolist(), frequencies_meV=freqs.tolist())

    def direct(j, stable):
        raw = weighted[j]
        terms = np.where(keep, raw, 0)
        return dict(**moments(freqs, terms, stable), raw_signed_lambda=float(raw.sum()),
                    excluded_translation_lambda=float(raw[gamma, trans].sum()),
                    gamma_contribution=float(terms[gamma].sum()),
                    contribution_by_star=terms.sum(axis=1).tolist(),
                    excluded_nonpositive_nontranslations=int((~keep).sum()-3))
    return meta, headers[:, 0], direct


def tetrahedron(j, stable):
    """QE uses midpoint energies in Ry and appends lambda and the interval."""
    path = Path(f"a2F.dos{j+1}")
    lines = path.read_text().strip().splitlines()
    footer = lines.pop().split("=")
    check(len(footer) == 3, f"Missing {path} footer")
    delta = float(footer[2])
    native = float(footer[1].split()[0])
    data = np.loadtxt(lines, usecols=(0, 1))
    x, y = data.T
    if not np.isfinite(data).all():
        # Exact zero-frequency translations can cause 0/0 in QE dos_gam.
        return dict(error="Nonfinite tetrahedron spectrum", nonfinite_bins=int((~np.isfinite(y)).sum()))
    # E16.6 has only six significant digits. Compare each printed midpoint
    # to its grid location instead of differencing two rounded neighbors.
    uncertainty = np.zeros_like(x)
    nonzero = x != 0
    uncertainty[nonzero] = 0.5 * 10**(np.floor(np.log10(abs(x[nonzero]))) - 5)
    errors = np.abs(x - x[0] - np.arange(x.size) * delta)
    check((np.diff(x) > 0).all() and np.all(errors <= uncertainty + uncertainty[0] + 1.e-13),
          f"Invalid energy grid in {path}")
    w = np.divide(2 * y * delta, x, out=np.zeros_like(x), where=x > 0)
    out = moments(x * RY_MEV, w, stable)
    out.update(delta_meV=delta*RY_MEV, native_integral_lambda=native if np.isfinite(native) else None,
               n_bins=len(x), first_meV=float(x[0]*RY_MEV), last_meV=float(x[-1]*RY_MEV))
    if stable and x[0] > 0 and np.isfinite(native):
        np.testing.assert_allclose(w.sum(), native, atol=2e-5, rtol=2e-5)
    return out


def native_lambda():
    rows = {}
    for line in Path("lambda").read_text().splitlines():
        if not line.lstrip().startswith("Broadening"):
            continue
        cols = line.split()
        def get(i):
            if i >= len(cols) or "*" in cols[i]:
                return None
            val = float(cols[i])
            return val if math.isfinite(val) else None
        rows[int(round(float(cols[1])*1000))] = dict(
            lambda_epc=get(3), dos_per_spin_Ry=get(5), omega_log_K=get(8))
    check(sorted(rows) == SIGMAS, "Incomplete matdyn sum")
    return rows


def main():
    stability = json.loads(Path("stability.json").read_text(encoding="utf-8"))
    fit, replay = fit_file()
    stars, headers, direct = coarse(stability)
    native = native_lambda()
    q, cm = read_plot("grid.freq", 4)
    w_ry = cm / RY_CM
    freq = w_ry * RY_MEV
    q_cryst = np.array(np.meshgrid(*([np.fft.fftfreq(12)]*3), indexing="ij")).reshape(3, -1).T
    # Check against a linear transformation, allowing either Cartesian orientation.
    basis = np.linalg.lstsq(q_cryst, q, rcond=None)[0]
    np.testing.assert_allclose(q_cryst @ basis, q, atol=2e-6)
    trans = np.asarray(stability["gamma_translations_1based"]) - 1
    valid = freq > 0
    valid[0, trans] = False
    excluded = int((~valid).sum()-3)
    stable = bool(stability["stable_on_sampled_points"] and excluded == 0)
    rows, areas = {}, []
    for j, sigma in enumerate(SIGMAS):
        width, ef, dos = headers[j]
        coords, gamma_ghz = read_plot(f"elph.gamma.{j+1}", 3)
        np.testing.assert_allclose(q, coords, atol=1e-6)
        # gamma / (pi * single-spin DOS * omega^2), with gamma and omega in Ry.
        partial = np.divide(gamma_ghz / RY_GHZ, math.pi * dos * w_ry**2 * len(q),
                            out=np.zeros_like(w_ry), where=valid)
        stick = 0.5 * freq * partial
        areas.append(stick)
        curve, outside = plot_curve(freq, stick)
        grid = moments(freq, partial, stable)
        check_sum = native[sigma]
        match_qe = moments(freq, np.where(w_ry > 1e-5, partial, 0), stable)
        for key in ("lambda_epc", "omega_log_K"):
            if check_sum[key] is not None and match_qe[key] is not None:
                check_sum["replay_minus_" + key] = match_qe[key] - check_sum[key]
        sub = {}
        for n in (4, 6):
            take = np.max(np.abs(q_cryst * n - np.rint(q_cryst * n)), axis=1) < 1.e-8
            check(int(take.sum()) == n**3, "Nested mesh count")
            sub[f"nested_{n}"] = moments(freq[take], partial[take] * len(q) / n**3, stable)
        cautions = []
        if not stable:
            cautions.append("Unstable or zero nontranslation. Moments use positive frequencies only. No physical Tc.")
        if grid["negative_terms"]:
            cautions.append("Fourier-interpolated linewidths include negative values. Signed terms retained.")
        if grid["omega_log_K"] is None:
            cautions.append("Signed moments do not define a physical Allen-Dynes estimate.")
        if abs(check_sum.get("replay_minus_lambda_epc", 0)) > 0.001:
            cautions.append("Explicit and symmetry-reduced 12^3 lambda differ by more than 0.001.")
        if outside:
            cautions.append("Some spectral weight lies above the displayed energy range.")
        rows[str(sigma)] = dict(
            sigma_mRy=sigma, gaussian_fermi_eV=ef * RY_EV,
            N_EF_both_eV=2 * dos / RY_EV, dos_per_spin_Ry=dos, fit_check=replay(width, ef, dos),
            **grid, **sub, gamma_contribution=float(partial[0].sum()),
            lambda_below_5meV=float(partial[freq < 5].sum()),
            lambda_below_10meV=float(partial[freq < 10].sum()),
            max_single_q_contribution=float(partial.sum(axis=1).max()),
            min_linewidth_GHz=float(gamma_ghz[valid].min()),
            direct_4=direct(j, stable), matdyn_sum=check_sum,
            tetrahedron_12=tetrahedron(j, stable), plot_alpha2F=curve,
            area_above_plot_meV=outside, cautions=cautions)
        print(sigma, rows[str(sigma)]["N_EF_both_eV"], grid["lambda_epc"],
              grid["tc_allen_dynes_K"], cautions)
    summary = dict(
        mu_star=MU, fit=fit, dos_mesh_check=dos_mesh_check(), q_mesh=[12]*3, stars=stars, results=rows,
        stable_on_sampled_points=stable, excluded_nonpositive_nontranslations=excluded,
        primary="Uniform 12^3 matdyn linewidth sum, excluding Gamma translations and nonpositive frequencies. "
                "Signed terms retained. Instability invalidates physical harmonic Tc.",
        N_EF_both_eV="Both spins, states/eV/f.u. from the dense PW fit for each Gaussian width.",
        lambda_by_band="Discrete partial lambda for [0,30), [30,100), [100,infinity) meV.",
        omega_2_K="RMS energy in kelvin under normalized partial lambda weights.",
        direct_4="Raw ph.x star sum after excluding translations and nonpositive modes. "
                 "QE zeros |frequency| <= 20 cm^-1 and prints 4 decimal places. "
                 "raw_signed_lambda includes every printed value.",
        nested="4^3 and 6^3 subsets of the 12^3 interpolation. No new DFPT samples.",
        matdyn_sum="QE direct symmetry-reduced lambda and omega_log. Replay uses its 1e-5 Ry threshold.",
        tetrahedron_12="QE a2F.dosN midpoint integral using positive frequencies in Ry.",
        plot_meV=PLOT.tolist(), plot_alpha2F="0.1 meV bins, 2 meV Gaussian standard deviation, display only.",
        epc_npz="Signed stick areas in meV including 1/1728. Dimensions [sigma, q, mode]. "
                "Frequencies in meV. q coordinates in primitive reciprocal basis.",
    )
    np.savez_compressed("epc.npz", frequencies_meV=freq, q_crystal=q_cryst, sigma_mRy=SIGMAS,
                        alpha2F_weights_meV=np.array(areas))
    Path("epc.json").write_text(json.dumps(summary, allow_nan=False, separators=(",", ":")) + "\n",
                                encoding="utf-8")


if __name__ == "__main__":
    main()
