"""Dense q integration. Keep electronic derivatives fixed across phonon arms.

The stored Cartesian Gram matrices also permit independent reprojection,
smearing audits and tests of reciprocity without access to the cluster.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch
from scipy.constants import atomic_mass, electron_volt, hbar, physical_constants
from scipy.optimize import brentq
from scipy.special import erfc

from pxd_epc.realspace_epc import WignerSeitz, fold_supercell
from pxd_epc.realspace_wave import _kmap, _spectra

RY = physical_constants["Rydberg constant times hc in eV"][0]
WIDTHS = np.array([5, 10, 15, 20, 25]) * (RY/1000)
MODES = ("converged", "frozen_trial")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def project(gram, joint, phonons, dos, widths=WIDTHS, mu=.1):
    """Project <g_cart^† g_cart δδ>_k for any set of mass-weighted modes."""
    energy = phonons["energies_meV"]
    nq, nm = energy.shape
    mass = phonons["masses"].repeat(3)
    e = phonons["eigenvectors"].reshape(nq, nm, nm).transpose(0, 2, 1)
    if not np.allclose(e.conj().transpose(0, 2, 1) @ e, np.eye(nm), atol=1e-7):
        raise ValueError("Non-orthogonal phonons")
    q = phonons["qpoints"]
    gamma = np.linalg.norm(q, axis=1) < 1e-8
    if gamma.sum() != 1 or not gamma[0]:
        raise ValueError("Expected Γ first")
    valid = energy > .1
    valid[gamma, :3] = False  # raw QE acoustic residuals can exceed 0.1 meV
    amp = np.zeros_like(energy)
    amp[valid] = 1e10*hbar/np.sqrt(2*atomic_mass*energy[valid]*1e-3*electron_volt)
    transform = e * amp[:, None, :] / np.sqrt(mass)[None, :, None]
    weighted = (transform.conj().transpose(0, 2, 1) @ gram @ transform).diagonal(axis1=-2, axis2=-1)
    if not np.isfinite(weighted).all() or abs(weighted.imag).max() > 1e-9 or weighted.real.min() < -1e-12:
        raise ValueError("Invalid squared amplitudes")
    rows = _spectra(weighted.real, joint, energy, valid, widths, dos, mu)
    for row in rows:
        # Nested quadratures using exactly the same Cartesian operator and phonons.
        coupling = np.asarray(row["lambda_qnu"]).sum(axis=1)
        row["gamma_contribution"] = float(coupling[0]/nq)
        row["nested_lambda"] = {}
        for size in [(2, 2, 2), (3, 3, 3 if nq == 216 else 2), (6, 6, 6 if nq == 216 else 4)]:
            sel = np.all(abs(q*size-np.rint(q*size)) < 1e-8, axis=1)
            if sel.sum() == np.prod(size):
                row["nested_lambda"]["x".join(map(str, size))] = float(coupling[sel].mean())
    return dict(frequencies_meV=energy.tolist(), included_qnu=valid.tolist(),
                omitted_nontranslations=int((~valid).sum()-3), results=rows)


def gaussian_fermi(energies, nelec, widths):
    """Charge-neutral Gaussian chemical potentials and per-spin deltas."""
    flat = energies.reshape(-1, energies.shape[-1])
    levels = []
    for width in widths:
        def charge(ef):
            return erfc((flat-ef)/width).sum()/len(flat)-nelec
        levels.append(brentq(charge, flat.min()-10*width, flat.max()+10*width))
    levels = np.asarray(levels)
    delta = np.exp(-((energies[..., None]-levels)/widths)**2)/(np.sqrt(np.pi)*widths)
    return levels, delta, delta.reshape(-1, len(widths)).sum(axis=0)/len(flat)


def clinear_adjoint(weight):
    """Transfer a dense-grid sum onto coarse vertices without interpolating phases.

    Transpose of QE PHonon/PH/clinear.f90 for factor two along each axis.
    For each coarse grid point take its weight plus half of each periodic
    odd neighbor. The factor 1/8 converts the grid average, not the sum.
    """
    for axis in range(3):
        if weight.shape[axis] % 2:
            raise ValueError("Expected an even fine grid")
        even = weight.take(range(0, weight.shape[axis], 2), axis=axis)
        odd = weight.take(range(1, weight.shape[axis], 2), axis=axis)
        weight = .5*even+.25*(odd+np.roll(odd, 1, axis=axis))
    return weight


def integration_weights(wave, widths, fine):
    """Build joint k weights for the direct 12³ and matched 24³ integrations."""
    levels, delta, dos = gaussian_fermi(wave.energies, wave.nelec, widths)
    de = np.abs(wave.energies[..., None]-levels)
    use = (de <= 5*widths).any(axis=-1)
    if fine is None:
        return levels, dos, use, lambda q, i, j, n, m: delta[i, n]*delta[j, m]

    fermi, dense, fine_dos = gaussian_fermi(fine, wave.nelec, widths)
    coarse = np.asarray(fine.shape[:3])//2
    coords = np.rint(wave.kpoints*coarse).astype(int) % coarse
    if (len(np.unique(coords, axis=0)) != wave.nk or wave.nk != np.prod(coarse)
            or fine.shape[-1] != wave.nb
            or not np.allclose(wave.kpoints*coarse, np.rint(wave.kpoints*coarse), atol=1e-7)):
        raise ValueError("Incompatible coarse/fine electronic grids")
    significant = (np.abs(fine[..., None]-fermi) <= 5*widths).any(axis=-1)
    # A state outside the 12³ Fermi window can enter a 24³ transition through
    # a neighboring half-step. Include every such coarse interpolation corner.
    use |= clinear_adjoint(significant.astype(float))[tuple(coords.T)] > 0
    active = np.flatnonzero(use.any(axis=0))
    lookup = np.full(wave.nb, -1, int)
    lookup[active] = np.arange(len(active))
    dense = dense[..., active, :]

    def weights(q, i, j, n, m):
        shift = np.rint(-q*2*coarse).astype(int)
        right = np.roll(dense, shift, axis=(0, 1, 2))
        block = clinear_adjoint(dense[..., :, None, :]*right[..., None, :, :])
        dd = block[(*coords[i].T, lookup[n], lookup[m])]
        return np.c_[dd, delta[i, n]*delta[j, m]]

    return np.r_[fermi, levels], np.r_[fine_dos, dos], use, weights


def gram_matrix(wave, ws, dv, qpoints, kb, device="cuda", widths=WIDTHS, fine=None):
    """Cache complex128 Bloch functions and accumulate per-q Cartesian tensors."""
    if not np.allclose(wave.weights, 1/wave.nk, rtol=1e-7, atol=1e-12):
        raise ValueError("Uniform full k mesh required")
    levels, dos, use, weights = integration_weights(wave, widths, fine)
    bands = [np.flatnonzero(row) for row in use]
    nt = sum(map(len, bands))
    print("Fermi window", nt, dos)
    grid = ws.primitive
    ng = int(np.prod(grid))
    states = torch.empty((nt, ng), dtype=torch.complex128, device=device)
    ids = np.full(wave.energies.shape, -1, dtype=int)
    offset = 0
    for ik, ib in enumerate(bands):
        if len(ib):
            block = wave.bloch(ik, ib, grid).reshape(-1, ng)
            states[offset:offset+len(ib)] = torch.as_tensor(block, device=device)
            ids[ik, ib] = np.arange(offset, offset+len(ib))
            offset += len(ib)
            kb._project(ik)
    nq, nm = len(qpoints), len(dv[0])
    grams = np.zeros((len(dv), len(dos), nq, nm, nm), complex)
    joint = np.zeros((len(dos), nq))
    defect = 0.
    for iq, q in enumerate(qpoints):
        partners = _kmap(wave.kpoints, q)
        labels = np.array([(i, j, n, m) for i, j in enumerate(partners)
                           for m in bands[j] for n in bands[i]], dtype=int).reshape(-1, 4).T
        i, j, n, m = labels
        dd = weights(q, i, j, n, m)
        keep = dd.max(axis=1) > 1e-14
        dd, labels = dd[keep], labels[:, keep]
        i, j, n, m = labels
        joint[:, iq] = dd.sum(axis=0)/wave.nk
        folded = np.stack([ws.fold(v, q) for v in dv])
        if np.max(abs(q*ws.repeats-np.rint(q*ws.repeats))) < 1e-8:
            for f, v in zip(folded, dv):
                defect = max(defect, float(abs(f-fold_supercell(v, ws.repeats, q)).max()))
        fields = torch.as_tensor(folded.reshape(-1, ng), device=device)
        local = np.empty((len(i), len(dv), nm), complex)
        a = torch.as_tensor(ids[i, n], device=device)
        b = torch.as_tensor(ids[j, m], device=device)
        for start in range(0, len(i), 96):
            sl = slice(start, start+96)
            pairs = states[b[sl]].conj()*states[a[sl]]
            local[sl] = (pairs @ fields.T).reshape(-1, len(dv), nm).cpu().numpy()
        total = local + kb(iq, labels)[:, None, :]
        for h, matrix in enumerate(total.transpose(1, 0, 2)):
            grams[h, :, iq] = matrix.conj().T @ (dd.T[:, :, None]*matrix) / wave.nk
        if iq % 12 == 0:
            print("q", iq, q, len(i), defect)
    rev = np.empty(nq, int)
    # Find the point -q modulo reciprocal-lattice translations.
    for iq, q in enumerate(qpoints):
        err = qpoints+q
        rev[iq], = np.flatnonzero(np.max(abs(err-np.rint(err)), axis=1) < 1e-8)
    reverse = float(abs(grams[:, :, rev]-grams.conj()).max())
    if defect > 1e-8 or reverse > 1e-8 or not np.isfinite(grams).all():
        raise ValueError(f"Grid or reciprocity check failed {defect} {reverse}")
    return dict(gram=grams, joint=joint, dos=dos, widths=widths, qpoints=qpoints, levels=levels,
                fold_max_error_eV_A=defect, reciprocity_max_error_A_minus2=reverse)


def integrate(case, root, wave, kb, reps=(2, 2, 2)):
    modes_dir = Path("../phonons")
    paths = {name: modes_dir/f"{case}_{name}.npz" for name in ("ml", "dfpt")}
    modes = {name: dict(np.load(p)) for name, p in paths.items()}
    q = modes["ml"]["qpoints"]
    shape = (6, 6, 4 if case == "mgb2" else 6)
    for data in modes.values():
        np.testing.assert_allclose(data["cell"], wave.cell, atol=1e-6)
        np.testing.assert_allclose(data["positions"], wave.positions, atol=1e-6)
        np.testing.assert_allclose(data["qpoints"], np.array(list(np.ndindex(*shape)))/shape)
    dv = [np.load(root/f"{m}_dv.npy", mmap_mode="r") for m in MODES]
    ws = WignerSeitz(wave.cell, wave.positions, reps, dv[0].shape[1:])
    bands = Path("../qe")/f"{case}_bands24.npz"
    fine = np.load(bands)["energies_eV"]
    assert fine.shape == (24, 24, 24, wave.nb)
    tensor = gram_matrix(wave, ws, dv, q, kb, fine=fine)
    np.savez_compressed(root/"cartesian.npz", **tensor)
    report = dict(case=case, kmesh=[24]*3, vertex_kmesh=[12]*3, qmesh=list(shape),
                  supercell=list(reps), qpoints=q.tolist(), bands24_sha256=digest(bands),
                  gaussian_fermi_eV=tensor["levels"][:5].tolist(),
                  gaussian_fermi_12_eV=tensor["levels"][5:].tolist(),
                  mu_star=.1, smearing_mRy=[5, 10, 15, 20, 25], sigma_definition="exp(-(E/σ)²)/(√π σ)",
                  fermi_window_eV=5*max(WIDTHS), pw_fermi_eV=wave.fermi,
                  phonon_sha256={name: digest(p) for name, p in paths.items()},
                  cartesian_sha256=digest(root/"cartesian.npz"),
                  checkpoint_sha256=json.loads((root/"density.json").read_text())["checkpoint_sha256"],
                  equilibrium_dft_runs=1, displaced_dft_probes=kb.displaced_dft_probes,
                  fold_max_error_eV_A=tensor["fold_max_error_eV_A"],
                  reciprocity_max_error_A_minus2=tensor["reciprocity_max_error_A_minus2"])
    for name, gram in zip(MODES, tensor["gram"]):
        report[name] = {}
        for arm, data in modes.items():
            result = project(gram[:5], tensor["joint"][:5], data, tensor["dos"][:5])
            direct = project(gram[5:], tensor["joint"][5:], data, tensor["dos"][5:])
            result["direct_12"] = [{k: v for k, v in row.items() if not isinstance(v, list)}
                                   for row in direct["results"]]
            report[name][arm] = result
            main = result["results"][3]
            print(name, arm, main["nested_lambda"], main["omega_log_K"], main["tc_allen_dynes_K"])
    (root/"dense.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")

