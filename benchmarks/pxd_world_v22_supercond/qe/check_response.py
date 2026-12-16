"""Post hoc tests only. This script reads held-out +/- SCF densities.

The oracle substitutes the finite-difference QE valence response for the
model response and checks the remaining local and KB physics. None of the
output of this program is a prediction or an input to the dense-q workflow.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.fft import fftn, ifftn

from pxd_epc.realspace_epc import NCUPF, KBCorrection, fold_supercell
from pxd_epc.realspace_qe import QEWave
from pxd_epc.realspace_potential import BOHR_A, hartree_potential, pbe_potential


ROOT = Path(__file__).resolve().parent


def derivative_fields(wave, pseudo, u, repeats):
    """Analytic ionic, atomic valence and NLCC derivatives in the control cell."""
    cell = wave.cell * np.array([repeats, 1, 1])[:, None]
    shape = (repeats*wave.shape[0], *wave.shape[1:])
    reciprocal = 2*np.pi * np.linalg.inv(cell).T
    axes = [np.rint(np.fft.fftfreq(n)*n) for n in shape]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1) @ reciprocal
    norm = np.linalg.norm(g, axis=-1)
    mask = (norm*BOHR_A)**2 <= wave.ecutrho_Ry
    if any(mask.take(n//2, axis=i).any() for i, n in enumerate(shape)):
        raise ValueError("Nyquist aliasing")
    volume = abs(np.linalg.det(cell))
    fields = np.zeros((4, *shape), complex)
    factors = {s: np.array(p.form_factors(norm[mask])) for s, p in pseudo.items()}
    for image in range(repeats):
        for sym, xyz, direction in zip(wave.symbols, wave.positions, u):
            phase = np.exp(-1j * (g[mask] @ (xyz + image*wave.cell[0]))) / volume
            dphase = (-1)**image * (-1j * (g[mask] @ direction)) * phase
            fields[:3, mask] += factors[sym] * dphase
            fields[3, mask] += factors[sym][2] * phase
    values = ifftn(fields, axes=(1, 2, 3), norm="forward")
    if np.abs(values.imag).max() > 1e-8:
        raise ValueError("Complex-valued real displacement response")
    return cell, mask, values.real


def read_reference(case, ref, wave, cell, shape, repeats):
    densities = []
    for frame in ["plus", "minus"]:
        folder = ROOT / case / frame / "out" / f"{case}.save"
        digest = sha256((folder / "charge-density.hdf5").read_bytes()).hexdigest()
        if digest != ref["frames"][frame]["sha256"]["charge-density.hdf5"]:
            raise ValueError(f"Changed label {case}/{frame}")
        state = SimpleNamespace(folder=folder, shape=shape, cell=cell, nelec=wave.nelec*repeats)
        densities.append(QEWave.density(state))
    return (densities[0] - densities[1]) / (2*ref["step_A"])


def check(case, versions):
    ref = json.loads((ROOT / "validation.json").read_text())[case]
    folder = ROOT / case / "eq" / "out" / f"{case}.save"
    wave = QEWave(folder)
    pseudo = {s: NCUPF.read(folder / f"{s}.upf") for s in sorted(set(wave.symbols))}
    kb = KBCorrection(wave, wave.positions, [pseudo[s] for s in wave.symbols])
    repeats = 1 if case == "mgb2" else 2
    u = np.array(ref["u_per_A"])
    q = np.array(ref["q"])
    cell, mask, (dion, datomic, dcore, core) = derivative_fields(wave, pseudo, u, repeats)
    n_xc = np.tile(wave.density(), (repeats, 1, 1)) + core
    true_drho = read_reference(case, ref, wave, cell, mask.shape, repeats)
    indices = ref["frames"]["eq"]["indices_zero_based"]
    ik, jk = indices[0], indices[-1]
    bands = ref["bands_zero_based"]
    labels = np.array([(ik, jk, n, m) for m in bands for n in bands]).T
    nonlocal_matrix = (kb(0, labels) @ u.ravel()).reshape(len(bands), -1)

    def gap(matrix):
        slope = np.ptp(np.linalg.eigvalsh(matrix)) if ik == jk else 2*abs(matrix.item())
        return float(slope*ref["step_A"]*1e3)

    def assess(drho):
        # Take the directional PBE derivative once in the optical pattern,
        # independently of the per-Cartesian-coordinate prediction workflow.
        eps = 1.e-4
        dn_xc = eps*(drho + dcore)
        dxc = (pbe_potential(n_xc + dn_xc, cell) - pbe_potential(n_xc - dn_xc, cell))/(2*eps)
        dv = dion + hartree_potential(drho, cell) + ifftn(fftn(dxc)*mask).real
        if repeats == 2:
            a, b = np.split(dv, 2)
            dv = .5*(a-b)
        local = wave.matrix(ik, jk, bands, bands, dv, q)
        split = gap(local + nonlocal_matrix)
        error = np.linalg.norm(drho - true_drho)
        return dict(
            valence_drho_relative_L2=float(error / np.linalg.norm(true_drho)),
            deformation_drho_relative_L2=float(error / np.linalg.norm(true_drho - datomic)),
            local_gap_meV=gap(local), total_gap_meV=split,
            signed_gap_error_percent=100*(split/ref["mean_gap_meV"] - 1))

    result = dict(
        reference_gap_meV=ref["mean_gap_meV"], kb_only_gap_meV=gap(nonlocal_matrix),
        qe_valence_oracle=assess(true_drho), atomic_only=assess(datomic), models={})
    for version in versions:
        scores = result["models"][version] = {}
        root = ROOT.parent / "epc" / version / case
        for mode in ("converged", "frozen_trial"):
            drho = np.load(root / f"{mode}_deformation.npy", mmap_mode="r")
            first = np.einsum("a,axyz->xyz", u.ravel(), fold_supercell(drho, (2, 2, 2), q))
            if np.abs(first.imag).max() > 1.e-8:
                raise ValueError("Expected a real boundary mode")
            valence = first.real if repeats == 1 else np.concatenate([first.real, -first.real])
            valence = ifftn(fftn(valence)*mask).real
            scores[mode] = assess(datomic + valence - valence.mean())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("versions", nargs="*", help="Select v21 and/or v22. No versions runs the oracle only.")
    args = parser.parse_args()
    if set(args.versions) - {"v21", "v22"}:
        parser.error("Expected v21 and/or v22")
    audit = {
        "purpose": "Post hoc comparison, oracle reads validation-only SCF densities.",
        "definition": "Valence relative L2 uses the QE +/- valence-derivative norm. "
                      "Deformation relative L2 subtracts the analytic NC atomic derivative "
                      "from the reference and comparison before computing the relative error.",
        "displacement": "MgB2 Gamma E2g. H3S alternating q=(1/2,0,0), optical mode 12.",
    }
    for name in ["mgb2", "h3s"]:
        audit[name] = check(name, args.versions)
        print(name, audit[name], flush=True)
    output = ROOT / ("response_" + "_".join(args.versions or ["oracle"]) + ".json")
    output.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
