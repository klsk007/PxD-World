"""Read scalar full-plane-wave pw.x XML+HDF5 saves in the realspace_epc convention."""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.fft import ifftn

from .realspace_potential import BOHR_A, HARTREE_EV
from .realspace_wave import Wavecar


def _array(node):
    return np.array(node.text.split(), float)


class QEWave:
    """Equilibrium states. XML lengths/energies are in bohr/Hartree.

    Exposes the Wavecar matrix interface. pw.x stores Cartesian k in
    2π/alat (XML) and inverse bohr (HDF5), and integer G relative to
    reciprocal lattice rows. Reject compressed gamma and spinor records.
    """
    bloch = Wavecar.bloch
    matrix = Wavecar.matrix

    def __init__(self, folder):
        import h5py

        self.folder = Path(folder)
        output = ET.parse(self.folder / "data-file-schema.xml").find("output")
        bands = output.find("band_structure")
        if (output.findtext("convergence_info/scf_conv/convergence_achieved") != "true"
                or any(bands.findtext(k) == "true" for k in ("lsda", "noncolin", "spinorbit"))):
            raise ValueError("Expected converged nonmagnetic pw.x output")
        structure = output.find("atomic_structure")
        alat = float(structure.attrib["alat"])
        cell = np.array([_array(node) for node in structure.find("cell")])
        self.cell = cell*BOHR_A
        atoms = structure.find("atomic_positions")
        self.positions = np.array([_array(node) for node in atoms])*BOHR_A
        self.symbols = [node.attrib["name"] for node in atoms]
        self.ecutrho_Ry = 2*float(output.findtext("basis_set/ecutrho"))
        fft = output.find("basis_set/fft_grid")
        self.shape = tuple(int(fft.attrib["nr"+d]) for d in "123")
        self.fermi = float(bands.findtext("fermi_energy"))*HARTREE_EV
        self.nelec = float(bands.findtext("nelec"))
        rows = bands.findall("ks_energies")
        self.energies = np.array([_array(r.find("eigenvalues")) for r in rows])*HARTREE_EV
        self.nk, self.nb = self.energies.shape
        kcart = np.array([_array(r.find("k_point")) for r in rows])*(2*np.pi/alat)
        self.kpoints = kcart @ cell.T / (2*np.pi)
        self.weights = np.array([float(r.find("k_point").get("weight")) for r in rows])
        self.weights /= self.weights.sum()
        self.gvectors, self._coeff = [], []
        self.norm_error = 0.
        for ik, k in enumerate(kcart):
            with h5py.File(self.folder / f"wfc{ik+1}.hdf5") as h:
                if (h.attrs["ik"] != ik+1 or h.attrs["npol"] != 1
                        or b"TRUE" in h.attrs["gamma_only"] or h.attrs["scale_factor"] != 1
                        or not np.allclose(h.attrs["xk"], k, atol=1e-8, rtol=0)):
                    raise ValueError(f"Incompatible wavefunction header k={ik}")
                gv = h["MillerIndices"][:]
                c = h["evc"][:].view(np.complex128)
                if gv.shape != (int(rows[ik].findtext("npw")), 3) or c.shape != (self.nb, len(gv)):
                    raise ValueError(f"Inconsistent basis at k={ik}")
                error = np.abs(c @ c.conj().T - np.eye(self.nb)).max()
                if not error < 1e-6:
                    raise ValueError(f"Nonorthogonal states at k={ik}. Use scalar NC pseudos.")
                self.norm_error = max(self.norm_error, float(error))
                self.gvectors.append(gv)
                self._coeff.append(c)

    def coefficients(self, ik, bands):
        return self._coeff[ik][np.atleast_1d(bands)]

    def density(self):
        """FFT the equilibrium valence charge density to electrons/Å³."""
        import h5py

        with h5py.File(self.folder / "charge-density.hdf5") as h:
            if h.attrs["nspin"] != 1 or b"TRUE" in h.attrs["gamma_only"]:
                raise ValueError("Require full scalar plane-wave density")
            g = h["MillerIndices"][:]
            rho = h["rhotot_g"][:].view(np.complex128)
        if np.any(np.ptp(g, axis=0) >= self.shape):
            raise ValueError("Density grid too small")
        grid = np.zeros(self.shape, complex)
        grid[tuple(g.T)] = rho
        valence = ifftn(grid, norm="forward")/BOHR_A**3
        if (abs(valence.imag).max() > 1e-7 or
                abs(valence.real.mean()*abs(np.linalg.det(self.cell))-self.nelec) > 1e-6):
            raise ValueError("Inconsistent QE charge density")
        return valence.real

