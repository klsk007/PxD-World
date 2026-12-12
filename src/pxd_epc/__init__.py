"""PxD-EPC: Closed-loop O(3)-equivariant Electron-Phonon Coupling architecture.

Couples electron density multipoles and long-range metallic screening back into
conservative potential energy, forces, and virial stress for hydride superconductors.
"""

import torch

if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([slice])

__version__ = "0.2.0"

from .epc_functional import EPCFunctionalHead, FermiDOSHead
from .flow_epc import NativeMultipoleDecoder, ScreenedFlowBridge
from .graph import DifferentiableCrystalGraph, build_crystal_graph
from .model import PxDEPCCalculator, PxDEPCConfig, PxDEPCModel
from .screening import ScreenedHartreeLayer
from .wannier_epw import (
    EquivariantWannierHead,
    WannierBasisSpec,
    allen_dynes_tc,
    bloch_bands_and_velocities,
    canonicalize_vasp_hr_to_poscar,
    compute_epw_tc_and_conductivity,
    enumerate_lattice_r_vectors,
    read_wannier90_hr,
    write_wannier90_hr,
)

__all__ = [
    "__version__",
    "DifferentiableCrystalGraph",
    "build_crystal_graph",
    "ScreenedHartreeLayer",
    "ScreenedFlowBridge",
    "NativeMultipoleDecoder",
    "EPCFunctionalHead",
    "FermiDOSHead",
    "PxDEPCConfig",
    "PxDEPCModel",
    "PxDEPCCalculator",
    "WannierBasisSpec",
    "EquivariantWannierHead",
    "enumerate_lattice_r_vectors",
    "read_wannier90_hr",
    "write_wannier90_hr",
    "bloch_bands_and_velocities",
    "canonicalize_vasp_hr_to_poscar",
    "allen_dynes_tc",
    "compute_epw_tc_and_conductivity",
]
