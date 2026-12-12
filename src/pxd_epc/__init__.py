"""PxD-EPC: Closed-loop O(3)-equivariant Electron-Phonon Coupling architecture.

Couples electron density multipoles and long-range metallic screening back into
conservative potential energy, forces, and virial stress for hydride superconductors.
"""

import torch

if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([slice])

__version__ = "0.1.1"

from .epc_functional import EPCFunctionalHead, FermiDOSHead
from .flow_epc import NativeMultipoleDecoder, ScreenedFlowBridge
from .graph import (
    DifferentiableCrystalGraph,
    build_crystal_graph,
    minimum_image_displacement,
)
from .model import PxDEPCCalculator, PxDEPCConfig, PxDEPCModel
from .screening import ScreenedHartreeLayer

__all__ = [
    "__version__",
    "DifferentiableCrystalGraph",
    "build_crystal_graph",
    "minimum_image_displacement",
    "ScreenedHartreeLayer",
    "ScreenedFlowBridge",
    "NativeMultipoleDecoder",
    "EPCFunctionalHead",
    "FermiDOSHead",
    "PxDEPCConfig",
    "PxDEPCModel",
    "PxDEPCCalculator",
]
