"""PxD-World: True Variational Self-Consistent Multipole Electro-Atomic World Model.

Unifies:
  - `PxDSCFModel` / `PxDWorldModel` (`PxD-SCF-v1`): Strictly convex O(3)-equivariant variational
    multipole energy minimization `nabla_c E(R, c*) = 0` at every geometry with exact
    Hellmann-Feynman forces/virial stress, implicit Sternheimer/PCG differentiation, and
    DFPT electronic phonon softening.
  - Fixed-field electric enthalpy and differentiable clamped-ion permittivity
    and Born effective charges through `PxDWorldModel.linear_dielectric_response`.
  - `SusceptibilitySADLLoss` (`PxD-SADL`): O(3)-equivariant Cholesky supply-demand geometry
    preventing polar susceptibility rank collapse without static weight over-regularization.
  - Full compatibility with `PxDEPCModel`, `EquivariantWannierHead` (`PxD-EPW`), and
    `PxDUniResponseModel` (`BornChargeHead` / `EpsInfHead`).
"""

import pxd_epc as _pxd_epc
from pxd_epc import *  # noqa: F401,F403

__version__ = "0.3.0"

PxDWorldConfig = _pxd_epc.VariationalSCFConfig
PxDWorldModel = _pxd_epc.PxDSCFModel
PxDWorldCalculator = _pxd_epc.PxDEPCCalculator

__all__ = list(_pxd_epc.__all__) + [
    "PxDWorldConfig",
    "PxDWorldModel",
    "PxDWorldCalculator",
]
