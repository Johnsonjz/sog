"""SOG 2.0 — framework-agnostic long-range electrostatics for MLIPs."""

from .integration import (
    AtomwiseChargeProvider,
    ChargeConstraint,
    LatentChargeProvider,
    build_sog,
    lr_energy,
    validate_batch,
    validate_charges,
)
from .sog import Sog
from .solver import LongRangeTrainingSolver
from .v2 import grid_rule
from .v2.kernel import (
    COULOMB_CONSTANT,
    RCUT_TO_SIGMA,
    SOG_DEFAULT_B,
    SOG_DEFAULT_BASE_WIDTH,
    SOG_DEFAULT_M,
    BaseInteractionKernel,
    LESKernel,
    SOGKernel,
    sog_default_ladder,
)

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "COULOMB_CONSTANT",
    "RCUT_TO_SIGMA",
    "SOG_DEFAULT_BASE_WIDTH",
    "SOG_DEFAULT_B",
    "SOG_DEFAULT_M",
    "sog_default_ladder",
    "BaseInteractionKernel",
    "SOGKernel",
    "LESKernel",
    "grid_rule",
    "LongRangeTrainingSolver",
    "Sog",
    "LatentChargeProvider",
    "AtomwiseChargeProvider",
    "ChargeConstraint",
    "build_sog",
    "lr_energy",
    "validate_batch",
    "validate_charges",
]
