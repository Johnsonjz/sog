"""``sog.v2`` — PyTorch 2.x real-space kernel, grid rule, CUDA op, and export layer.

Isolated and lazy-loaded: importing ``sog.v2`` never initializes CUDA or loads
``libsog_kspace_op.so``.

Sole kernel contract
--------------------
:class:`SOGKernel` (real-space ``amplitude`` + ``log_width``) and
:class:`LESKernel` (``log_alpha``) in :mod:`sog.v2.kernel`.

Modules
-------
``kernel``          Real-space SOGKernel / LESKernel + ``sog_default_ladder``
``grid_rule``       Single-source-of-truth mesh spacing laws (AD / ik / energy)
``kspace_op``       ``sogkspace::latent_charge_sum`` loader + CPU reference + Meta fake
``external_kspace`` ``LongRangeSolver`` / ``SolverSettings`` + 1F+1B ``fused_seed``
``exportable``      Trace-safe pure-PyTorch periodic & non-periodic reference solver
``export``          ``make_fx`` / ``torch.export`` / AOTInductor ``.pt2`` helpers
``types``           ``LatentChargeSolution`` and virial conversion helpers
"""

from __future__ import annotations

from typing import Any

_LAZY = {
    "kernel": ".kernel",
    "grid_rule": ".grid_rule",
    "kspace_op": ".kspace_op",
    "external_kspace": ".external_kspace",
    "exportable": ".exportable",
    "export": ".export",
    "types": ".types",
    "COULOMB_CONSTANT": ".kernel",
    "RCUT_TO_SIGMA": ".kernel",
    "SOG_DEFAULT_B": ".kernel",
    "SOG_DEFAULT_M": ".kernel",
    "SOG_DEFAULT_BASE_WIDTH": ".kernel",
    "sog_default_ladder": ".kernel",
    "BaseInteractionKernel": ".kernel",
    "SOGKernel": ".kernel",
    "LESKernel": ".kernel",
    "LatentChargeSolution": ".types",
    "vir9_to_3x3": ".types",
    "vir9_to_lammps6": ".types",
    "vir6_to_3x3": ".types",
    "vir6_to_9": ".types",
    "LongRangeSolver": ".external_kspace",
    "SolverSettings": ".external_kspace",
    "ExternalKSpace": ".external_kspace",
    "KSpaceSettings": ".external_kspace",
    "TraceableLongRangeSolver": ".exportable",
    "OpUnavailableError": ".kspace_op",
    "load_op_library": ".kspace_op",
    "op_available": ".kspace_op",
    "latent_charge_sum": ".kspace_op",
}

__all__ = list(_LAZY)


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        import importlib

        module = importlib.import_module(_LAZY[name], __name__)
        if _LAZY[name].rsplit(".", 1)[-1] == name:
            return module
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
