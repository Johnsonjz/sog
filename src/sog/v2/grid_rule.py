"""Mesh spacing from the measured grid-error laws (single source of truth).

Ported directly from ``deepmd-kit-sog/deepmd/dpmodel/long_range/grid_rule.py``.
Every consumer (Python PME, CUDA ``sogkspace::latent_charge_sum``, tests, docs)
derives ``spacing`` here — never duplicate error-law constants in C++.
"""

from __future__ import annotations

import math

#: Default energy-relative (k-space normalised) accuracy target.
DEFAULT_ACCURACY: float = 1e-4

#: CubeS2 optimal assignment parameters (Predescu et al., JCP 153, 224117 (2020)).
CUBES2_XI = {4: 0.5773502691896258, 6: 0.6503998764035732}

#: ``(backend, order) -> (C, p, provenance)`` for AD weight-differentiated force error.
FORCE_RULE = {
    ("bspline", 4): (1.70e-1, 3.5, "measured"),
    ("bspline", 5): (9.32e-2, 4.5, "interpolated"),
    ("bspline", 6): (5.12e-2, 6.0, "measured"),
    ("bspline", 7): (2.82e-2, 7.0, "extrapolated"),
    ("bspline", 8): (1.55e-2, 8.0, "extrapolated"),
    ("midtown", 4): (1.96e-1, 3.0, "measured"),
    ("midtown", 6): (1.52e-1, 5.0, "measured"),
    ("quads", 4): (1.71e-1, 3.5, "measured"),
    ("quads", 6): (9.29e-2, 5.5, "measured"),
}

#: ``(backend, order) -> (C, p, provenance)`` for Fourier-differentiated ``ik`` force error.
IK_FORCE_RULE = {
    ("midtown", 4): (1.89e-2, 4.0, "measured"),
    ("midtown", 6): (1.83e-2, 6.0, "measured"),
    ("quads", 4): (1.55e-2, 4.0, "measured"),
    ("quads", 6): (9.92e-3, 6.0, "measured"),
}

#: ``(backend, order) -> (C, p, provenance)`` for k-space-normalised energy error ``|dE| / |E_k|``.
ENERGY_RULE = {
    ("bspline", 4): (3.33e-2, 4.0, "measured"),
    ("bspline", 5): (1.53e-2, 5.0, "interpolated"),
    ("bspline", 6): (7.01e-3, 6.0, "measured"),
    ("bspline", 7): (3.22e-3, 7.0, "extrapolated"),
    ("bspline", 8): (1.48e-3, 8.0, "extrapolated"),
    ("midtown", 4): (3.81e-3, 4.0, "measured"),
    ("midtown", 6): (4.03e-3, 6.0, "measured"),
    ("quads", 4): (3.39e-3, 4.0, "measured"),
    ("quads", 6): (1.81e-3, 6.0, "measured"),
}

_BSPLINE_C4 = 1.70e-1
_BSPLINE_P4 = 3.5
_BSPLINE_C_RATIO = 1.82
_BSPLINE_E_C4 = 3.33e-2
_BSPLINE_E_C_RATIO = 2.18

#: Fallback Nyquist spacing fraction for high-order extrapolated B-spline (>=7).
PME_SPACING_FRACTION = 0.75


def effective_order(backend: str, order: int) -> int:
    """Spline order actually evaluated by ``backend`` (midtown/quads support 4 or 6)."""
    if str(backend) in ("midtown", "quads"):
        return 4 if int(order) == 4 else 6
    return int(order)


def rule(backend: str, order: int, force_mode: str = "ad") -> tuple[float, float, str]:
    """``(C, p, provenance)`` for a backend, spline order, and force mode."""
    key = (str(backend), int(order))
    if str(force_mode) == "ik":
        if str(backend) not in ("midtown", "quads"):
            raise ValueError(
                "`force_mode='ik'` is only defined for the 'midtown' and 'quads' backends"
            )
        if key not in IK_FORCE_RULE:
            raise ValueError(
                f"no ik grid rule for backend {backend!r} at order {order} (supported: 4 or 6)"
            )
        return IK_FORCE_RULE[key]
    if key in FORCE_RULE:
        return FORCE_RULE[key]
    if backend == "bspline":
        c = _BSPLINE_C4 * _BSPLINE_C_RATIO ** -(int(order) - 4)
        p = _BSPLINE_P4 + (int(order) - 4)
        return c, p, "extrapolated"
    raise ValueError(
        f"no grid rule for backend {backend!r} at order {order} (supported: 4 or 6)"
    )


def energy_rule(backend: str, order: int) -> tuple[float, float, str]:
    """``(C, p, provenance)`` for the energy-relative error law ``|dE| / |E_k|``."""
    key = (str(backend), int(order))
    if key in ENERGY_RULE:
        return ENERGY_RULE[key]
    if backend == "bspline":
        c = _BSPLINE_E_C4 * _BSPLINE_E_C_RATIO ** -(int(order) - 4)
        return c, float(order), "extrapolated"
    raise ValueError(f"no energy rule for backend {backend!r} at order {order}")


def spacing(
    backend: str,
    order: int,
    sigma_min: float,
    k_max: float,
    accuracy: float = DEFAULT_ACCURACY,
    force_mode: str = "ad",
    metric: str = "energy",
) -> float:
    """Largest mesh spacing (Å) that reaches ``accuracy``.

    * ``metric="energy"`` (default): sizes from :data:`ENERGY_RULE` so AD and ``ik``
      share one grid at a given ``accuracy``.
    * ``metric="force"``: sizes from :data:`FORCE_RULE` (AD) or :data:`IK_FORCE_RULE` (``ik``).
    """
    if not (accuracy > 0.0) or not math.isfinite(accuracy):
        raise ValueError(f"accuracy must be finite and positive, got {accuracy}")
    eff_order = effective_order(backend, order)
    metric = str(metric)
    if metric == "energy":
        c, p, _ = energy_rule(backend, eff_order)
    elif metric == "force":
        c, p, _ = rule(backend, eff_order, force_mode=force_mode)
    else:
        raise ValueError(f"metric must be 'energy' or 'force', got {metric!r}")
    d = float(sigma_min) * (float(accuracy) / c) ** (1.0 / float(p))
    if str(backend) == "midtown":
        xi = CUBES2_XI.get(eff_order)
        if xi is not None:
            d = min(d, 0.95 * float(sigma_min) / (math.sqrt(2.0) * xi))
    if str(backend) == "bspline" and eff_order >= 7:
        d = min(d, PME_SPACING_FRACTION * math.pi / float(k_max))
    return d


__all__ = [
    "DEFAULT_ACCURACY",
    "CUBES2_XI",
    "FORCE_RULE",
    "IK_FORCE_RULE",
    "ENERGY_RULE",
    "PME_SPACING_FRACTION",
    "effective_order",
    "rule",
    "energy_rule",
    "spacing",
]
