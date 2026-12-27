"""Real-space pair interaction kernels for SOG 2.0 (sole kernel definition of ``sog.v2``).

A kernel is defined in **real space** as a function :math:`K(r)` in Å⁻¹, so
charges in units of :math:`e` interact with energy :math:`k_e q_i q_j K(r_{ij})`
in eV, where :math:`k_e = 14.3996454784255` eV·Å.

Defining the kernel in real space eliminates the k-space / real-space
normalization mismatch (missing ``(2π σ²)^(-3/2)``) that plagued v1:

* Real-space SOG kernel:
  :math:`K(r) = \\sum_m a_m \\exp(-r^2 / (2\\sigma_m^2))`
* Contact (self) value:
  :math:`K(0) = \\sum_m a_m`
* 3D Fourier transform:
  :math:`\\hat K(k) = \\sum_m a_m (2\\pi)^{3/2} \\sigma_m^3 \\exp(-\\tfrac{1}{2}\\sigma_m^2 k^2)`
* Virial kernel :math:`K_v(k^2) = -2\\,\\partial \\hat K / \\partial(k^2)`:
  :math:`K_v(k^2) = \\sum_m a_m (2\\pi)^{3/2} \\sigma_m^5 \\exp(-\\tfrac{1}{2}\\sigma_m^2 k^2)`

Widths are stored as ``log_width = log(sigma)`` so they remain strictly positive
throughout training without zero-gradient traps at zero.

Aligned with ``deepmd-kit-sog/deepmd/dpmodel/long_range/kernel.py`` and
``latent_charge.py``.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence, Tuple, Union

import torch
import torch.nn as nn

#: Coulomb constant e^2 / (4 pi eps_0) in eV * Angstrom.
COULOMB_CONSTANT: float = 14.3996454784255

#: Canonical single-hop cutoff-to-width ratio: sigma_0 = r_cut / RCUT_TO_SIGMA.
#: At r_cut = 6.0 A this gives sigma_0 = 2.180230445405648 A.
RCUT_TO_SIGMA: float = 10.0 / 3.633717409009413

#: Width of the first Gaussian of the default SOGKernel ladder, in Angstrom.
SOG_DEFAULT_BASE_WIDTH: float = 2.180230445405648

#: Ratio of consecutive widths of the default SOGKernel ladder (u_{1/2}).
SOG_DEFAULT_B: float = 1.62976708826776469

#: Default number of Gaussian bands.
SOG_DEFAULT_M: int = 7

#: Operator kernel codes (must match op/long_range/charge_sum.h).
KERNEL_CODE_LES: int = 0
KERNEL_CODE_SOG: int = 1

_TWO_PI_3_2: float = (2.0 * math.pi) ** 1.5
_SQRT_TWO_OVER_PI: float = math.sqrt(2.0 / math.pi)

# Taylor coefficients of erf(x) / x in powers of x^2, matching deepmd-kit-sog.
_ERF_OVER_X_SERIES = (
    1.1283791670955126,
    -0.37612638903183754,
    0.11283791670955126,
    -0.026866170645131252,
    0.005223977625442188,
    -0.0008548327023450852,
    0.00012055332981789664,
    -1.492565035840625e-05,
    1.6462114365889246e-06,
)
_ERF_SERIES_X_SQ: float = 0.0625


def sog_default_ladder(
    r_cut: float,
    n_gaussian: int = SOG_DEFAULT_M,
    b: float = SOG_DEFAULT_B,
) -> Tuple[list[float], list[float]]:
    """Default real-space SOG widths and amplitudes from a single-hop cutoff.

    Always starts from one hop (``sigma_0 = r_cut / RCUT_TO_SIGMA``) rather
    than scaling by message-passing depth ``nlayers``: scaling with the full
    receptive field pushes Gaussians wider than typical periodic boxes, where
    only the dropped ``k = 0`` mode survives.

    Returns ``(widths, amplitudes)`` in Å and Å⁻¹ respectively, with
    ``a_k = sqrt(2/pi) * ln(b) / sigma_k``.
    """
    rcut = float(r_cut)
    if not math.isfinite(rcut) or rcut <= 0.0:
        raise ValueError(f"`r_cut` must be finite and positive, got {r_cut}")
    n = int(n_gaussian)
    if n < 1:
        raise ValueError(f"`n_gaussian` must be positive, got {n_gaussian}")
    ratio = float(b)
    if not math.isfinite(ratio) or ratio <= 1.0:
        raise ValueError(f"`b` must be finite and greater than 1, got {b}")
    sigma0 = rcut / RCUT_TO_SIGMA
    widths = [sigma0 * (ratio**k) for k in range(n)]
    c = _SQRT_TWO_OVER_PI * math.log(ratio)
    amplitudes = [c / w for w in widths]
    return widths, amplitudes


class BaseInteractionKernel(nn.Module):
    """Abstract real-space pair interaction kernel :math:`K(r)` in Å⁻¹."""

    TYPE: str = ""
    KERNEL_CODE: int = -1

    def __init__(self, trainable: bool = True) -> None:
        super().__init__()
        self.trainable = bool(trainable)

    def forward(self, r_sq: torch.Tensor) -> torch.Tensor:
        return self.evaluate(r_sq)

    def evaluate(self, r_sq: torch.Tensor) -> torch.Tensor:
        """Evaluate :math:`K(r)` on squared distances ``r_sq`` (Å²)."""
        raise NotImplementedError

    def evaluate_and_slope(
        self, r_sq: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(K(r), K'(r) / r)`` at squared distances ``r_sq`` (Å²)."""
        raise NotImplementedError

    def kspace(self, k_sq: torch.Tensor) -> torch.Tensor:
        """3D Fourier transform :math:`\\hat K(k)` on squared wave numbers (Å⁻²)."""
        raise NotImplementedError

    def kspace_virial(self, k_sq: torch.Tensor) -> torch.Tensor:
        """Virial kernel :math:`K_v(k^2) = -2\\,\\partial \\hat K / \\partial k^2` (Å⁵)."""
        raise NotImplementedError

    def contact_value(self, like: torch.Tensor) -> torch.Tensor:
        """Contact value :math:`K(0)` (Å⁻¹), matching dtype/device of ``like``."""
        raise NotImplementedError

    def kspace_cutoff(self, tolerance: float = 1e-8) -> float:
        """Wave-number cutoff :math:`k_{\\max}` (Å⁻¹) at relative weight ``tolerance``."""
        raise NotImplementedError

    def sigma_min(self) -> float:
        """Effective width of the narrowest Gaussian (Å), for :mod:`sog.v2.grid_rule`."""
        raise NotImplementedError

    def operator_arguments(self) -> Tuple[int, torch.Tensor]:
        """Return ``(kernel_code, coefficient_f64_cpu)`` for ``sogkspace::latent_charge_sum``."""
        raise NotImplementedError

    def version_stamp(self) -> Tuple[int, ...]:
        """Cheap version stamp for caching converted operator coefficients.

        Returns an empty tuple if any parameter is a FakeTensor/Proxy so
        symbolic tracing never calls ``data_ptr()`` or poisons eager caches.
        """
        stamp: list[int] = []
        for p in self.parameters():
            try:
                ptr = int(p.data_ptr())
            except RuntimeError:
                return ()
            stamp.append(int(getattr(p, "_version", -1)))
            stamp.append(ptr)
        return tuple(stamp)

    def to_state_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    @classmethod
    def from_state_dict(
        cls, data: Mapping[str, Any], *, trainable: bool | None = None
    ) -> "BaseInteractionKernel":
        kind = str(data.get("type", "")).lower()
        if kind == "sog":
            return SOGKernel.from_state_dict(data, trainable=trainable)
        if kind == "les":
            return LESKernel.from_state_dict(data, trainable=trainable)
        raise ValueError(f"unknown interaction kernel type {kind!r}")


class SOGKernel(BaseInteractionKernel):
    """Real-space Sum-of-Gaussians kernel :math:`K(r) = \\sum_m a_m e^{-r^2 / 2\\sigma_m^2}`.

    Parameters
    ----------
    amplitude
        Real-space amplitudes :math:`a_m` in Å⁻¹ (scalar or 1-D sequence/tensor).
    width
        Real-space Gaussian widths :math:`\\sigma_m > 0` in Å.
    n_gaussian
        Number of Gaussian bands when ``width`` is omitted.
    base_width
        First width :math:`\\sigma_0` in Å when ``width`` and ``r_cut`` are omitted.
    width_ratio
        Geometric ratio :math:`b > 1` between consecutive widths.
    r_cut
        Single-hop descriptor cutoff in Å; if given without ``width``, derives
        the default ladder via :func:`sog_default_ladder`.
    trainable
        Whether ``amplitude`` and ``log_width`` require gradients.
    dtype
        Parameter storage dtype (defaults to ``torch.float64``).
    """

    TYPE = "sog"
    KERNEL_CODE = KERNEL_CODE_SOG

    def __init__(
        self,
        amplitude: Union[float, Sequence[float], torch.Tensor, None] = None,
        width: Union[Sequence[float], torch.Tensor, None] = None,
        *,
        n_gaussian: int = SOG_DEFAULT_M,
        base_width: float | None = None,
        width_ratio: float | None = None,
        r_cut: float | None = None,
        trainable: bool = True,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__(trainable=trainable)
        if width is None:
            ratio = SOG_DEFAULT_B if width_ratio is None else float(width_ratio)
            if r_cut is not None:
                widths_list, amps_list = sog_default_ladder(
                    r_cut, n_gaussian=n_gaussian, b=ratio
                )
                w_t = torch.tensor(widths_list, dtype=dtype)
                if amplitude is None:
                    a_t = torch.tensor(amps_list, dtype=dtype)
                else:
                    a_t = torch.as_tensor(amplitude, dtype=dtype).reshape(-1)
            else:
                bw = SOG_DEFAULT_BASE_WIDTH if base_width is None else float(base_width)
                if n_gaussian < 1:
                    raise ValueError(f"`n_gaussian` must be positive, got {n_gaussian}")
                if not math.isfinite(bw) or bw <= 0.0:
                    raise ValueError(f"`base_width` must be positive, got {bw}")
                if not math.isfinite(ratio) or ratio <= 1.0:
                    raise ValueError(f"`width_ratio` must be > 1, got {ratio}")
                w_t = bw * torch.pow(
                    torch.tensor(ratio, dtype=dtype),
                    torch.arange(n_gaussian, dtype=dtype),
                )
                if amplitude is None:
                    a_t = (_SQRT_TWO_OVER_PI * math.log(ratio)) / w_t
                else:
                    a_t = torch.as_tensor(amplitude, dtype=dtype).reshape(-1)
        else:
            if amplitude is None:
                raise ValueError("`amplitude` is required when `width` is provided explicitly")
            w_t = torch.as_tensor(width, dtype=dtype).reshape(-1)
            a_t = torch.as_tensor(amplitude, dtype=dtype).reshape(-1)

        if w_t.numel() < 1 or not torch.isfinite(w_t).all() or (w_t <= 0.0).any():
            raise ValueError("`width` must hold finite positive values")
        if a_t.numel() == 1 and w_t.numel() > 1:
            a_t = a_t.expand_as(w_t).clone()
        if a_t.shape != w_t.shape or not torch.isfinite(a_t).all():
            raise ValueError("`amplitude` must be finite and scalar or match `width` length")

        self.amplitude = nn.Parameter(a_t.clone().to(dtype=dtype), requires_grad=self.trainable)
        self.log_width = nn.Parameter(
            torch.log(w_t.clone().to(dtype=dtype)), requires_grad=self.trainable
        )

    @classmethod
    def from_rcut(
        cls,
        r_cut: float,
        *,
        n_gaussian: int = SOG_DEFAULT_M,
        width_ratio: float = SOG_DEFAULT_B,
        trainable: bool = True,
        dtype: torch.dtype = torch.float64,
    ) -> "SOGKernel":
        """Construct the canonical single-hop SOG ladder from ``r_cut``."""
        return cls(
            r_cut=r_cut,
            n_gaussian=n_gaussian,
            width_ratio=width_ratio,
            trainable=trainable,
            dtype=dtype,
        )

    @classmethod
    def from_kspace_params(
        cls,
        amp_kspace: Union[Sequence[float], torch.Tensor],
        bw2: Union[Sequence[float], torch.Tensor],
        *,
        trainable: bool = True,
        dtype: torch.dtype = torch.float64,
    ) -> "SOGKernel":
        """Convert k-space ``(amp_internal, bw^2)`` into real-space ``SOGKernel``.

        Uses the exact inverse 3D Fourier relation:
        ``a_m = A_m * (2 pi bw^2_m)^(-3/2)``, ``sigma_m = sqrt(bw^2_m)``.
        """
        ak = torch.as_tensor(amp_kspace, dtype=dtype).reshape(-1)
        b2 = torch.as_tensor(bw2, dtype=dtype).reshape(-1)
        if b2.numel() < 1 or (b2 <= 0.0).any():
            raise ValueError("`bw2` must hold positive values")
        sigma = torch.sqrt(b2)
        amp_real = ak * (2.0 * math.pi * b2) ** (-1.5)
        return cls(amplitude=amp_real, width=sigma, trainable=trainable, dtype=dtype)

    @property
    def n_gaussian(self) -> int:
        return int(self.log_width.numel())

    def widths(self) -> torch.Tensor:
        """Gaussian widths :math:`\\sigma_m` in Å."""
        return torch.exp(self.log_width)

    def to_kspace_params(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(amp_internal, bw2)`` for ``K_hat(k) = sum amp_m exp(-0.5 bw2_m k^2)``."""
        w = self.widths()
        bw2 = w * w
        amp_k = self.amplitude * _TWO_PI_3_2 * (w * bw2)
        return amp_k, bw2

    def evaluate(self, r_sq: torch.Tensor) -> torch.Tensor:
        amp = self.amplitude.to(dtype=r_sq.dtype, device=r_sq.device)
        inv_2s2 = 0.5 * torch.exp(-2.0 * self.log_width.to(dtype=r_sq.dtype, device=r_sq.device))
        return torch.sum(amp * torch.exp(-r_sq.unsqueeze(-1) * inv_2s2), dim=-1)

    def evaluate_and_slope(
        self, r_sq: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        amp = self.amplitude.to(dtype=r_sq.dtype, device=r_sq.device)
        inv_s2 = torch.exp(-2.0 * self.log_width.to(dtype=r_sq.dtype, device=r_sq.device))
        g = torch.exp(-0.5 * r_sq.unsqueeze(-1) * inv_s2)
        val = torch.sum(amp * g, dim=-1)
        # K'(r)/r = sum_m (-a_m / sigma_m^2) exp(-r^2 / (2 sigma_m^2))
        slope = torch.sum((-amp * inv_s2) * g, dim=-1)
        return val, slope

    def kspace(self, k_sq: torch.Tensor) -> torch.Tensor:
        amp = self.amplitude.to(dtype=k_sq.dtype, device=k_sq.device)
        w = torch.exp(self.log_width.to(dtype=k_sq.dtype, device=k_sq.device))
        # Unroll over Gaussian bands (safe for Inductor double-backward).
        total = None
        for m in range(self.n_gaussian):
            wm = w[m]
            term = (_TWO_PI_3_2 * amp[m] * (wm * wm * wm)) * torch.exp((-0.5 * wm * wm) * k_sq)
            total = term if total is None else total + term
        assert total is not None
        return total

    def kspace_virial(self, k_sq: torch.Tensor) -> torch.Tensor:
        amp = self.amplitude.to(dtype=k_sq.dtype, device=k_sq.device)
        w = torch.exp(self.log_width.to(dtype=k_sq.dtype, device=k_sq.device))
        total = None
        for m in range(self.n_gaussian):
            wm = w[m]
            w2 = wm * wm
            term = (_TWO_PI_3_2 * amp[m] * (w2 * w2 * wm)) * torch.exp((-0.5 * w2) * k_sq)
            total = term if total is None else total + term
        assert total is not None
        return total

    def contact_value(self, like: torch.Tensor) -> torch.Tensor:
        return self.amplitude.to(dtype=like.dtype, device=like.device).sum()

    def kspace_cutoff(self, tolerance: float = 1e-8) -> float:
        return math.sqrt(2.0 * math.log(1.0 / float(tolerance))) / self.sigma_min()

    def sigma_min(self) -> float:
        with torch.utils._mode_utils.no_dispatch():
            return float(torch.exp(self.log_width.detach().to(torch.float64).min()).item())

    def operator_arguments(self) -> Tuple[int, torch.Tensor]:
        """Return ``(1, cat([amplitude, rate]))`` in float64 on CPU.

        ``rate = 1 / (2 ln(2) sigma^2)`` matches ``a_k 2^(-rate * r^2)`` in
        ``op/long_range/``.
        """
        amp64 = self.amplitude.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        lw64 = self.log_width.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
        rate = (0.5 / math.log(2.0)) * torch.exp(-2.0 * lw64)
        return KERNEL_CODE_SOG, torch.cat((amp64, rate), dim=0).contiguous()

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "format": "sog-v2-kernel",
            "version": 2,
            "type": self.TYPE,
            "trainable": self.trainable,
            "amplitude": self.amplitude.detach().cpu().clone(),
            "log_width": self.log_width.detach().cpu().clone(),
        }

    @classmethod
    def from_state_dict(
        cls, data: Mapping[str, Any], *, trainable: bool | None = None
    ) -> "SOGKernel":
        amp = torch.as_tensor(data["amplitude"], dtype=torch.float64).reshape(-1)
        lw = torch.as_tensor(data["log_width"], dtype=torch.float64).reshape(-1)
        is_trainable = bool(data.get("trainable", True)) if trainable is None else bool(trainable)
        obj = cls(
            amplitude=amp,
            width=torch.exp(lw),
            trainable=is_trainable,
            dtype=amp.dtype,
        )
        with torch.no_grad():
            obj.amplitude.copy_(amp)
            obj.log_width.copy_(lw)
        return obj

    def __repr__(self) -> str:
        return (
            f"SOGKernel(n_gaussian={self.n_gaussian}, "
            f"sigma_min={self.sigma_min():.4f}, trainable={self.trainable})"
        )


class LESKernel(BaseInteractionKernel):
    """Latent Ewald summation kernel :math:`K(r) = \\mathrm{erf}(\\alpha r) / r`."""

    TYPE = "les"
    KERNEL_CODE = KERNEL_CODE_LES

    def __init__(
        self,
        alpha: float = 1.0,
        *,
        trainable: bool = True,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__(trainable=trainable)
        a = float(alpha)
        if not math.isfinite(a) or a <= 0.0:
            raise ValueError(f"`alpha` must be finite and positive, got {alpha}")
        self.log_alpha = nn.Parameter(
            torch.tensor(math.log(a), dtype=dtype), requires_grad=self.trainable
        )

    def alpha(self) -> torch.Tensor:
        return torch.exp(self.log_alpha)

    def evaluate(self, r_sq: torch.Tensor) -> torch.Tensor:
        alpha = torch.exp(self.log_alpha.to(dtype=r_sq.dtype, device=r_sq.device))
        x_sq = (alpha * alpha) * r_sq
        near = x_sq < _ERF_SERIES_X_SQ
        x_far = torch.sqrt(torch.where(near, torch.ones_like(x_sq), x_sq))
        x_sq_near = torch.where(near, x_sq, torch.zeros_like(x_sq))
        series = torch.full_like(x_sq, _ERF_OVER_X_SERIES[-1])
        for c in reversed(_ERF_OVER_X_SERIES[:-1]):
            series = series * x_sq_near + c
        return alpha * torch.where(near, series, torch.erf(x_far) / x_far)

    def evaluate_and_slope(
        self, r_sq: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha = torch.exp(self.log_alpha.to(dtype=r_sq.dtype, device=r_sq.device))
        a2 = alpha * alpha
        x_sq = a2 * r_sq
        near = x_sq < _ERF_SERIES_X_SQ
        x_sq_near = torch.where(near, x_sq, torch.zeros_like(x_sq))
        series = torch.full_like(x_sq, _ERF_OVER_X_SERIES[-1])
        for c in reversed(_ERF_OVER_X_SERIES[:-1]):
            series = series * x_sq_near + c
        # d/d(x^2) [erf(x)/x] * 2 = slope in x -> multiply by alpha^3 for K'(r)/r
        dseries = torch.full_like(x_sq, 2.0 * (len(_ERF_OVER_X_SERIES) - 1) * _ERF_OVER_X_SERIES[-1])
        for n in range(len(_ERF_OVER_X_SERIES) - 2, 0, -1):
            dseries = dseries * x_sq_near + (2.0 * n * _ERF_OVER_X_SERIES[n])

        x_far = torch.sqrt(torch.where(near, torch.ones_like(x_sq), x_sq))
        x_sq_far = torch.where(near, torch.ones_like(x_sq), x_sq)
        val_far = torch.erf(x_far) / x_far
        slope_far = ((2.0 / math.sqrt(math.pi)) * torch.exp(-x_sq_far) - val_far) / x_sq_far
        val = alpha * torch.where(near, series, val_far)
        slope = (alpha * a2) * torch.where(near, dseries, slope_far)
        return val, slope

    def kspace(self, k_sq: torch.Tensor) -> torch.Tensor:
        alpha = torch.exp(self.log_alpha.to(dtype=k_sq.dtype, device=k_sq.device))
        return 4.0 * math.pi * torch.exp(-k_sq / (4.0 * alpha * alpha)) / k_sq

    def kspace_virial(self, k_sq: torch.Tensor) -> torch.Tensor:
        alpha = torch.exp(self.log_alpha.to(dtype=k_sq.dtype, device=k_sq.device))
        a2 = alpha * alpha
        tr = 4.0 * math.pi * torch.exp(-k_sq / (4.0 * a2)) / k_sq
        return tr * (1.0 / (2.0 * a2) + 2.0 / k_sq)

    def contact_value(self, like: torch.Tensor) -> torch.Tensor:
        alpha = torch.exp(self.log_alpha.to(dtype=like.dtype, device=like.device))
        return (2.0 / math.sqrt(math.pi)) * alpha

    def kspace_cutoff(self, tolerance: float = 1e-8) -> float:
        with torch.utils._mode_utils.no_dispatch():
            alpha = float(torch.exp(self.log_alpha.detach().to(torch.float64)).item())
        return 2.0 * alpha * math.sqrt(math.log(1.0 / float(tolerance)))

    def sigma_min(self) -> float:
        with torch.utils._mode_utils.no_dispatch():
            alpha = float(torch.exp(self.log_alpha.detach().to(torch.float64)).item())
        return 1.0 / (alpha * math.sqrt(2.0))

    def operator_arguments(self) -> Tuple[int, torch.Tensor]:
        alpha = torch.exp(self.log_alpha.detach().to(device="cpu", dtype=torch.float64)).reshape(1)
        return KERNEL_CODE_LES, alpha.contiguous()

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "format": "sog-v2-kernel",
            "version": 2,
            "type": self.TYPE,
            "trainable": self.trainable,
            "log_alpha": self.log_alpha.detach().cpu().clone(),
        }

    @classmethod
    def from_state_dict(
        cls, data: Mapping[str, Any], *, trainable: bool | None = None
    ) -> "LESKernel":
        la = torch.as_tensor(data["log_alpha"], dtype=torch.float64).reshape(())
        is_trainable = bool(data.get("trainable", True)) if trainable is None else bool(trainable)
        obj = cls(
            alpha=float(torch.exp(la).item()),
            trainable=is_trainable,
            dtype=la.dtype,
        )
        with torch.no_grad():
            obj.log_alpha.copy_(la)
        return obj

    def __repr__(self) -> str:
        return f"LESKernel(alpha={float(self.alpha().item()):.4f}, trainable={self.trainable})"


__all__ = [
    "COULOMB_CONSTANT",
    "RCUT_TO_SIGMA",
    "SOG_DEFAULT_BASE_WIDTH",
    "SOG_DEFAULT_B",
    "SOG_DEFAULT_M",
    "KERNEL_CODE_LES",
    "KERNEL_CODE_SOG",
    "sog_default_ladder",
    "BaseInteractionKernel",
    "SOGKernel",
    "LESKernel",
]
