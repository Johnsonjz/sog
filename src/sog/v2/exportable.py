"""Trace-safe pure-PyTorch long-range reference solver (CPU/CUDA, periodic + non-periodic).

Built exclusively on the real-space kernel contract (:class:`sog.v2.kernel.SOGKernel`
and :class:`sog.v2.kernel.LESKernel`).  Contains no host syncs (``.item()`` /
``.tolist()``) and no data-dependent Python control flow, so it can be traced
by ``make_fx`` / ``torch.export`` / AOTInductor without the CUDA op library.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from .kernel import COULOMB_CONSTANT, BaseInteractionKernel, LESKernel, SOGKernel

_TWO_PI = 2.0 * math.pi


class TraceableLongRangeSolver(nn.Module):
    """Static-grid periodic + direct non-periodic solver with analytic derivatives.

    Produces the exact same 5-tuple contract as ``sogkspace::latent_charge_sum``:
    ``(atom_energy, charge_gradient, force, atom_virial, virial)``.
    """

    def __init__(
        self,
        kernel: BaseInteractionKernel,
        *,
        k_max: Optional[float] = None,
        nk: int = 16,
        nk0: Optional[int] = None,
        nk1: Optional[int] = None,
        nk2: Optional[int] = None,
        channel: int = 0,
        prefactor: float = COULOMB_CONSTANT,
        kspace_tolerance: float = 1e-8,
    ) -> None:
        super().__init__()
        if not isinstance(kernel, BaseInteractionKernel):
            raise TypeError(
                f"expected BaseInteractionKernel (SOGKernel/LESKernel), got {type(kernel).__name__}"
            )
        self._kernel_type = kernel.TYPE
        if isinstance(kernel, SOGKernel):
            self._amp = tuple(float(x) for x in kernel.amplitude.detach().to(torch.float64).tolist())
            self._width = tuple(float(x) for x in kernel.widths().detach().to(torch.float64).tolist())
            self._alpha = None
        elif isinstance(kernel, LESKernel):
            self._amp = ()
            self._width = ()
            self._alpha = float(kernel.alpha().detach().to(torch.float64).item())
        else:
            raise TypeError(f"unsupported kernel type {type(kernel).__name__}")

        self.k_max = float(
            kernel.kspace_cutoff(kspace_tolerance) if k_max is None else k_max
        )
        self.nk0 = int(nk if nk0 is None else nk0)
        self.nk1 = int(nk if nk1 is None else nk1)
        self.nk2 = int(nk if nk2 is None else nk2)
        self.channel = int(channel)
        self.prefactor = float(prefactor)

    @classmethod
    def from_kernel(
        cls,
        kernel: BaseInteractionKernel,
        *,
        box_size_max: Optional[float] = None,
        nk: int = 16,
        k_max: Optional[float] = None,
        kspace_tolerance: float = 1e-8,
        channel: int = 0,
        prefactor: float = COULOMB_CONSTANT,
    ) -> "TraceableLongRangeSolver":
        km = float(kernel.kspace_cutoff(kspace_tolerance) if k_max is None else k_max)
        if box_size_max is not None:
            nk = max(1, int(math.ceil(float(box_size_max) * km / _TWO_PI)))
        return cls(
            kernel,
            k_max=km,
            nk=nk,
            channel=channel,
            prefactor=prefactor,
            kspace_tolerance=kspace_tolerance,
        )

    def _eval_kspace(self, k_sq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self._kernel_type == "sog":
            c = (2.0 * math.pi) ** 1.5
            kfac = None
            kvir = None
            for a, s in zip(self._amp, self._width):
                s2 = s * s
                e = torch.exp((-0.5 * s2) * k_sq)
                t = (c * a * (s2 * s)) * e
                tv = (c * a * (s2 * s2 * s)) * e
                kfac = t if kfac is None else kfac + t
                kvir = tv if kvir is None else kvir + tv
            assert kfac is not None and kvir is not None
            return kfac, kvir
        assert self._alpha is not None
        a2 = self._alpha * self._alpha
        kfac = (4.0 * math.pi) * torch.exp(-k_sq / (4.0 * a2)) / k_sq
        kvir = kfac * (1.0 / (2.0 * a2) + 2.0 / k_sq)
        return kfac, kvir

    def _contact_value(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        if self._kernel_type == "sog":
            return torch.tensor(sum(self._amp), dtype=dtype, device=device)
        assert self._alpha is not None
        return torch.tensor((2.0 / math.sqrt(math.pi)) * self._alpha, dtype=dtype, device=device)

    def _eval_realspace_and_slope(
        self, r_sq: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._kernel_type == "sog":
            val = None
            slope = None
            for a, s in zip(self._amp, self._width):
                inv_s2 = 1.0 / (s * s)
                g = torch.exp((-0.5 * inv_s2) * r_sq)
                tv = a * g
                ts = (-a * inv_s2) * g
                val = tv if val is None else val + tv
                slope = ts if slope is None else slope + ts
            assert val is not None and slope is not None
            return val, slope
        assert self._alpha is not None
        a = self._alpha
        a2 = a * a
        x_sq = a2 * r_sq
        near = x_sq < 0.0625
        x_sq_near = torch.where(near, x_sq, torch.zeros_like(x_sq))
        from .kernel import _ERF_OVER_X_SERIES

        series = torch.full_like(x_sq, _ERF_OVER_X_SERIES[-1])
        for c in reversed(_ERF_OVER_X_SERIES[:-1]):
            series = series * x_sq_near + c
        dseries = torch.full_like(
            x_sq, 2.0 * (len(_ERF_OVER_X_SERIES) - 1) * _ERF_OVER_X_SERIES[-1]
        )
        for n in range(len(_ERF_OVER_X_SERIES) - 2, 0, -1):
            dseries = dseries * x_sq_near + (2.0 * n * _ERF_OVER_X_SERIES[n])
        x_far = torch.sqrt(torch.where(near, torch.ones_like(x_sq), x_sq))
        x_sq_far = torch.where(near, torch.ones_like(x_sq), x_sq)
        val_far = torch.erf(x_far) / x_far
        slope_far = ((2.0 / math.sqrt(math.pi)) * torch.exp(-x_sq_far) - val_far) / x_sq_far
        return a * torch.where(near, series, val_far), (a * a2) * torch.where(
            near, dseries, slope_far
        )

    def _apply_constraint(
        self,
        charge: torch.Tensor,
        weight: torch.Tensor,
        total_charge: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-frame constraint projection: q = w * (c - shift) on ``self.channel``."""
        q = charge * weight[:, None]
        count = torch.clamp(weight.sum(), min=1.0)
        if self.channel >= 0:
            shift = (q[:, self.channel].sum() - total_charge.reshape(-1)[0]) / count
            parts = []
            for c in range(q.shape[1]):
                if c == self.channel:
                    parts.append((q[:, c] - shift * weight).unsqueeze(1))
                else:
                    parts.append(q[:, c : c + 1])
            q = torch.cat(parts, dim=1)
        return q, count

    def _constraint_vjp(
        self, potential: torch.Tensor, weight: torch.Tensor, count: torch.Tensor
    ) -> torch.Tensor:
        grad_q = potential * weight[:, None]
        if self.channel >= 0:
            mean = grad_q[:, self.channel].sum() / count
            parts = []
            for c in range(grad_q.shape[1]):
                if c == self.channel:
                    parts.append((grad_q[:, c] - mean * weight).unsqueeze(1))
                else:
                    parts.append(grad_q[:, c : c + 1])
            grad_q = torch.cat(parts, dim=1)
        return grad_q

    def solve_nonperiodic(
        self,
        coord: torch.Tensor,
        charge: torch.Tensor,
        *,
        node_mask: Optional[torch.Tensor] = None,
        total_charge: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Trace-safe single-frame non-periodic direct pair sum."""
        if charge.dim() == 1:
            charge = charge.unsqueeze(1)
        n = coord.shape[0]
        dtype, device = coord.dtype, coord.device
        weight = (
            torch.ones(n, dtype=dtype, device=device)
            if node_mask is None
            else node_mask.to(dtype=dtype, device=device)
        )
        qtot = (
            torch.zeros(1, dtype=dtype, device=device)
            if total_charge is None
            else total_charge.to(dtype=dtype, device=device)
        )
        q, count = self._apply_constraint(charge.to(dtype), weight, qtot)

        d = coord.unsqueeze(1) - coord.unsqueeze(0)  # (N, N, 3)
        r_sq = torch.sum(d * d, dim=-1)  # (N, N)
        val, slope = self._eval_realspace_and_slope(r_sq)
        eye = torch.eye(n, dtype=torch.bool, device=device)
        val = val.masked_fill(eye, 0.0)
        slope = slope.masked_fill(eye, 0.0)

        # potential_i = prefactor * sum_{j!=i} K(r_ij) q_j
        potential = self.prefactor * (val @ q)  # (N, C)
        atom_energy = 0.5 * torch.sum(q * potential, dim=-1, keepdim=True)

        # pair_q_ij = q_i . q_j
        pair_q = q @ q.transpose(0, 1)  # (N, N)
        strength = pair_q * slope  # (N, N)
        # F_i = -prefactor * sum_{j!=i} (q_i . q_j) (K'/r) (r_i - r_j)
        force = -self.prefactor * torch.sum(strength.unsqueeze(-1) * d, dim=1)
        # W_i = -0.5 * prefactor * sum_{j!=i} (q_i . q_j) (K'/r) (r_i - r_j) (x) (r_i - r_j)
        atom_virial = -0.5 * self.prefactor * torch.einsum(
            "ij,ija,ijb->iab", strength, d, d
        ).reshape(n, 9)
        virial = atom_virial.sum(dim=0, keepdim=True)
        charge_gradient = self._constraint_vjp(potential, weight, count)
        return atom_energy, charge_gradient, force, atom_virial, virial

    def solve_periodic(
        self,
        coord: torch.Tensor,
        charge: torch.Tensor,
        box: torch.Tensor,
        *,
        node_mask: Optional[torch.Tensor] = None,
        total_charge: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Trace-safe single-frame periodic static-grid direct k-sum (orthorhombic & triclinic)."""
        if charge.dim() == 1:
            charge = charge.unsqueeze(1)
        n = coord.shape[0]
        dtype, device = coord.dtype, coord.device
        weight = (
            torch.ones(n, dtype=dtype, device=device)
            if node_mask is None
            else node_mask.to(dtype=dtype, device=device)
        )
        qtot = (
            torch.zeros(1, dtype=dtype, device=device)
            if total_charge is None
            else total_charge.to(dtype=dtype, device=device)
        )
        q, count = self._apply_constraint(charge.to(dtype), weight, qtot)

        cell = box.reshape(3, 3).to(dtype=dtype, device=device)
        inv = torch.linalg.inv(cell)
        vol = torch.abs(torch.linalg.det(cell))

        n1 = torch.arange(-self.nk0, self.nk0 + 1, dtype=dtype, device=device)
        n2 = torch.arange(-self.nk1, self.nk1 + 1, dtype=dtype, device=device)
        n3 = torch.arange(-self.nk2, self.nk2 + 1, dtype=dtype, device=device)
        s1, s2, s3 = n1.numel(), n2.numel(), n3.numel()
        k_grid = torch.stack(
            (
                n1.view(s1, 1, 1).expand(s1, s2, s3),
                n2.view(1, s2, 1).expand(s1, s2, s3),
                n3.view(1, 1, s3).expand(s1, s2, s3),
            ),
            dim=0,
        ).reshape(3, -1)  # (3, Nk)

        # kvec_k = 2 pi * (cell^{-1} @ n_k), row-major cell (rows = lattice vectors)
        kvec = (_TWO_PI * (inv @ k_grid)).transpose(0, 1)  # (Nk, 3)
        k_sq = torch.sum(kvec * kvec, dim=-1)  # (Nk,)
        zero = (k_grid[0] == 0) & (k_grid[1] == 0) & (k_grid[2] == 0)
        mask = (~zero) & (k_sq <= self.k_max * self.k_max)
        safe_k_sq = torch.where(mask, k_sq, torch.ones_like(k_sq))
        kf_raw, kv_raw = self._eval_kspace(safe_k_sq)
        mk = mask.to(dtype)
        kf = kf_raw * mk  # (Nk,)
        kv = kv_raw * mk  # (Nk,)

        phase = coord @ kvec.transpose(0, 1)  # (N, Nk)
        cos_p = torch.cos(phase)
        sin_p = torch.sin(phase)
        s_re = q.transpose(0, 1) @ cos_p  # (C, Nk)
        s_im = q.transpose(0, 1) @ sin_p  # (C, Nk)

        # potential_i^c = (prefactor / V) * sum_k K(k) (S_re cos + S_im sin) - prefactor K(0) q_i^c
        potential = (
            (self.prefactor / vol)
            * (cos_p @ (kf[None, :] * s_re).transpose(0, 1) + sin_p @ (kf[None, :] * s_im).transpose(0, 1))
            - self.prefactor * self._contact_value(dtype, device) * q
        )
        atom_energy = 0.5 * torch.sum(q * potential, dim=-1, keepdim=True)

        # F_i = -(prefactor / V) sum_c q_i^c sum_k K(k) k (S_im^c cos - S_re^c sin)
        #     = -(prefactor / V) sum_k K(k) k [ (q_i . S_im) cos - (q_i . S_re) sin ]
        qs_im = q @ s_im  # (N, Nk)
        qs_re = q @ s_re  # (N, Nk)
        mix = qs_im * cos_p - qs_re * sin_p  # (N, Nk)
        force = -(self.prefactor / vol) * ((mix * kf[None, :]) @ kvec)  # (N, 3)

        # Complete box-strain virial W = (prefactor / 2V) sum_k [K delta_ab - K_v k_a k_b] sum_c |S_c|^2
        s_sq = torch.sum(s_re * s_re + s_im * s_im, dim=0)  # (Nk,)
        diag = torch.sum(kf * s_sq)
        quad = (kvec * (kv * s_sq)[:, None]).transpose(0, 1) @ kvec  # (3, 3)
        eye3 = torch.eye(3, dtype=dtype, device=device)
        vir_3x3 = (self.prefactor / (2.0 * vol)) * (diag * eye3 - quad)

        moment = force[:, :, None] * coord[:, None, :]
        rest = (vir_3x3 - (moment * weight[:, None, None]).sum(dim=0)) / count
        atom_virial = (moment + rest * weight[:, None, None]).reshape(n, 9)
        virial = vir_3x3.reshape(1, 9)
        charge_gradient = self._constraint_vjp(potential, weight, count)
        return atom_energy, charge_gradient, force, atom_virial, virial

    def solve(
        self,
        coord: torch.Tensor,
        charge: torch.Tensor,
        box: Optional[torch.Tensor] = None,
        *,
        node_mask: Optional[torch.Tensor] = None,
        total_charge: Optional[torch.Tensor] = None,
        detach: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Solve periodic (``box is not None``) or non-periodic (``box is None``).

        Detaches outputs by default to match ``sogkspace::latent_charge_sum``
        (a value-only inference op).
        """
        if box is None:
            outs = self.solve_nonperiodic(
                coord, charge, node_mask=node_mask, total_charge=total_charge
            )
        else:
            outs = self.solve_periodic(
                coord, charge, box, node_mask=node_mask, total_charge=total_charge
            )
        if detach:
            return tuple(t.detach() for t in outs)  # type: ignore[return-value]
        return outs


__all__ = ["TraceableLongRangeSolver"]
