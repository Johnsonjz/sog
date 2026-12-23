"""Autograd-native training solver built directly on real-space :class:`BaseInteractionKernel`.

Supports:
* **Non-periodic frames** (``cell=None`` or near-zero volume): exact real-space
  pair sum :math:`E = \\tfrac{1}{2} k_e \\sum_{i \\ne j} (q_i \\cdot q_j) K(r_{ij})`
  with optional chunking to keep memory bounded on large systems.
* **Periodic frames — ``mode="direct"``** (recommended for training): exact
  reciprocal-space sum within ``kernel.kspace_cutoff(kspace_tolerance)``, zero
  mesh aliasing, triclinic-safe, batched fast path for canonical batches, exact
  closed-form self-energy :math:`\\tfrac{1}{2} k_e K(0) \\sum q^2`.
* **Periodic frames — ``mode="pme"``**: smooth cardinal B-spline PME mesh sized
  via :mod:`sog.v2.grid_rule`, fully differentiable through PyTorch autograd.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from .v2 import grid_rule
from .v2.kernel import COULOMB_CONSTANT, BaseInteractionKernel
from .v2.kspace_op import _bspline, _bspline_integer_weights, _next_even_2357

_TWO_PI = 2.0 * math.pi


class LongRangeTrainingSolver(nn.Module):
    """Differentiable training-side electrostatics solver for ``SOGKernel`` / ``LESKernel``."""

    def __init__(
        self,
        kernel: BaseInteractionKernel,
        *,
        mode: str = "direct",
        kspace_tolerance: float = 1e-8,
        pme_order: int = 6,
        pme_accuracy: float = grid_rule.DEFAULT_ACCURACY,
        pme_spacing: Optional[float] = None,
        remove_self_interaction: bool = True,
        prefactor: float = COULOMB_CONSTANT,
        realspace_chunk_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        if not isinstance(kernel, BaseInteractionKernel):
            raise TypeError(
                f"expected BaseInteractionKernel (SOGKernel/LESKernel), got {type(kernel).__name__}"
            )
        mode = str(mode).strip().lower()
        if mode not in ("direct", "pme"):
            raise ValueError(f"`mode` must be 'direct' or 'pme', got {mode!r}")
        if not (0.0 < float(kspace_tolerance) < 1.0):
            raise ValueError(f"`kspace_tolerance` must be in (0, 1), got {kspace_tolerance}")
        if int(pme_order) < 2:
            raise ValueError(f"`pme_order` must be >= 2, got {pme_order}")

        self.kernel = kernel
        self.mode = mode
        self.kspace_tolerance = float(kspace_tolerance)
        self.pme_order = int(pme_order)
        self.pme_accuracy = float(pme_accuracy)
        self.pme_spacing = float(pme_spacing) if pme_spacing is not None else None
        self.remove_self_interaction = bool(remove_self_interaction)
        self.prefactor = float(prefactor)
        self.realspace_chunk_size = (
            int(realspace_chunk_size) if realspace_chunk_size is not None else None
        )
        self._kgrid_cache: dict[tuple[str, str, int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def _pme_spacing(self) -> float:
        if self.pme_spacing is not None:
            return self.pme_spacing
        return grid_rule.spacing(
            "bspline",
            self.pme_order,
            self.kernel.sigma_min(),
            self.kernel.kspace_cutoff(self.kspace_tolerance),
            accuracy=self.pme_accuracy,
            force_mode="ad",
            metric="energy",
        )

    def _kgrid_base(
        self, nk: tuple[int, int, int], device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (str(device), str(dtype), nk[0], nk[1], nk[2])
        cached = self._kgrid_cache.get(key)
        if cached is not None:
            return cached
        n1 = torch.arange(-nk[0], nk[0] + 1, device=device, dtype=dtype)
        n2 = torch.arange(-nk[1], nk[1] + 1, device=device, dtype=dtype)
        n3 = torch.arange(-nk[2], nk[2] + 1, device=device, dtype=dtype)
        gx, gy, gz = torch.meshgrid(n1, n2, n3, indexing="ij")
        k_int = torch.stack((gx, gy, gz), dim=0).reshape(3, -1)  # (3, G)
        zero = (k_int[0] == 0) & (k_int[1] == 0) & (k_int[2] == 0)
        if len(self._kgrid_cache) >= 16:
            self._kgrid_cache.pop(next(iter(self._kgrid_cache)))
        self._kgrid_cache[key] = (k_int, zero)
        return k_int, zero

    def compute_realspace(self, r: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Exact real-space pair sum :math:`\\frac{1}{2} k_e \\sum_{i \\ne j} (q_i \\cdot q_j) K(r_{ij})`."""
        if q.dim() == 1:
            q = q.unsqueeze(1)
        n = r.shape[0]
        if n == 0:
            return r.new_zeros(())
        chunk = self.realspace_chunk_size
        if chunk is None or n <= chunk:
            d = r.unsqueeze(1) - r.unsqueeze(0)  # (N, N, 3)
            r_sq = torch.sum(d * d, dim=-1)  # (N, N)
            k_mat = self.kernel.evaluate(r_sq)
            if self.remove_self_interaction:
                eye = torch.eye(n, dtype=torch.bool, device=r.device)
                k_mat = k_mat.masked_fill(eye, 0.0)
            pair_q = q @ q.transpose(0, 1)  # (N, N)
            return 0.5 * self.prefactor * torch.sum(pair_q * k_mat)

        # Memory-bounded chunked evaluation for large non-periodic frames.
        total = r.new_zeros(())
        idx_all = torch.arange(n, device=r.device)
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            r_blk = r[start:end]
            q_blk = q[start:end]
            d = r_blk.unsqueeze(1) - r.unsqueeze(0)  # (B, N, 3)
            r_sq = torch.sum(d * d, dim=-1)
            k_blk = self.kernel.evaluate(r_sq)
            if self.remove_self_interaction:
                row_idx = idx_all[start:end].unsqueeze(1)
                k_blk = k_blk.masked_fill(row_idx == idx_all.unsqueeze(0), 0.0)
            pair_q = q_blk @ q.transpose(0, 1)
            total = total + torch.sum(pair_q * k_blk)
        return 0.5 * self.prefactor * total

    def compute_periodic_direct(
        self, r: torch.Tensor, q: torch.Tensor, cell: torch.Tensor, k_max: float
    ) -> torch.Tensor:
        """Exact direct reciprocal-space sum for one periodic frame (orthorhombic or triclinic)."""
        if q.dim() == 1:
            q = q.unsqueeze(1)
        dtype, device = r.dtype, r.device
        box = cell.to(dtype=dtype, device=device)
        vol = torch.abs(torch.linalg.det(box))
        inv = torch.linalg.inv(box)

        norms = torch.linalg.norm(box.detach(), dim=1)
        nk = tuple(max(1, int(math.ceil(float(v.item()) * k_max / _TWO_PI))) for v in norms)
        k_int, zero = self._kgrid_base(nk, device, dtype)

        kvec = (_TWO_PI * (inv @ k_int)).transpose(0, 1)  # (G, 3)
        k_sq = torch.sum(kvec * kvec, dim=-1)
        mask = (~zero) & (k_sq <= k_max * k_max)

        # Exploit Friedel symmetry K(k) = K(-k), |S(k)|^2 = |S(-k)|^2.
        half = (
            (kvec[:, 0] > 0)
            | ((kvec[:, 0] == 0) & (kvec[:, 1] > 0))
            | ((kvec[:, 0] == 0) & (kvec[:, 1] == 0) & (kvec[:, 2] > 0))
        )
        sel = mask & half
        if bool(sel.any()):
            kvec_s = kvec[sel]
            k_sq_s = k_sq[sel]
            kfac = self.kernel.kspace(k_sq_s)  # (K,)
            phase = r @ kvec_s.transpose(0, 1)  # (N, K)
            s_re = q.transpose(0, 1) @ torch.cos(phase)  # (C, K)
            s_im = q.transpose(0, 1) @ torch.sin(phase)
            s_sq = torch.sum(s_re * s_re + s_im * s_im, dim=0)  # (K,)
            # Factor 2 for half-sphere cancels the 1/2 in 1/(2V).
            e_recip = torch.sum(kfac * s_sq) / vol
        else:
            e_recip = r.new_zeros(())

        if self.remove_self_interaction:
            e_self = 0.5 * self.kernel.contact_value(q) * torch.sum(q * q)
            e_recip = e_recip - e_self
        return self.prefactor * e_recip

    def compute_periodic_direct_batched(
        self,
        r: torch.Tensor,
        q: torch.Tensor,
        cell: torch.Tensor,
        nloc_per_frame: list[int],
        k_max: float,
    ) -> torch.Tensor:
        """Batched direct k-sum over canonical contiguous frames (uniform or padded)."""
        nf = len(nloc_per_frame)
        n_max = max(nloc_per_frame)
        uniform = min(nloc_per_frame) == n_max
        dtype, device = r.dtype, r.device
        nch = q.shape[1]

        if uniform:
            r_f = r.view(nf, n_max, 3)
            q_f = q.view(nf, n_max, nch)
        else:
            r_f = r.new_zeros(nf, n_max, 3)
            q_f = q.new_zeros(nf, n_max, nch)
            off = 0
            for i, nl in enumerate(nloc_per_frame):
                if nl > 0:
                    r_f[i, :nl] = r[off : off + nl]
                    q_f[i, :nl] = q[off : off + nl]
                    off += nl

        box = cell.to(dtype=dtype, device=device)
        vol = torch.abs(torch.linalg.det(box))  # (nf,)
        inv = torch.linalg.inv(box)  # (nf, 3, 3)

        max_norms = torch.linalg.norm(box.detach(), dim=2).max(dim=0).values
        nk = tuple(max(1, int(math.ceil(float(v.item()) * k_max / _TWO_PI))) for v in max_norms)
        k_int, zero = self._kgrid_base(nk, device, dtype)

        g_cart = _TWO_PI * torch.einsum("fik,kG->fiG", inv, k_int)  # (nf, 3, G)
        k_sq = torch.sum(g_cart * g_cart, dim=1)  # (nf, G)
        mask = (~zero).unsqueeze(0) & (k_sq <= k_max * k_max)
        safe_k_sq = torch.where(mask, k_sq, torch.ones_like(k_sq))
        kfac = torch.where(mask, self.kernel.kspace(safe_k_sq), torch.zeros_like(k_sq))

        phase = torch.einsum("fnd,fdG->fnG", r_f, g_cart)
        s_re = torch.einsum("fnc,fnG->fcG", q_f, torch.cos(phase))
        s_im = torch.einsum("fnc,fnG->fcG", q_f, torch.sin(phase))
        s_sq = torch.sum(s_re * s_re + s_im * s_im, dim=1)  # (nf, G)
        e_recip = torch.sum(kfac * s_sq, dim=1) / (2.0 * vol)

        if self.remove_self_interaction:
            e_self = 0.5 * self.kernel.contact_value(q_f) * torch.sum(q_f * q_f, dim=(1, 2))
            e_recip = e_recip - e_self
        return self.prefactor * e_recip

    def compute_periodic_pme(
        self, r: torch.Tensor, q: torch.Tensor, cell: torch.Tensor
    ) -> torch.Tensor:
        """Smooth cardinal B-spline PME energy for one periodic frame (autograd-safe)."""
        if q.dim() == 1:
            q = q.unsqueeze(1)
        device, dtype = r.device, r.dtype
        n_node, n_ch = q.shape
        box = cell.to(dtype=dtype, device=device)
        spacing = self._pme_spacing()
        lengths = torch.linalg.norm(box.detach(), dim=-1).tolist()
        n1, n2, n3 = (_next_even_2357(math.ceil(L / spacing)) for L in lengths)
        dims = (n1, n2, n3)
        n_mesh = n1 * n2 * n3
        order = self.pme_order

        inv = torch.linalg.inv(box)
        vol = torch.abs(torch.linalg.det(box))
        frac = r @ inv
        frac = frac - torch.floor(frac)

        shift = torch.arange(order, dtype=dtype, device=device)[None, :]
        offset = torch.arange(order, dtype=torch.int64, device=device)[None, :]
        index = None
        weight = None
        for d, n_d in enumerate(dims):
            u = frac[:, d] * n_d
            base = torch.floor(u)
            w = _bspline((u - base)[:, None] + (order - 1) - shift, order)
            m = (base.to(torch.int64)[:, None] - (order - 1) + offset) % n_d
            if index is None:
                index, weight = m, w
            else:
                index = (index[:, :, None] * n_d + m[:, None, :]).reshape(n_node, -1)
                weight = (weight[:, :, None] * w[:, None, :]).reshape(n_node, -1)

        ch_idx = torch.arange(n_ch, dtype=torch.int64, device=device)
        target = (ch_idx[None, :] * n_mesh)[:, :, None] + index[:, None, :]
        q_mesh = torch.zeros(n_ch * n_mesh, dtype=dtype, device=device)
        q_mesh = q_mesh.index_add(
            0, target.reshape(-1), (q[:, :, None] * weight[:, None, :]).reshape(-1)
        ).reshape(n_ch, n1, n2, n3)
        spectrum = torch.fft.rfftn(q_mesh, dim=(-3, -2, -1))

        m1 = torch.fft.fftfreq(n1, d=1.0 / n1, device=device, dtype=dtype)
        m2 = torch.fft.fftfreq(n2, d=1.0 / n2, device=device, dtype=dtype)
        m3 = torch.fft.rfftfreq(n3, d=1.0 / n3, device=device, dtype=dtype)
        a_t = inv.transpose(0, 1)
        metric = a_t @ a_t.transpose(0, 1)
        g1 = m1[:, None, None]
        g2 = m2[None, :, None]
        g3 = m3[None, None, :]
        k_sq = (_TWO_PI * _TWO_PI) * (
            metric[0, 0] * g1 * g1
            + metric[1, 1] * g2 * g2
            + metric[2, 2] * g3 * g3
            + 2.0 * metric[0, 1] * g1 * g2
            + 2.0 * metric[0, 2] * g1 * g3
            + 2.0 * metric[1, 2] * g2 * g3
        )
        keep = (2.0 * g1.abs() != n1) & (2.0 * g2.abs() != n2) & (2.0 * g3.abs() != n3)
        keep = keep & ((g1 != 0.0) | (g2 != 0.0) | (g3 != 0.0))
        safe_k_sq = torch.where(keep, k_sq, torch.ones_like(k_sq))
        transform = self.kernel.kspace(safe_k_sq)

        iw = _bspline_integer_weights(order)
        factors = []
        for m_axis, n_d in zip((m1, m2, m3), dims):
            theta = (_TWO_PI / n_d) * m_axis
            re = torch.zeros_like(theta)
            im = torch.zeros_like(theta)
            for l, w_l in enumerate(iw):
                re = re + w_l * torch.cos(theta * l)
                im = im + w_l * torch.sin(theta * l)
            factors.append(1.0 / (re * re + im * im))
        factor = factors[0][:, None, None] * factors[1][None, :, None] * factors[2][None, None, :]
        influence = torch.where(
            keep, (self.prefactor * transform * factor) / vol, torch.zeros_like(transform)
        )

        pot_mesh = torch.fft.irfftn(
            spectrum * influence[None, ...], s=dims, dim=(-3, -2, -1), norm="forward"
        )
        stencil_pot = pot_mesh.reshape(-1)[target.reshape(-1)].reshape(n_node, n_ch, -1)
        pot = torch.sum(stencil_pot * weight[:, None, :], dim=-1)
        if self.remove_self_interaction:
            pot = pot - self.prefactor * self.kernel.contact_value(q) * q
        return 0.5 * torch.sum(q * pot)

    def forward(
        self,
        q: torch.Tensor,
        r: torch.Tensor,
        cell: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Return per-frame long-range energy tensor ``(nf,)``."""
        if q.dim() == 1:
            q = q.unsqueeze(1)
        n = r.shape[0]
        if batch is None:
            batch = torch.zeros(n, dtype=torch.int64, device=r.device)
        if cell is not None:
            if cell.dim() == 2 and cell.shape == (3, 3):
                cell = cell.unsqueeze(0)
            if cell.dim() != 3 or cell.shape[-2:] != (3, 3):
                raise ValueError(f"`cell` must have shape (nf, 3, 3), got {tuple(cell.shape)}")

        bids = torch.unique(batch, sorted=True).tolist()
        nf = len(bids)
        if nf == 0:
            return r.new_zeros((0,))

        periodic_flags = [False] * nf
        if cell is not None:
            vols = torch.abs(torch.linalg.det(cell))
            eps = torch.finfo(cell.dtype).eps
            periodic_flags = [bool(vols[bid].item() > eps) for bid in bids]

        # Fast batched direct k-sum when all frames are periodic & canonical contiguous.
        if self.mode == "direct" and cell is not None and all(periodic_flags) and bids == list(range(nf)):
            counts = torch.bincount(batch, minlength=nf)
            expected = torch.arange(nf, device=batch.device, dtype=batch.dtype).repeat_interleave(counts)
            if torch.equal(batch, expected):
                nlocs = counts.tolist()
                n_max = max(nlocs)
                waste = (nf * n_max - n) / max(n, 1)
                if waste <= 1.0:
                    k_max = self.kernel.kspace_cutoff(self.kspace_tolerance)
                    return self.compute_periodic_direct_batched(r, q, cell, nlocs, k_max)

        k_max = (
            self.kernel.kspace_cutoff(self.kspace_tolerance)
            if (self.mode == "direct" and any(periodic_flags))
            else 0.0
        )
        energies = []
        for idx, bid in enumerate(bids):
            mask = batch == bid
            r_now = r[mask]
            q_now = q[mask]
            if periodic_flags[idx]:
                assert cell is not None
                if self.mode == "pme":
                    e_now = self.compute_periodic_pme(r_now, q_now, cell[bid])
                else:
                    e_now = self.compute_periodic_direct(r_now, q_now, cell[bid], k_max)
            else:
                e_now = self.compute_realspace(r_now, q_now)
            energies.append(e_now)
        return torch.stack(energies, dim=0)


__all__ = ["LongRangeTrainingSolver"]
