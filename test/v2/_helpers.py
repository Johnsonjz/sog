"""Shared helpers for ``test/v2`` (not collected as tests)."""

from __future__ import annotations

import torch

from sog.v2 import LESKernel, SOGKernel, kspace_op


def make_kernel(r_cut: float = 6.0, n_gaussian: int = 7) -> SOGKernel:
    return SOGKernel.from_rcut(r_cut, n_gaussian=n_gaussian, trainable=False)


def make_les_kernel(alpha: float = 0.5) -> LESKernel:
    return LESKernel(alpha=alpha, trainable=False)


def make_system(
    n: int = 48,
    L: float = 12.0,
    seed: int = 0,
    channels: int = 1,
    neutral: bool = True,
    triclinic: bool = False,
):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(n, channels, generator=g, dtype=torch.float64)
    if neutral:
        q = q - q.mean(dim=0, keepdim=True)
    if triclinic:
        cell = torch.tensor(
            [[L, 0.0, 0.0], [0.08 * L, 0.96 * L, 0.0], [0.04 * L, 0.06 * L, 0.94 * L]],
            dtype=torch.float64,
        )
        pos = torch.rand(n, 3, generator=g, dtype=torch.float64) @ cell
    else:
        cell = torch.eye(3, dtype=torch.float64) * L
        pos = torch.rand(n, 3, generator=g, dtype=torch.float64) * L
    box = cell.reshape(1, 9).contiguous()
    return q, pos, box


def try_load_op() -> bool:
    try:
        return kspace_op.load_op_library()
    except Exception:
        return False


def op_ready() -> bool:
    return try_load_op() and torch.cuda.is_available()
