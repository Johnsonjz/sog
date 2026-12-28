"""Framework integration helpers for plugging SOG 2.0 into any MLIP."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Protocol, runtime_checkable

import torch
import torch.nn as nn

from .module import Atomwise
from .sog import Sog
from .v2.kernel import (
    COULOMB_CONSTANT,
    SOG_DEFAULT_B,
    SOG_DEFAULT_M,
    BaseInteractionKernel,
    SOGKernel,
)


@runtime_checkable
class LatentChargeProvider(Protocol):
    """Protocol a host MLIP implements to supply per-atom latent charges ``(N, C)``."""

    n_channels: int

    def __call__(self, *args: Any, **kwargs: Any) -> torch.Tensor: ...


class AtomwiseChargeProvider(nn.Module):
    """Reference :class:`LatentChargeProvider`: per-atom MLP over descriptors."""

    def __init__(
        self,
        n_in: Optional[int] = None,
        n_out: int = 1,
        n_hidden: Optional[list[int]] = None,
        n_layers: int = 3,
        add_linear_nn: bool = True,
        output_scaling_factor: float = 0.1,
    ) -> None:
        super().__init__()
        self.n_channels = int(n_out)
        self.net = Atomwise(
            n_in=n_in,
            n_out=n_out,
            n_hidden=n_hidden if n_hidden is not None else [64, 64],
            n_layers=n_layers,
            add_linear_nn=add_linear_nn,
            output_scaling_factor=output_scaling_factor,
        )

    def forward(self, desc: torch.Tensor, batch: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.net(desc, batch)


@dataclass(frozen=True)
class ChargeConstraint:
    """Per-frame total-charge constraint on one latent charge channel."""

    channel: int = 0
    neutral: bool = True


def validate_batch(
    batch: Optional[torch.Tensor],
    n_atoms: int,
    *,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Validate canonical contiguous batch layout ``0..nf-1``."""
    if batch is None:
        return torch.zeros(n_atoms, dtype=torch.int64, device=device)
    if batch.dim() != 1 or batch.numel() != n_atoms:
        raise ValueError(f"`batch` must be 1-D of length {n_atoms}, got {tuple(batch.shape)}")
    if batch.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"`batch` must be integer dtype, got {batch.dtype}")
    if n_atoms == 0:
        return batch
    b = batch.to(torch.int64)
    if int(b.min().item()) != 0:
        raise ValueError(f"`batch` frame ids must start at 0, got min {int(b.min().item())}")
    nf = int(b.max().item()) + 1
    counts = torch.bincount(b, minlength=nf)
    if bool((counts == 0).any()):
        empty = torch.nonzero(counts == 0).reshape(-1).tolist()
        raise ValueError(f"empty frame ids in batch: {empty}")
    expected = torch.arange(nf, device=b.device).repeat_interleave(counts)
    if not torch.equal(b, expected):
        raise ValueError("`batch` must list frames as contiguous canonical blocks 0,0,..,1,1,..")
    return batch


def validate_charges(
    charges: torch.Tensor, n_atoms: int, n_channels: int = 1
) -> torch.Tensor:
    """Check shape ``(N, C)`` and finiteness of latent charges."""
    if charges.dim() == 1:
        charges = charges.unsqueeze(1)
    if charges.dim() != 2 or charges.shape != (n_atoms, n_channels):
        raise ValueError(
            f"latent charges must have shape ({n_atoms}, {n_channels}), got {tuple(charges.shape)}"
        )
    if not torch.isfinite(charges).all():
        raise ValueError("latent charges contain non-finite values")
    return charges


def build_sog(
    *,
    r_cut: float,
    kernel: Optional[BaseInteractionKernel] = None,
    n_channels: int = 1,
    n_gaussian: int = SOG_DEFAULT_M,
    width_ratio: float = SOG_DEFAULT_B,
    trainable_kernel: bool = True,
    mode: str = "direct",
    kspace_tolerance: float = 1e-8,
    constraint: Optional[ChargeConstraint] = None,
    prefactor: float = COULOMB_CONSTANT,
    dtype: torch.dtype = torch.float64,
) -> Sog:
    """Build a :class:`~sog.Sog` training head using the canonical single-hop SOG ladder."""
    k = (
        kernel
        if kernel is not None
        else SOGKernel.from_rcut(
            r_cut,
            n_gaussian=n_gaussian,
            width_ratio=width_ratio,
            trainable=trainable_kernel,
            dtype=dtype,
        )
    )
    return Sog(
        kernel=k,
        mode=mode,
        kspace_tolerance=kspace_tolerance,
        n_out=n_channels,
        charge_neutral=bool(constraint.neutral) if constraint is not None else False,
        constrained_channel=int(constraint.channel) if constraint is not None else 0,
        prefactor=prefactor,
        use_atomwise=False,
    )


def lr_energy(
    sog: Sog,
    positions: torch.Tensor,
    cell: Optional[torch.Tensor],
    latent_charges: torch.Tensor,
    batch: Optional[torch.Tensor] = None,
    *,
    total_charge: Optional[torch.Tensor] = None,
    n_channels: Optional[int] = None,
    validate: bool = True,
) -> torch.Tensor:
    """Validated training helper: returns attached ``E_lr`` ``(nf,)`` for host autograd."""
    if validate:
        batch = validate_batch(batch, positions.shape[0], device=positions.device)
        latent_charges = validate_charges(
            latent_charges,
            positions.shape[0],
            n_channels if n_channels is not None else sog.n_out,
        )
    out = sog(
        positions=positions,
        cell=cell,
        latent_charges=latent_charges,
        batch=batch,
        total_charge=total_charge,
        compute_energy=True,
    )
    assert out["E_lr"] is not None
    return out["E_lr"]


__all__ = [
    "LatentChargeProvider",
    "AtomwiseChargeProvider",
    "ChargeConstraint",
    "validate_batch",
    "validate_charges",
    "build_sog",
    "lr_energy",
]
