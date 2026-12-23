"""Shared value types and virial helpers for :mod:`sog.v2`."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class LatentChargeSolution:
    """Result of one ``sogkspace::latent_charge_sum`` (or reference) solve.

    All outputs are detached values (the op carries no autograd).
    To recover the conservative charge-response force and virial in a single
    backward pass, add ``(sol.charge_gradient.to(q_raw.dtype) * q_raw).sum()``
    to the short-range energy seed before calling ``autograd.grad``.
    """

    atom_energy: torch.Tensor      # (N, 1) float64, eV
    charge_gradient: torch.Tensor  # (N, C) dE/dq_raw (includes constraint VJP)
    force: torch.Tensor            # (N, 3) fixed-charge force -dE/dr|_q, eV/A
    atom_virial: torch.Tensor      # (N, 9) row-major per-atom virial, eV
    virial: torch.Tensor           # (F, 9) row-major per-frame virial, eV

    def energy(self) -> torch.Tensor:
        """Total long-range energy scalar (sum of ``atom_energy``)."""
        return self.atom_energy.sum()


def vir9_to_3x3(vir9: torch.Tensor) -> torch.Tensor:
    """Row-major ``(..., 9)`` virial -> ``(..., 3, 3)``."""
    return vir9.reshape(*vir9.shape[:-1], 3, 3)


def vir9_to_lammps6(vir9: torch.Tensor) -> torch.Tensor:
    """Row-major ``(..., 9)`` virial -> LAMMPS 6-order ``(xx, yy, zz, xy, xz, yz)``."""
    v = vir9.reshape(*vir9.shape[:-1], 9)
    return torch.stack(
        [
            v[..., 0],
            v[..., 4],
            v[..., 8],
            0.5 * (v[..., 1] + v[..., 3]),
            0.5 * (v[..., 2] + v[..., 6]),
            0.5 * (v[..., 5] + v[..., 7]),
        ],
        dim=-1,
    )


def vir6_to_3x3(vir6: torch.Tensor) -> torch.Tensor:
    """LAMMPS ``(xx, yy, zz, xy, xz, yz)`` -> symmetric ``(3, 3)`` tensor."""
    m = vir6.reshape(-1)
    row0 = torch.stack([m[0], m[3], m[4]])
    row1 = torch.stack([m[3], m[1], m[5]])
    row2 = torch.stack([m[4], m[5], m[2]])
    return torch.stack([row0, row1, row2])


def vir6_to_9(vir6: torch.Tensor) -> torch.Tensor:
    """LAMMPS ``(xx, yy, zz, xy, xz, yz)`` -> row-major ``(1, 9)``."""
    return vir6_to_3x3(vir6).reshape(1, 9)


__all__ = [
    "LatentChargeSolution",
    "vir9_to_3x3",
    "vir9_to_lammps6",
    "vir6_to_3x3",
    "vir6_to_9",
]
