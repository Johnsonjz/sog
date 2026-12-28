"""Top-level ``Sog`` training head (v2.0, real-space kernel native)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .module import Atomwise, BEC
from .solver import LongRangeTrainingSolver
from .v2 import grid_rule
from .v2.kernel import (
    COULOMB_CONSTANT,
    SOG_DEFAULT_B,
    SOG_DEFAULT_M,
    BaseInteractionKernel,
    SOGKernel,
)


class Sog(nn.Module):
    """Framework-agnostic long-range electrostatics head for MLIP training.

    Always backed by a real-space :class:`~sog.v2.kernel.BaseInteractionKernel`
    (:class:`~sog.v2.kernel.SOGKernel` or :class:`~sog.v2.kernel.LESKernel`).
    """

    def __init__(
        self,
        kernel: Optional[BaseInteractionKernel] = None,
        *,
        r_cut: Optional[float] = None,
        n_gaussian: int = SOG_DEFAULT_M,
        width_ratio: float = SOG_DEFAULT_B,
        trainable_kernel: bool = True,
        mode: str = "direct",
        kspace_tolerance: float = 1e-8,
        pme_order: int = 6,
        pme_accuracy: float = grid_rule.DEFAULT_ACCURACY,
        pme_spacing: Optional[float] = None,
        remove_self_interaction: bool = True,
        prefactor: float = COULOMB_CONSTANT,
        charge_neutral: bool = False,
        constrained_channel: int = 0,
        use_atomwise: bool = False,
        n_in: Optional[int] = None,
        n_out: int = 1,
        n_layers: int = 3,
        n_hidden: Optional[list[int]] = None,
        add_linear_nn: bool = True,
        output_scaling_factor: float = 0.1,
        remove_mean_bec: bool = True,
        epsilon_factor: float = 1.0,
        realspace_chunk_size: Optional[int] = None,
        dtype: torch.dtype = torch.float64,
    ) -> None:
        super().__init__()
        if kernel is None:
            kernel = SOGKernel(
                r_cut=r_cut,
                n_gaussian=n_gaussian,
                width_ratio=width_ratio,
                trainable=trainable_kernel,
                dtype=dtype,
            )
        elif not isinstance(kernel, BaseInteractionKernel):
            raise TypeError(
                f"`kernel` must be a BaseInteractionKernel (SOGKernel/LESKernel), "
                f"got {type(kernel).__name__}"
            )
        self.kernel = kernel
        self.charge_neutral = bool(charge_neutral)
        self.constrained_channel = int(constrained_channel)
        self.use_atomwise = bool(use_atomwise)
        self.n_out = int(n_out)
        self.prefactor = float(prefactor)

        self.solver = LongRangeTrainingSolver(
            self.kernel,
            mode=mode,
            kspace_tolerance=kspace_tolerance,
            pme_order=pme_order,
            pme_accuracy=pme_accuracy,
            pme_spacing=pme_spacing,
            remove_self_interaction=remove_self_interaction,
            prefactor=prefactor,
            realspace_chunk_size=realspace_chunk_size,
        )
        self.atomwise: Optional[nn.Module] = (
            Atomwise(
                n_in=n_in,
                n_out=n_out,
                n_layers=n_layers,
                n_hidden=n_hidden if n_hidden is not None else [64, 64],
                add_linear_nn=add_linear_nn,
                output_scaling_factor=output_scaling_factor,
            )
            if self.use_atomwise
            else None
        )
        self.bec = BEC(remove_mean=remove_mean_bec, epsilon_factor=epsilon_factor)

    @staticmethod
    def _apply_charge_constraint(
        q: torch.Tensor,
        batch: torch.Tensor,
        *,
        channel: int,
        total_charge: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Shift ``q[:, channel]`` uniformly per frame to sum to ``total_charge`` (default 0)."""
        nf = int(batch.max().item()) + 1 if batch.numel() else 0
        if nf == 0:
            return q
        ch = int(channel)
        if not (0 <= ch < q.shape[1]):
            raise ValueError(f"constrained_channel {ch} out of range for {q.shape[1]} channels")
        sums = torch.zeros(nf, dtype=q.dtype, device=q.device)
        counts = torch.zeros(nf, dtype=q.dtype, device=q.device)
        sums.scatter_add_(0, batch, q[:, ch])
        counts.scatter_add_(0, batch, torch.ones_like(q[:, ch]))
        target = (
            torch.zeros(nf, dtype=q.dtype, device=q.device)
            if total_charge is None
            else total_charge.to(dtype=q.dtype, device=q.device).reshape(nf)
        )
        shift = (sums - target) / counts.clamp(min=1.0)
        q_c = q[:, ch] - shift[batch]
        return torch.cat([q[:, :ch], q_c.unsqueeze(1), q[:, ch + 1 :]], dim=1)

    def forward(
        self,
        positions: torch.Tensor,
        cell: Optional[torch.Tensor] = None,
        *,
        desc: Optional[torch.Tensor] = None,
        latent_charges: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
        total_charge: Optional[torch.Tensor] = None,
        compute_energy: bool = True,
        compute_force: bool = False,
        compute_virial: bool = False,
        compute_bec: bool = False,
        bec_output_index: Optional[int] = None,
    ) -> Dict[str, Optional[torch.Tensor]]:
        if batch is None:
            batch = torch.zeros(positions.shape[0], dtype=torch.int64, device=positions.device)

        if latent_charges is not None:
            q = latent_charges.unsqueeze(1) if latent_charges.dim() == 1 else latent_charges
            if q.shape[0] != positions.shape[0]:
                raise ValueError(
                    f"latent_charges has {q.shape[0]} rows, positions has {positions.shape[0]}"
                )
        elif desc is not None:
            if self.atomwise is None:
                raise ValueError("desc provided but use_atomwise=False")
            q = self.atomwise(desc, batch)
        else:
            raise ValueError("either latent_charges or desc must be provided")

        if self.charge_neutral or total_charge is not None:
            q = self._apply_charge_constraint(
                q, batch, channel=self.constrained_channel, total_charge=total_charge
            )

        e_lr = None
        forces = None
        virial = None
        if compute_energy or compute_force or compute_virial:
            energy = self.solver(q=q, r=positions, cell=cell, batch=batch)
            if compute_energy:
                e_lr = energy
            if compute_force or compute_virial:
                forces, virial = self._autograd_fv(
                    energy,
                    positions,
                    cell,
                    batch,
                    need_force=compute_force or compute_virial,
                    need_virial=compute_virial,
                )
                if not compute_force:
                    forces = None

        bec = None
        if compute_bec:
            bec = self.bec(
                q=q, r=positions, cell=cell, batch=batch, output_index=bec_output_index
            )

        return {
            "E_lr": e_lr,
            "latent_charges": q,
            "forces": forces,
            "virial": virial,
            "BEC": bec,
        }

    def _autograd_fv(
        self,
        energy: torch.Tensor,
        positions: torch.Tensor,
        cell: Optional[torch.Tensor],
        batch: torch.Tensor,
        *,
        need_force: bool,
        need_virial: bool,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Forces ``F = -dE/dr`` and affine virial ``W = sum F (x) r - (dE/dh)^T h``."""
        leaves = []
        if need_force:
            if not positions.requires_grad:
                raise ValueError(
                    "`positions` must require grad when compute_force or compute_virial is True"
                )
            leaves.append(positions)
        need_box = False
        if need_virial and cell is not None:
            if not cell.requires_grad:
                raise ValueError(
                    "`cell` must require grad to compute the periodic box-strain virial"
                )
            leaves.append(cell)
            need_box = True

        grads = torch.autograd.grad(
            energy.sum(),
            leaves,
            create_graph=torch.is_grad_enabled(),
            retain_graph=True,
            allow_unused=True,
        )
        grad_r = grads[0]
        if grad_r is None:
            force = torch.zeros_like(positions)
        else:
            force = -grad_r

        virial = None
        if need_virial:
            nf = int(energy.shape[0])
            outer = torch.einsum("ic,id->icd", force, positions)
            pos_vir = torch.zeros(nf, 3, 3, dtype=outer.dtype, device=outer.device).index_add_(
                0, batch, outer
            )
            if need_box:
                grad_h = grads[-1]
                if grad_h is not None:
                    box_vir = -torch.einsum("fga,fgb->fab", grad_h, cell)
                    virial = pos_vir + box_vir
                else:
                    virial = pos_vir
            else:
                virial = pos_vir
        return force, virial


__all__ = ["Sog"]
