"""Framework-neutral long-range solver & 1F+1B response algebra for ``sog.v2``.

Wraps ``sogkspace::latent_charge_sum`` (CUDA op) and
:class:`sog.v2.exportable.TraceableLongRangeSolver` (pure-PyTorch fallback)
behind a single interface driven exclusively by the real-space kernel
(:class:`sog.v2.kernel.SOGKernel` / :class:`sog.v2.kernel.LESKernel`).

Key simplification over v1
--------------------------
``sogkspace::latent_charge_sum`` applies the total-charge constraint *inside*
the op and returns ``charge_gradient = dE_lr / dq_raw`` with the exact
constraint VJP already folded in.  Therefore the 1F+1B fused backward seed is
simply::

    seed = solver.fused_seed(sol, q_raw)   # == (sol.charge_gradient * q_raw).sum()

No separate ``neutralize`` / ``qmean`` op, no manual ``1/n_owned`` scaling, and
identical code for neutral or charged, single-channel or multi-channel,
periodic or non-periodic, single-rank or multi-rank runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from . import grid_rule, kspace_op
from .exportable import TraceableLongRangeSolver
from .kernel import COULOMB_CONSTANT, BaseInteractionKernel
from .types import LatentChargeSolution, vir9_to_3x3


@dataclass(frozen=True)
class SolverSettings:
    """Configuration for :class:`LongRangeSolver`."""

    mesh_backend: str = "midtown"       # "midtown" (CubeS2), "bspline" (SPME), "quads"
    force_mode: str = "ad"              # "ad" (exact mesh gradient) or "ik" (Fourier diff)
    order: int = 6                      # 4 or 6 for midtown/quads; 2..12 for bspline
    accuracy: float = grid_rule.DEFAULT_ACCURACY
    accuracy_metric: str = "energy"     # "energy" (default) or "force"
    spacing: Optional[float] = None     # explicit mesh spacing (A); overrides accuracy when set
    channel: int = 0                    # constrained channel index, or -1 for unconstrained
    prefactor: float = COULOMB_CONSTANT
    kspace_tolerance: float = 1e-8


class LongRangeSolver:
    """Unified periodic & non-periodic long-range solver for deployment (Mode B 1F+1B)."""

    def __init__(
        self,
        kernel: BaseInteractionKernel,
        *,
        settings: Optional[SolverSettings] = None,
        backend: str = "auto",
        reference: Optional[TraceableLongRangeSolver] = None,
        nk: int = 16,
    ) -> None:
        if not isinstance(kernel, BaseInteractionKernel):
            raise TypeError(
                "sog.v2.LongRangeSolver requires a real-space BaseInteractionKernel "
                f"(SOGKernel or LESKernel), got {type(kernel).__name__}"
            )
        if backend not in ("auto", "op", "reference"):
            raise ValueError("backend must be 'auto', 'op', or 'reference'")
        self.kernel = kernel
        self.settings = settings or SolverSettings()
        self.backend = backend
        self._ref = reference
        self._nk = int(nk)
        self._spacing_cache: Optional[tuple[tuple[int, ...], float]] = None
        # Pre-warm spacing & operator coefficients outside FakeTensor / CUDA
        # graph capture so subsequent solve() calls perform zero host syncs.
        if self.kernel.version_stamp():
            try:
                self.mesh_spacing()
                kspace_op._cached_operator_args(self.kernel)
            except Exception:
                pass

    def mesh_spacing(self) -> float:
        """Resolved mesh spacing (Å) from :mod:`sog.v2.grid_rule`.

        Cached by ``kernel.version_stamp()`` so repeated calls inside CUDA
        graph capture or symbolic ``make_fx`` never trigger a GPU->CPU
        ``.item()`` sync.
        """
        if self.settings.spacing is not None:
            return float(self.settings.spacing)
        stamp = self.kernel.version_stamp()
        if stamp and self._spacing_cache is not None and self._spacing_cache[0] == stamp:
            return self._spacing_cache[1]
        val = grid_rule.spacing(
            self.settings.mesh_backend,
            self.settings.order,
            self.kernel.sigma_min(),
            self.kernel.kspace_cutoff(self.settings.kspace_tolerance),
            accuracy=self.settings.accuracy,
            force_mode=self.settings.force_mode,
            metric=self.settings.accuracy_metric,
        )
        if stamp:
            self._spacing_cache = (stamp, float(val))
        return float(val)

    def _use_op(self, coord: torch.Tensor) -> bool:
        if self.backend == "reference":
            return False
        if self.backend == "op":
            kspace_op.require_op()
            return True
        return coord.is_cuda and kspace_op.load_op_library()

    def _get_reference(self, box: Optional[torch.Tensor]) -> TraceableLongRangeSolver:
        if self._ref is not None:
            return self._ref
        box_max = None
        if box is not None:
            cells = box.reshape(-1, 3, 3).detach()
            box_max = float(torch.linalg.norm(cells, dim=-1).max().item())
        self._ref = TraceableLongRangeSolver.from_kernel(
            self.kernel,
            box_size_max=box_max,
            nk=self._nk,
            kspace_tolerance=self.settings.kspace_tolerance,
            channel=self.settings.channel,
            prefactor=self.settings.prefactor,
        )
        return self._ref

    def solve(
        self,
        coord: torch.Tensor,
        charge: torch.Tensor,
        box: Optional[torch.Tensor] = None,
        *,
        node_mask: Optional[torch.Tensor] = None,
        n_node_per_frame: Optional[torch.Tensor] = None,
        total_charge: Optional[torch.Tensor] = None,
        communicator: Optional[torch.Tensor] = None,
    ) -> LatentChargeSolution:
        """Evaluate long-range energy, charge gradient, fixed-q force, and virial."""
        if coord.dim() != 2 or coord.shape[1] != 3:
            raise ValueError(f"coord must be (N, 3), got {tuple(coord.shape)}")
        if charge.dim() == 1:
            charge = charge.unsqueeze(1)
        if charge.dim() != 2 or charge.shape[0] != coord.shape[0]:
            raise ValueError(f"charge must be (N, C) matching coord, got {tuple(charge.shape)}")

        n = coord.shape[0]
        if node_mask is None:
            node_mask = torch.ones(n, dtype=torch.bool, device=coord.device)
        if n_node_per_frame is None:
            n_node_per_frame = torch.tensor([n], dtype=torch.int64, device=coord.device)
        nf = int(n_node_per_frame.numel())
        if total_charge is None:
            total_charge = torch.zeros(nf, dtype=torch.float64, device=coord.device)

        if self._use_op(coord):
            ae, dq, f, av, vir = kspace_op.latent_charge_sum(
                coord,
                charge,
                node_mask,
                n_node_per_frame,
                total_charge,
                self.kernel,
                channel=self.settings.channel,
                prefactor=self.settings.prefactor,
                communicator=communicator,
                box=box,
                order=self.settings.order,
                spacing=self.mesh_spacing() if box is not None else 1.0,
                mesh_backend=self.settings.mesh_backend,
                force_mode=self.settings.force_mode,
                accuracy=self.settings.accuracy,
                accuracy_metric=self.settings.accuracy_metric,
            )
            return LatentChargeSolution(
                atom_energy=ae,
                charge_gradient=dq,
                force=f,
                atom_virial=av,
                virial=vir,
            )

        if nf != 1:
            raise NotImplementedError(
                "TraceableLongRangeSolver reference currently handles single-frame calls; "
                "use the CUDA op or kspace_op.latent_charge_sum_cpu_reference for multi-frame."
            )
        ref = self._get_reference(box)
        ae, dq, f, av, vir = ref.solve(
            coord.to(torch.float64),
            charge.to(torch.float64),
            box=box,
            node_mask=node_mask,
            total_charge=total_charge,
            detach=True,
        )
        return LatentChargeSolution(
            atom_energy=ae,
            charge_gradient=dq.to(charge.dtype),
            force=f.to(charge.dtype),
            atom_virial=av.to(charge.dtype),
            virial=vir.to(charge.dtype),
        )

    @staticmethod
    def fused_seed(sol: LatentChargeSolution, q_raw: torch.Tensor) -> torch.Tensor:
        """Scalar seed ``sum(charge_gradient * q_raw)`` for 1F+1B response autograd.

        ``sol.charge_gradient`` is already detached and already includes the
        exact Jacobian of the total-charge constraint, so differentiating
        ``E_sr + fused_seed(sol, q_raw)`` gives exact ``F_sr + F_resp`` in one
        backward pass.
        """
        q2 = q_raw.unsqueeze(1) if q_raw.dim() == 1 else q_raw
        return (sol.charge_gradient.detach().to(q2.dtype) * q2).sum()

    def eager_efv(
        self,
        coord: torch.Tensor,
        q_raw: torch.Tensor,
        box: Optional[torch.Tensor] = None,
        *,
        node_mask: Optional[torch.Tensor] = None,
        total_charge: Optional[torch.Tensor] = None,
        e_sr: Optional[torch.Tensor] = None,
    ) -> dict:
        """Eager autograd composition returning total LR (or SR+LR) energy, force, virial.

        .. note::
            The response virial here uses ``f_resp.T @ coord``, which is exact
            only when ``q_raw`` has no periodic edge-shift dependence
            (non-periodic molecules or coordinate-direct test models).  For real
            periodic MLIPs whose features depend on shifted neighbor vectors
            ``edge_vec = r[dst] - r[src] + shifts``, differentiate
            ``e_sr + fused_seed(sol, q_raw)`` with respect to ``edge_vec`` and
            form ``W_sr_resp = -(g_edge.T @ edge_vec)`` instead; see
            ``docs/03-op-and-deployment.md``.
        """
        sol = self.solve(
            coord,
            q_raw.detach(),
            box=box,
            node_mask=node_mask,
            total_charge=total_charge,
        )
        seed = self.fused_seed(sol, q_raw)
        if coord.requires_grad:
            (g,) = torch.autograd.grad(seed, coord, retain_graph=False, allow_unused=True)
            f_resp = torch.zeros_like(coord) if g is None else -g
        else:
            f_resp = torch.zeros_like(coord)
        w_resp = f_resp.transpose(0, 1) @ coord.to(f_resp.dtype)
        w_tot = w_resp + vir9_to_3x3(sol.virial[0].to(w_resp.dtype))
        e_lr = sol.energy().to(coord.dtype)
        total_e = e_lr if e_sr is None else (e_sr + e_lr)
        return {
            "energy": total_e.detach(),
            "force": (f_resp + sol.force.to(f_resp.dtype)).detach(),
            "virial": w_tot.detach().reshape(1, 9),
            "solution": sol,
        }


# Clean alias matching earlier naming
ExternalKSpace = LongRangeSolver
KSpaceSettings = SolverSettings

__all__ = [
    "SolverSettings",
    "LongRangeSolver",
    "KSpaceSettings",
    "ExternalKSpace",
    "LatentChargeSolution",
]
