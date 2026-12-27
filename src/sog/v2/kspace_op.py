"""Loader, CPU reference, Meta fake, and typed wrapper for ``sogkspace::latent_charge_sum``.

The operator library is built from ``op/`` (synced from ``deepmd-kit-sog``) and
registers a single unified custom op::

    sogkspace::latent_charge_sum(
        coord, charge, node_mask, n_node_per_frame, total_charge, box,
        coefficient, communicator, kernel, channel, prefactor, order, spacing,
        mesh_backend=0, force_mode=0
    ) -> (atom_energy, charge_gradient, force, atom_virial, virial)

* Non-periodic frames (``box=None`` or all-zero rows): tiled O(N)-memory CUDA
  direct pair sum (SOG & LES).
* Periodic frames: B-spline SPME (``"bspline"``), CubeS2 midtown (``"midtown"``),
  or QuadS separable (``"quads"``), with AD (``"ad"``) or Fourier ``"ik"`` force,
  triclinic cells, Form A, 100% CUDA Graph Replay under variable-cell NPT, and
  multi-rank MPI/NCCL z-slab distributed FFT.

Importing this module never loads CUDA or the shared library.
"""

from __future__ import annotations

import math
import os
from functools import cache
from pathlib import Path
from typing import Optional

import torch

from . import grid_rule
from .kernel import (
    COULOMB_CONSTANT,
    KERNEL_CODE_LES,
    KERNEL_CODE_SOG,
    BaseInteractionKernel,
    LESKernel,
    SOGKernel,
)

OP_NAMESPACE = "sogkspace"
DEFAULT_LIB_ENV = "SOG_KS_OP_LIB"
REQUIRED_OPS = ("latent_charge_sum",)

MAX_CHANNELS = 8
MAX_GAUSSIANS = 32
MAX_ORDER = 12

MESH_BACKEND_CODES = {"bspline": 0, "midtown": 1, "quads": 2}
FORCE_MODE_CODES = {"ad": 0, "ik": 1}


class OpUnavailableError(RuntimeError):
    """Raised when the ``sogkspace`` op library is required but not available."""


# ── discovery / loading ──────────────────────────────────────────────────


def _namespace():
    return getattr(torch.ops, OP_NAMESPACE, None)


def _op_loaded() -> bool:
    ns = _namespace()
    return ns is not None and all(hasattr(ns, name) for name in REQUIRED_OPS)


def _candidate_paths(explicit: Optional[Path]) -> list[Path]:
    paths: list[Path] = []
    if explicit is not None:
        paths.append(Path(explicit))
    env = os.environ.get(DEFAULT_LIB_ENV)
    if env:
        paths.append(Path(env))
    here = Path(__file__).resolve()
    root = here.parents[3]
    paths.extend(
        [
            here.parent / "_lib" / "libsog_kspace_op.so",
            root / "op" / "build" / "libsog_kspace_op.so",
            root / "build_op" / "libsog_kspace_op.so",
            root / "op" / "build" / "lib" / "libsog_kspace_op.so",
        ]
    )
    return paths


def resolve_library(path=None) -> Optional[Path]:
    explicit = Path(path) if path is not None else None
    if explicit is not None and not explicit.is_file():
        raise OpUnavailableError(f"sogkspace op library not found at {explicit}")
    for candidate in _candidate_paths(explicit):
        if candidate.is_file():
            return candidate
    return None


def load_op_library(path=None) -> bool:
    """Load (idempotently) ``libsog_kspace_op.so`` and register fake/CPU impls."""
    if _op_loaded():
        ensure_registered()
        return True
    lib = resolve_library(path)
    if lib is None:
        return False
    try:
        torch.ops.load_library(str(lib))
    except Exception as exc:  # pragma: no cover
        raise OpUnavailableError(
            f"failed to load the sogkspace op library {lib}: {exc}"
        ) from exc
    if not _op_loaded():
        raise OpUnavailableError(
            f"{lib} loaded but does not register {OP_NAMESPACE}::latent_charge_sum"
        )
    ensure_registered()
    return True


def op_available() -> bool:
    return _op_loaded()


def require_op() -> None:
    if not load_op_library():
        raise OpUnavailableError(
            "the sogkspace op library was not found. Build it with:\n"
            "  cmake -S op -B op/build -DTORCH_DIR=$(python3 -c "
            "'import torch; print(torch.utils.cmake_prefix_path)')/Torch\n"
            "  cmake --build op/build -j\n"
            f"and set ${DEFAULT_LIB_ENV} if installed elsewhere, or use backend='reference'."
        )


def kernel_eligible(kernel: BaseInteractionKernel) -> bool:
    if isinstance(kernel, LESKernel):
        return True
    return isinstance(kernel, SOGKernel) and kernel.n_gaussian <= MAX_GAUSSIANS


# ── pure-PyTorch CPU reference (matches op/long_range/ops.cc verbatim) ───


def _frame_id_from_n_node(n_node_per_frame: torch.Tensor, n_total: int) -> torch.Tensor:
    device = n_node_per_frame.device
    nf = int(n_node_per_frame.numel())
    if nf == 0 or n_total == 0:
        return torch.zeros(n_total, dtype=torch.int64, device=device)
    counts = n_node_per_frame.to(dtype=torch.int64)
    ids = torch.repeat_interleave(
        torch.arange(nf, dtype=torch.int64, device=device), counts
    )
    if ids.numel() < n_total:
        pad = torch.zeros(n_total - ids.numel(), dtype=torch.int64, device=device)
        ids = torch.cat((ids, pad), dim=0)
    return ids[:n_total]


def _charges_of_frames(
    charge: torch.Tensor,
    node_mask: torch.Tensor,
    n_node_per_frame: torch.Tensor,
    total_charge: torch.Tensor,
    channel: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = charge.shape[0]
    nf = n_node_per_frame.shape[0]
    frame = _frame_id_from_n_node(n_node_per_frame, n_total=n)
    real = torch.arange(n, dtype=torch.int64, device=charge.device) < torch.sum(
        n_node_per_frame
    )
    weight = (node_mask & real).to(torch.float64)
    q = charge.to(torch.float64) * weight[:, None]
    count = weight.new_zeros(nf).index_add(0, frame, weight)
    count = torch.clamp(count, min=1.0)
    if channel >= 0:
        total = weight.new_zeros(nf).index_add(0, frame, q[:, channel])
        shift = (total - total_charge.to(torch.float64)) / count
        q = q.clone()
        q[:, channel] = q[:, channel] - shift[frame] * weight
    return q, weight, frame, count


def _kernel_from_coefficient(coefficient: torch.Tensor, kernel: int) -> BaseInteractionKernel:
    vals = coefficient.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    if kernel == KERNEL_CODE_LES:
        return LESKernel(alpha=float(vals[0].item()), trainable=False, dtype=torch.float64)
    if kernel == KERNEL_CODE_SOG:
        amp, rate = vals.reshape(2, -1)
        width = torch.sqrt(0.5 / (math.log(2.0) * rate))
        return SOGKernel(amplitude=amp, width=width, trainable=False, dtype=torch.float64)
    raise ValueError(f"unknown kernel code {kernel}")


def _direct_reference(
    coord: torch.Tensor,
    q: torch.Tensor,
    n_node_per_frame: torch.Tensor,
    interaction: BaseInteractionKernel,
    prefactor: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = coord.shape[0]
    potential = torch.zeros_like(q)
    force = torch.zeros_like(coord)
    atom_virial = coord.new_zeros(n, 3, 3)
    begin = 0
    for length in n_node_per_frame.tolist():
        end = begin + int(length)
        if length > 1:
            r_f = coord[begin:end]
            q_f = q[begin:end]
            m = int(length)
            idx = torch.triu_indices(m, m, offset=1, device=coord.device)
            src, dst = idx[0], idx[1]
            d = r_f[src] - r_f[dst]
            r_sq = torch.sum(d * d, dim=-1)
            value, slope = interaction.evaluate_and_slope(r_sq)
            pot_f = torch.zeros_like(q_f)
            pot_f = pot_f.index_add(0, src, q_f[dst] * value[:, None])
            pot_f = prefactor * pot_f.index_add(0, dst, q_f[src] * value[:, None])
            strength = torch.sum(q_f[src] * q_f[dst], dim=-1) * slope
            pair_force = -strength[:, None] * d
            f_f = torch.zeros_like(r_f).index_add(0, src, pair_force)
            f_f = prefactor * f_f.index_add(0, dst, -pair_force)
            half = (-0.5 * strength)[:, None, None] * d[:, :, None] * d[:, None, :]
            av_f = r_f.new_zeros(m, 3, 3).index_add(0, src, half)
            av_f = prefactor * av_f.index_add(0, dst, half)
            potential[begin:end] = pot_f
            force[begin:end] = f_f
            atom_virial[begin:end] = av_f
        begin = end
    return potential, force, atom_virial.reshape(n, 9)


def _bspline(x: torch.Tensor, order: int) -> torch.Tensor:
    val = None
    for j in range(order + 1):
        term = ((-1.0) ** j * math.comb(order, j)) * torch.clamp(x - j, min=0.0) ** (
            order - 1
        )
        val = term if val is None else val + term
    return val / math.factorial(order - 1)


def _bspline_integer_weights(order: int) -> list[float]:
    return [
        sum(
            (-1.0) ** j * math.comb(order, j) * max(l + 1.0 - j, 0.0) ** (order - 1)
            for j in range(order + 1)
        )
        / math.factorial(order - 1)
        for l in range(order - 1)
    ]


def _next_even_2357(n: int) -> int:
    n = max(4, int(n))
    if n % 2 != 0:
        n += 1
    while True:
        m = n
        for p in (2, 3, 5, 7):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 2


def _pme_energy_single_frame(
    q: torch.Tensor,
    coord: torch.Tensor,
    cell: torch.Tensor,
    strain: torch.Tensor,
    interaction: BaseInteractionKernel,
    order: int,
    spacing: float,
    prefactor: float,
) -> torch.Tensor:
    """Smooth B-spline PME energy for one frame (matches deepmd-kit-sog reciprocal.py)."""
    device, dtype = coord.device, coord.dtype
    n_node, n_ch = q.shape
    lengths = torch.linalg.norm(cell.detach(), dim=-1).tolist()
    n1, n2, n3 = (_next_even_2357(math.ceil(L / spacing)) for L in lengths)
    dims = (n1, n2, n3)
    n_mesh = n1 * n2 * n3

    cell_inv = torch.linalg.inv(cell)
    frac = coord @ cell_inv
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

    a_t = cell_inv.transpose(0, 1)
    a_t_strained = a_t - a_t @ strain
    metric = a_t_strained @ a_t_strained.transpose(0, 1)
    vol = torch.abs(torch.linalg.det(cell)) * (1.0 + strain[0, 0] + strain[1, 1] + strain[2, 2])

    g1 = m1[:, None, None]
    g2 = m2[None, :, None]
    g3 = m3[None, None, :]
    k_sq = (2.0 * math.pi) ** 2 * (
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
    transform = interaction.kspace(safe_k_sq)

    iw = _bspline_integer_weights(order)
    factors = []
    for m_axis, n_d in zip((m1, m2, m3), dims):
        theta = (2.0 * math.pi / n_d) * m_axis
        re = torch.zeros_like(theta)
        im = torch.zeros_like(theta)
        for l, w_l in enumerate(iw):
            re = re + w_l * torch.cos(theta * l)
            im = im + w_l * torch.sin(theta * l)
        factors.append(1.0 / (re * re + im * im))
    factor = factors[0][:, None, None] * factors[1][None, :, None] * factors[2][None, None, :]
    influence = torch.where(
        keep, (prefactor * transform * factor) / vol, torch.zeros_like(transform)
    )

    pot_mesh = torch.fft.irfftn(
        spectrum * influence[None, ...], s=dims, dim=(-3, -2, -1), norm="forward"
    )
    stencil_pot = pot_mesh.reshape(-1)[target.reshape(-1)].reshape(n_node, n_ch, -1)
    pot = torch.sum(stencil_pot * weight[:, None, :], dim=-1)
    pot = pot - prefactor * interaction.contact_value(q) * q
    return (0.5 * torch.sum(q * pot, dim=-1)).sum()


def _mesh_reference(
    coord: torch.Tensor,
    q: torch.Tensor,
    weight: torch.Tensor,
    n_node_per_frame: torch.Tensor,
    box: torch.Tensor,
    interaction: BaseInteractionKernel,
    prefactor: float,
    order: int,
    spacing: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    potential = torch.zeros_like(q)
    force = torch.zeros_like(coord)
    atom_virial = coord.new_zeros(coord.shape[0], 3, 3)
    begin = 0
    for f, length in enumerate(n_node_per_frame.tolist()):
        length = int(length)
        end = begin + length
        if length > 0:
            fq = q[begin:end].detach().requires_grad_(True)
            fr = coord[begin:end].detach().requires_grad_(True)
            strain = torch.zeros(3, 3, dtype=torch.float64, device=coord.device, requires_grad=True)
            cell = box[f].reshape(3, 3).to(device=coord.device, dtype=torch.float64)
            with torch.enable_grad():
                e = _pme_energy_single_frame(
                    fq, fr, cell, strain, interaction, order, spacing, prefactor
                )
                d_q, d_r, d_s = torch.autograd.grad(e, (fq, fr, strain))
            ff = -d_r
            moment = ff[:, :, None] * coord[begin:end, None, :]
            fw = weight[begin:end]
            cnt = torch.clamp(fw.sum(), min=1.0)
            rest = (-d_s - moment.sum(dim=0)) / cnt
            potential[begin:end] = d_q
            force[begin:end] = ff
            atom_virial[begin:end] = moment + rest * fw[:, None, None]
        begin = end
    return potential, force, atom_virial.reshape(-1, 9)


def latent_charge_sum_cpu_reference(
    coord: torch.Tensor,
    charge: torch.Tensor,
    node_mask: torch.Tensor,
    n_node_per_frame: torch.Tensor,
    total_charge: torch.Tensor,
    box: Optional[torch.Tensor],
    coefficient: torch.Tensor,
    communicator: torch.Tensor,
    kernel: int,
    channel: int,
    prefactor: float,
    order: int,
    spacing: float,
    mesh_backend: int = 0,
    force_mode: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch float64 reference implementation of ``sogkspace::latent_charge_sum``."""
    if int(communicator.reshape(-1)[0].item()) != 0:
        raise NotImplementedError(
            "CPU reference evaluates a single domain; multi-rank requires the CUDA op"
        )
    del mesh_backend, force_mode  # CPU reference always uses exact direct / B-spline PME
    nf = n_node_per_frame.shape[0]
    q, weight, frame, count = _charges_of_frames(
        charge, node_mask, n_node_per_frame, total_charge, channel
    )
    has_cell = (
        torch.zeros(nf, dtype=torch.bool, device="cpu")
        if box is None
        else torch.any(box != 0.0, dim=-1)
    )
    if bool(has_cell.any()) != bool(has_cell.all()):
        raise ValueError("latent_charge_sum: every frame of a call is periodic, or none is")
    interaction = _kernel_from_coefficient(coefficient, kernel)
    if bool(has_cell.any()):
        assert box is not None
        potential, force, atom_virial = _mesh_reference(
            coord, q, weight, n_node_per_frame, box, interaction, prefactor, order, spacing
        )
    else:
        potential, force, atom_virial = _direct_reference(
            coord, q, n_node_per_frame, interaction, prefactor
        )
    virial = coord.new_zeros(nf, 9).index_add(0, frame, atom_virial)
    atom_energy = 0.5 * torch.sum(q * potential, dim=-1, keepdim=True)
    grad_q = potential * weight[:, None]
    if channel >= 0:
        mean = coord.new_zeros(nf).index_add(0, frame, grad_q[:, channel])
        grad_q = grad_q.clone()
        grad_q[:, channel] = grad_q[:, channel] - (mean / count)[frame] * weight
    return (
        atom_energy,
        grad_q.to(charge.dtype),
        force.to(charge.dtype),
        atom_virial.to(charge.dtype),
        virial.to(charge.dtype),
    )


def _fake(
    coord: torch.Tensor,
    charge: torch.Tensor,
    node_mask: torch.Tensor,
    n_node_per_frame: torch.Tensor,
    total_charge: torch.Tensor,
    box: Optional[torch.Tensor],
    coefficient: torch.Tensor,
    communicator: torch.Tensor,
    kernel: int,
    channel: int,
    prefactor: float,
    order: int,
    spacing: float,
    mesh_backend: int = 0,
    force_mode: int = 0,
):
    n = coord.shape[0]
    return (
        coord.new_empty(n, 1),
        torch.empty_like(charge),
        charge.new_empty(n, 3),
        charge.new_empty(n, 9),
        charge.new_empty(n_node_per_frame.shape[0], 9),
    )


@cache
def _register() -> None:
    torch.library.register_fake(f"{OP_NAMESPACE}::latent_charge_sum")(_fake)
    library = torch.library.Library(OP_NAMESPACE, "IMPL")
    library.impl("latent_charge_sum", latent_charge_sum_cpu_reference, "CPU")
    _register.library = library  # keep registration alive


def ensure_registered() -> None:
    ns = _namespace()
    if ns is not None and isinstance(
        getattr(ns, "latent_charge_sum", None), torch._ops.OpOverloadPacket
    ):
        _register()


# ── high-level typed wrapper ─────────────────────────────────────────────


def _is_fake_tensor(t: torch.Tensor) -> bool:
    """True if ``t`` is a FakeTensor / ProxyTensor (must never be stored in eager caches)."""
    try:
        from torch._subclasses.fake_tensor import is_fake

        if is_fake(t):
            return True
    except Exception:
        pass
    return isinstance(t, torch.fx.Proxy)


def _cached_operator_args(kernel: BaseInteractionKernel) -> tuple[int, torch.Tensor]:
    stamp = kernel.version_stamp()
    cached = getattr(kernel, "_sog_op_args_cache", None)
    if stamp and cached is not None and cached[0] == stamp:
        return cached[1], cached[2]
    code, coef = kernel.operator_arguments()
    if stamp and not _is_fake_tensor(coef):
        kernel._sog_op_args_cache = (stamp, code, coef)
        kernel._sog_op_coef_dev_cache = None
    return code, coef


def _cached_spacing(
    kernel: BaseInteractionKernel,
    mesh_backend: str,
    eff_order: int,
    accuracy: float,
    force_mode: str,
    accuracy_metric: str,
    kspace_tolerance: float = 1e-8,
) -> float:
    stamp = kernel.version_stamp()
    key = (
        stamp,
        str(mesh_backend),
        int(eff_order),
        float(accuracy),
        str(force_mode),
        str(accuracy_metric),
        float(kspace_tolerance),
    )
    cache_map = getattr(kernel, "_sog_spacing_cache", None)
    if stamp and isinstance(cache_map, dict) and key in cache_map:
        return cache_map[key]
    val = grid_rule.spacing(
        mesh_backend,
        eff_order,
        kernel.sigma_min(),
        kernel.kspace_cutoff(kspace_tolerance),
        accuracy=accuracy,
        force_mode=force_mode,
        metric=accuracy_metric,
    )
    if stamp:
        if not isinstance(cache_map, dict) or len(cache_map) >= 32:
            cache_map = {}
            kernel._sog_spacing_cache = cache_map
        cache_map[key] = float(val)
    return float(val)


def latent_charge_sum(
    coord: torch.Tensor,
    charge: torch.Tensor,
    node_mask: torch.Tensor,
    n_node_per_frame: torch.Tensor,
    total_charge: torch.Tensor,
    kernel: BaseInteractionKernel,
    *,
    channel: int = 0,
    prefactor: float = COULOMB_CONSTANT,
    communicator: Optional[torch.Tensor] = None,
    box: Optional[torch.Tensor] = None,
    order: int = 6,
    spacing: Optional[float] = None,
    mesh_backend: str = "midtown",
    force_mode: str = "ad",
    accuracy: float = grid_rule.DEFAULT_ACCURACY,
    accuracy_metric: str = "energy",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Call ``sogkspace::latent_charge_sum`` (CUDA op or CPU reference).

    Parameters
    ----------
    coord : (N, 3) float64
    charge : (N, C) float32 (or (N,) auto-unsqueezed to (N, 1))
    node_mask : (N,) bool
    n_node_per_frame : (F,) int64
    total_charge : (F,) float64
    kernel : SOGKernel or LESKernel
    box : (F, 9) float64 CPU tensor (or (3, 3) / (9,)), or None for non-periodic.
          Pin memory (``box.pin_memory()``) for CUDA Graph Replay under NPT.
    """
    if not isinstance(kernel, BaseInteractionKernel):
        raise TypeError(
            f"sog.v2 requires a real-space BaseInteractionKernel (SOGKernel/LESKernel), "
            f"got {type(kernel).__name__}"
        )
    if not kernel_eligible(kernel):
        raise ValueError(f"kernel {kernel!r} is not supported by latent_charge_sum")

    if charge.dim() == 1:
        charge = charge.unsqueeze(1)
    if box is not None:
        if box.shape == (3, 3) or box.shape == (9,):
            box = box.reshape(1, 9)
        elif box.dim() == 3 and box.shape[1:] == (3, 3):
            box = box.reshape(box.shape[0], 9)
        if box.device.type != "cpu" or box.dtype != torch.float64:
            box = box.detach().to(device="cpu", dtype=torch.float64).contiguous()
        else:
            box = box.contiguous()

    try:
        backend_code = MESH_BACKEND_CODES[mesh_backend]
    except KeyError as exc:
        raise ValueError(
            f"unknown mesh_backend {mesh_backend!r}; expected 'bspline', 'midtown', or 'quads'"
        ) from exc
    try:
        force_code = FORCE_MODE_CODES[force_mode]
    except KeyError as exc:
        raise ValueError(
            f"unknown force_mode {force_mode!r}; expected 'ad' or 'ik'"
        ) from exc
    if force_code != 0 and backend_code == 0:
        raise ValueError("force_mode='ik' requires mesh_backend='midtown' or 'quads'")

    eff_order = grid_rule.effective_order(mesh_backend, order)
    if spacing is None:
        if box is not None:
            spacing_val = _cached_spacing(
                kernel,
                mesh_backend,
                eff_order,
                accuracy,
                force_mode,
                accuracy_metric,
            )
        else:
            spacing_val = 1.0
    else:
        spacing_val = float(spacing)

    if communicator is None:
        communicator = torch.zeros(1, dtype=torch.int64, device="cpu")

    code, coef_cpu = _cached_operator_args(kernel)
    coord_64 = coord.to(torch.float64).contiguous()
    charge_32 = charge.to(torch.float32).contiguous()
    mask_b = node_mask.to(torch.bool).contiguous()
    nf_64 = n_node_per_frame.to(device=coord_64.device, dtype=torch.int64).contiguous()
    qtot_64 = total_charge.to(device=coord_64.device, dtype=torch.float64).contiguous()

    if coord_64.is_cuda:
        require_op()
        if backend_code != 0 and box is not None:
            coef_arg = coef_cpu
        else:
            stamp = kernel.version_stamp()
            dev_cache = getattr(kernel, "_sog_op_coef_dev_cache", None)
            if (
                stamp
                and dev_cache is not None
                and dev_cache[0] == stamp
                and dev_cache[1] == coord_64.device
            ):
                coef_arg = dev_cache[2]
            else:
                coef_arg = coef_cpu.to(coord_64.device)
                if stamp and not _is_fake_tensor(coef_arg):
                    kernel._sog_op_coef_dev_cache = (stamp, coord_64.device, coef_arg)
        return torch.ops.sogkspace.latent_charge_sum(
            coord_64,
            charge_32,
            mask_b,
            nf_64,
            qtot_64,
            box,
            coef_arg,
            communicator,
            int(code),
            int(channel),
            float(prefactor),
            int(eff_order),
            float(spacing_val),
            int(backend_code),
            int(force_code),
        )

    # CPU path: dispatch via op if loaded, else direct pure-PyTorch reference.
    if _op_loaded():
        return torch.ops.sogkspace.latent_charge_sum(
            coord_64,
            charge_32,
            mask_b,
            nf_64,
            qtot_64,
            box,
            coef_cpu,
            communicator,
            int(code),
            int(channel),
            float(prefactor),
            int(eff_order),
            float(spacing_val),
            int(backend_code),
            int(force_code),
        )
    return latent_charge_sum_cpu_reference(
        coord_64,
        charge_32,
        mask_b,
        nf_64,
        qtot_64,
        box,
        coef_cpu,
        communicator,
        int(code),
        int(channel),
        float(prefactor),
        int(eff_order),
        float(spacing_val),
        int(backend_code),
        int(force_code),
    )


__all__ = [
    "OP_NAMESPACE",
    "DEFAULT_LIB_ENV",
    "MAX_CHANNELS",
    "MAX_GAUSSIANS",
    "MAX_ORDER",
    "MESH_BACKEND_CODES",
    "FORCE_MODE_CODES",
    "OpUnavailableError",
    "resolve_library",
    "load_op_library",
    "op_available",
    "require_op",
    "ensure_registered",
    "kernel_eligible",
    "latent_charge_sum_cpu_reference",
    "latent_charge_sum",
]
