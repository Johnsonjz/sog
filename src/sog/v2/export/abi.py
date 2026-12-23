"""Artifact ABIs and protocols for PyTorch 2.x single-graph (1F+1B) deployment."""

from __future__ import annotations

from typing import Any, Protocol, Sequence, runtime_checkable

import torch

GRAPH_TENSOR_NAMES = (
    "atype",
    "n_node",
    "n_local",
    "edge_index",
    "edge_vec",
    "edge_mask",
    "destination_order",
    "destination_row_ptr",
    "source_order",
    "source_row_ptr",
)

COMM_TENSOR_NAMES = (
    "send_list",
    "send_proc",
    "recv_proc",
    "send_num",
    "recv_num",
    "communicator",
    "nlocal",
    "nghost",
)

SINGLE_RANK_FULL_LR_INPUTS = GRAPH_TENSOR_NAMES + ("coord", "box")
WITH_COMM_FULL_LR_INPUTS = GRAPH_TENSOR_NAMES + COMM_TENSOR_NAMES + ("coord", "box")

FULL_LR_OUTPUT_KEYS = ("energy", "force", "virial")


@runtime_checkable
class FullLRTraceable(Protocol):
    """Single-graph SR+LR trace entry point (1F+1B with in-graph ``latent_charge_sum``)."""

    def full_lr_sample_inputs(
        self,
        *,
        n_node: int,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float64,
    ) -> tuple: ...

    def full_lr_dynamic_shapes(self, *sample_inputs) -> Any: ...

    def trace_full_lr(
        self, *inputs, tracing_mode: str = "symbolic", **kwargs
    ) -> torch.nn.Module: ...


def validate_output_keys(
    outputs: Any, expected: Sequence[str], *, what: str = "artifact"
) -> None:
    """Fail loudly when a traced module's output keys diverge from the ABI."""
    if isinstance(outputs, dict):
        got = tuple(outputs.keys())
    elif isinstance(outputs, (tuple, list)):
        got = tuple(str(i) for i in range(len(outputs)))
    else:
        raise TypeError(f"{what}: traced module returned {type(outputs)!r}")
    if got != tuple(expected):
        raise RuntimeError(
            f"{what} output keys diverge from the ABI: got {got}, expected {tuple(expected)}"
        )


def make_coord_box_samples(
    nloc: int,
    box_length: float,
    *,
    n_frames: int = 1,
    dtype: torch.dtype = torch.float64,
    device: torch.device = torch.device("cpu"),
    pin_box: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic ``(coord, box)`` samples for tracing a full-LR artifact.

    ``box`` is kept on CPU float64 (matching ``sogkspace::latent_charge_sum``),
    optionally pinned for CUDA Graph Replay under NPT.
    """
    g = torch.Generator(device="cpu").manual_seed(1234)
    coord = torch.rand(n_frames * nloc, 3, generator=g, dtype=torch.float64) * box_length
    coord = coord.view(n_frames, nloc, 3).to(dtype=dtype, device=device)
    box = (
        torch.diag(torch.tensor([box_length] * 3, dtype=torch.float64))
        .reshape(1, 9)
        .repeat(n_frames, 1)
        .contiguous()
    )
    if pin_box and torch.cuda.is_available():
        box = box.pin_memory()
    return coord, box


__all__ = [
    "GRAPH_TENSOR_NAMES",
    "COMM_TENSOR_NAMES",
    "SINGLE_RANK_FULL_LR_INPUTS",
    "WITH_COMM_FULL_LR_INPUTS",
    "FULL_LR_OUTPUT_KEYS",
    "FullLRTraceable",
    "validate_output_keys",
    "make_coord_box_samples",
]
