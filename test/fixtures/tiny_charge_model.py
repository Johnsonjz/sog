"""Framework-neutral reference model for SOG 2.0 export-pipeline tests."""

from __future__ import annotations

import torch
import torch.nn as nn

from sog.v2 import SOGKernel, TraceableLongRangeSolver, vir9_to_3x3
from sog.v2.export.abi import make_coord_box_samples
from sog.v2.export.trace import trace_with_make_fx


class TinyChargeModel(nn.Module):
    def __init__(self, kernel: SOGKernel, *, box_length: float = 10.0) -> None:
        super().__init__()
        self.box_length = float(box_length)
        self.register_buffer("w", torch.tensor([0.3, -0.2, 0.1], dtype=torch.float64))
        self.solver = TraceableLongRangeSolver.from_kernel(
            kernel, box_size_max=box_length * 1.2, channel=0
        )

    def _graph_inputs(
        self,
        n_node: int = 8,
        n_edge: int = 12,
        dtype: torch.dtype = torch.float64,
        device: torch.device = torch.device("cpu"),
    ):
        N, E = int(n_node), int(n_edge)
        atype = torch.zeros(N, dtype=torch.int64, device=device)
        n_node_t = torch.tensor([N], dtype=torch.int64, device=device)
        n_local_t = torch.tensor([N], dtype=torch.int64, device=device)
        src = torch.arange(E, device=device) % N
        dst = (src + 1) % N
        edge_index = torch.stack([src, dst]).to(torch.int64)
        edge_vec = torch.zeros(E, 3, dtype=dtype, device=device)
        edge_mask = torch.ones(E, dtype=dtype, device=device)
        dest_order = torch.argsort(dst)
        dest_row = torch.searchsorted(dst[dest_order], torch.arange(N + 1, device=device))
        src_order = torch.argsort(src)
        src_row = torch.searchsorted(src[src_order], torch.arange(N + 1, device=device))
        coord, box = make_coord_box_samples(N, self.box_length, dtype=dtype, device=device)
        coord = coord.reshape(-1, 3)
        return (
            atype,
            n_node_t,
            n_local_t,
            edge_index,
            edge_vec,
            edge_mask,
            dest_order.to(torch.int64),
            dest_row.to(torch.int64),
            src_order.to(torch.int64),
            src_row.to(torch.int64),
            coord,
            box,
        )

    def full_lr(
        self,
        atype,
        n_node,
        n_local,
        edge_index,
        edge_vec,
        edge_mask,
        destination_order,
        destination_row_ptr,
        source_order,
        source_row_ptr,
        coord,
        box,
    ):
        w = self.w
        q_raw = (coord * w).sum(-1, keepdim=True)
        node_mask = torch.arange(coord.shape[0], device=coord.device) < n_local.reshape(-1)[0]
        atom_e, dq_raw, f_dir, _atom_vir, vir9 = self.solver.solve(
            coord, q_raw.detach(), box=box, node_mask=node_mask
        )
        e_sr = 0.5 * (coord * coord).sum()
        f_sr = -coord
        # dq_raw already carries the exact constraint VJP; dq_raw/dr = w.
        f_resp = -dq_raw * w.unsqueeze(0)
        w_tot = (
            f_sr.transpose(0, 1) @ coord
            + f_resp.transpose(0, 1) @ coord
            + vir9_to_3x3(vir9[0])
        )
        return {
            "energy": (e_sr.detach() + atom_e.sum()).reshape(1),
            "force": f_sr + f_resp + f_dir,
            "virial": w_tot.reshape(1, 9),
        }

    def full_lr_sample_inputs(
        self,
        *,
        n_node: int = 8,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float64,
    ):
        return self._graph_inputs(n_node=n_node, device=device, dtype=dtype)

    def full_lr_dynamic_shapes(self, *sample_inputs):
        return None

    def trace_full_lr(self, *inputs, tracing_mode: str = "symbolic", **kwargs):
        return trace_with_make_fx(_FullLR(self), inputs, tracing_mode=tracing_mode)


class _FullLR(nn.Module):
    def __init__(self, model: TinyChargeModel) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        atype,
        n_node,
        n_local,
        edge_index,
        edge_vec,
        edge_mask,
        destination_order,
        destination_row_ptr,
        source_order,
        source_row_ptr,
        coord,
        box,
    ):
        return self.model.full_lr(
            atype,
            n_node,
            n_local,
            edge_index,
            edge_vec,
            edge_mask,
            destination_order,
            destination_row_ptr,
            source_order,
            source_row_ptr,
            coord,
            box,
        )
