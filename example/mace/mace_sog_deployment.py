"""MACE -> ``sog.v2`` 2.0 single-graph (1F+1B) deployment walkthrough.

Demonstrates how a periodic MLIP exposes ``FullLRTraceable`` using the
real-space ``SOGKernel``, periodic ``edge_vec`` differentiation (giving exact
forces and exact periodic virials ``-(edge_vec^T @ g_edge) + vir_lr``), and
``TraceableLongRangeSolver`` (or the CUDA ``sogkspace::latent_charge_sum`` op)
to export a ``.pt2`` artifact.

Run from the repo root::

    python example/mace/mace_sog_deployment.py            # trace + export + metadata
    python example/mace/mace_sog_deployment.py --compile  # also AOTI-compile .pt2
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import tempfile

_SRC = pathlib.Path(__file__).resolve().parents[2] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import torch
import torch.nn as nn

from sog.v2 import (
    SOGKernel,
    TraceableLongRangeSolver,
    vir9_to_3x3,
)
from sog.v2.export import (
    FULL_LR_OUTPUT_KEYS,
    build_metadata,
    check_toolchain,
    compile_artifact,
    export_program,
    install_artifacts,
    load_package,
    make_coord_box_samples,
    output_keys_of,
    trace_with_make_fx,
    validate_output_keys,
)


class MACESOGDeployable(nn.Module):
    """MACE-shaped periodic stand-in implementing ``FullLRTraceable`` (1F+1B).

    Short-range energy and latent charges are functions of periodic edge
    vectors ``edge_vec = r[dst] - r[src] + shifts``. Differentiating
    ``e_sr + sum(dq_raw * q_raw)`` once w.r.t. ``edge_vec`` yields both the
    exact SR+response forces (via sender/receiver scatter) and the exact
    periodic affine virial ``-(edge_vec^T @ g_edge)`` (unlike ``f_resp^T @ coord``,
    which misses periodic shift contributions).
    """

    def __init__(
        self,
        kernel: SOGKernel,
        *,
        box_length: float = 10.0,
        feat_dim: int = 4,
    ) -> None:
        super().__init__()
        self.box_length = float(box_length)
        g = torch.Generator().manual_seed(0)
        self.register_buffer("W", torch.randn(feat_dim, 3, generator=g, dtype=torch.float64) * 0.25)
        self.register_buffer("a", torch.randn(feat_dim, generator=g, dtype=torch.float64) * 0.2)
        self.solver = TraceableLongRangeSolver.from_kernel(
            kernel, box_size_max=box_length * 1.2, channel=0
        )

    def _graph_inputs(
        self,
        n_node: int = 8,
        n_edge: int | None = None,
        dtype: torch.dtype = torch.float64,
        device: torch.device = torch.device("cpu"),
    ):
        N = int(n_node)
        E = int(n_edge if n_edge is not None else max(1, (3 * N) // 2))
        atype = torch.zeros(N, dtype=torch.int64, device=device)
        n_node_t = torch.tensor([N], dtype=torch.int64, device=device)
        n_local_t = torch.tensor([N], dtype=torch.int64, device=device)
        src = torch.arange(E, device=device) % N
        dst = (src + 1) % N
        edge_index = torch.stack([src, dst]).to(torch.int64)
        coord, box = make_coord_box_samples(N, self.box_length, dtype=dtype, device=device)
        coord = coord.reshape(-1, 3)
        cell = box.reshape(3, 3).to(dtype=dtype, device=device)
        # Minimum-image periodic edge vectors: edge_vec = r[dst] - r[src] + shifts
        raw_d = coord[dst] - coord[src]
        frac_d = raw_d @ torch.linalg.inv(cell)
        shifts = -torch.round(frac_d) @ cell
        edge_vec = (raw_d + shifts).contiguous()
        edge_mask = torch.ones(E, dtype=dtype, device=device)
        dest_order = torch.argsort(dst)
        dest_row = torch.searchsorted(dst[dest_order], torch.arange(N + 1, device=device))
        src_order = torch.argsort(src)
        src_row = torch.searchsorted(src[src_order], torch.arange(N + 1, device=device))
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

    def _backbone_from_edges(
        self,
        edge_index: torch.Tensor,
        edge_vec: torch.Tensor,
        edge_mask: torch.Tensor,
        n_nodes: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute SR energy and raw per-atom charges strictly from ``edge_vec``."""
        dst = edge_index[1]
        r_sq = (edge_vec * edge_vec).sum(dim=-1)
        e_sr = 0.05 * (r_sq * edge_mask).sum()

        edge_msg = torch.tanh(edge_vec @ self.W.t()) * edge_mask.unsqueeze(-1)  # (E, F)
        node_feats = edge_vec.new_zeros((n_nodes, self.W.shape[0]))
        node_feats = node_feats.index_add(0, dst, edge_msg)
        q_raw = (node_feats * self.a).sum(dim=-1, keepdim=True)  # (N, 1)
        return e_sr, q_raw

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
        """Mode B (1F+1B): SR + LR in a single graph with exact periodic edge virial."""
        n_tot = coord.shape[0]
        src = edge_index[0]
        dst = edge_index[1]

        # 1. Backbone -> SR energy + raw latent charges as functions of edge_vec
        ev = edge_vec.detach().requires_grad_(True)
        with torch.enable_grad():
            e_sr, q_raw = self._backbone_from_edges(edge_index, ev, edge_mask, n_tot)

            # 2. Owned mask (rows [0, n_local) are owned; ghosts carry zero charge)
            node_mask = torch.arange(n_tot, device=coord.device) < n_local.reshape(-1)[0]

            # 3. In-graph solve (on CUDA production, call sogkspace::latent_charge_sum —
            #    identical 5-tuple output contract!)
            atom_e, dq_raw, f_dir, _atom_vir, vir9 = self.solver.solve(
                coord, q_raw.detach(), box=box, node_mask=node_mask
            )

            # 4. ONE fused backward w.r.t. edge_vec (exact SR + charge-response force & virial)
            fused = e_sr + (dq_raw.detach().to(q_raw.dtype) * q_raw).sum()
            (g_edge,) = torch.autograd.grad(fused, (ev,))

        # edge_vec = r[dst] - r[src] + shifts -> F[src] += g_edge, F[dst] -= g_edge
        f_sr_resp = torch.zeros_like(coord)
        f_sr_resp = f_sr_resp.index_add(0, src, g_edge)
        f_sr_resp = f_sr_resp.index_add(0, dst, -g_edge)

        # Exact periodic affine virial: W = -(g_edge^T @ edge_vec) + vir_lr
        w_sr_resp = -(g_edge.transpose(0, 1) @ edge_vec)
        w_tot = w_sr_resp + vir9_to_3x3(vir9[0])
        return {
            "energy": (e_sr.detach() + atom_e.sum()).reshape(1),
            "force": f_sr_resp + f_dir,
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
    def __init__(self, model: MACESOGDeployable) -> None:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile", action="store_true", help="Also run AOTI .pt2 compilation")
    args = parser.parse_args()

    kernel = SOGKernel.from_rcut(6.0, trainable=False)
    model = MACESOGDeployable(kernel)
    inputs = model.full_lr_sample_inputs(n_node=8)

    traced = model.trace_full_lr(*inputs)
    keys = output_keys_of(traced, inputs)
    validate_output_keys({k: None for k in keys}, FULL_LR_OUTPUT_KEYS, what="mace_full_lr")

    with torch.no_grad():
        eager_out = model.full_lr(*inputs)
        traced_out = traced(*inputs)
    for k in FULL_LR_OUTPUT_KEYS:
        assert torch.allclose(eager_out[k], traced_out[k], atol=1e-10, rtol=0)

    exported = export_program(traced, inputs)
    print(f"[ok] traced & exported full_lr with keys={keys}, E={eager_out['energy'].item():.6f} eV")

    if args.compile:
        problems = check_toolchain()
        if problems:
            raise SystemExit("; ".join(problems))
        with tempfile.TemporaryDirectory() as tmp:
            pt2 = pathlib.Path(tmp) / "mace_sog_full_lr.pt2"
            payload = compile_artifact(exported, pt2, cuda=False)
            meta = build_metadata({"full_lr": FULL_LR_OUTPUT_KEYS})
            install_artifacts(pt2, {"full_lr": payload}, metadata=meta)
            fn = load_package(pt2)
            with torch.no_grad():
                loaded = fn(*inputs)
            if isinstance(loaded, dict):
                for k in FULL_LR_OUTPUT_KEYS:
                    assert torch.allclose(loaded[k], eager_out[k], atol=1e-8, rtol=0)
            print(f"[ok] AOTI compiled, packaged ({len(payload)} bytes), and verified")


if __name__ == "__main__":
    main()
