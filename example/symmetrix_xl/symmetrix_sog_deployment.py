"""Symmetrix-XL (MACE Kokkos) -> ``sog.v2`` 2.0 deployment walkthrough.

Demonstrates both Symmetrix-XL + SOG 2.0 execution patterns:

1. **Zero-recompile prebuilt-wheel route** (``symmetrix.sog``):
   Couples two native ``Symmetrix`` Kokkos evaluators (``mace_sr.json`` +
   ``mace_q.json``) with ``sog.v2.LongRangeSolver`` (``sogkspace::latent_charge_sum``),
   recovering the exact charge-response force and periodic affine virial via
   strictly positive shifted node weights::

       c = -min(dq) + 1.0  > 0
       w_i^+ = dq_i + c    >= 1.0
       F_resp = F_q(w^+) - c * F_q(1)
       W_resp = W_q(w^+) - c * W_q(1)

2. **Native C++ 1F+1B route** (``MACEKokkos`` virtual hooks, mirroring
   ``MACELESKokkos`` in ``libsymmetrix``):
   Computes ``(H1, H2)`` once, evaluates ``q_raw`` and ``sogkspace::latent_charge_sum``,
   injects ``dq_raw`` directly into ``(H1_adj, H2_adj)``, and runs ONE reverse
   pass — also traceable via ``make_fx`` -> ``torch.export`` -> AOTInductor ``.pt2``.

Run from the repo root::

    python example/symmetrix_xl/symmetrix_sog_deployment.py            # parity + FD + trace + export
    python example/symmetrix_xl/symmetrix_sog_deployment.py --compile  # also AOTI-compile .pt2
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
import torch.nn.functional as F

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


class SymmetrixMACEStandIn(nn.Module):
    """Two-layer MACE stand-in exposing Symmetrix-XL's ``(H1, H2)`` readout split."""

    def __init__(self, kernel: SOGKernel, *, box_length: float = 10.5, channels: int = 8) -> None:
        super().__init__()
        self.box_length = float(box_length)
        self.channels = int(channels)
        g = torch.Generator().manual_seed(0)
        self.register_buffer("w_e1", torch.randn(channels, 3, generator=g, dtype=torch.float64) * 0.25)
        self.register_buffer("w_e2", torch.randn(channels, channels, generator=g, dtype=torch.float64) * 0.25)
        # SR energy readouts on H1 (linear) and H2 (nonlinear MLP)
        self.register_buffer("sr_r1", torch.randn(channels, generator=g, dtype=torch.float64) * 0.2)
        self.register_buffer("sr_r2_w1", torch.randn(channels, channels, generator=g, dtype=torch.float64) * 0.25)
        self.register_buffer("sr_r2_w2", torch.randn(channels, generator=g, dtype=torch.float64) * 0.2)
        # SOG latent-charge readouts on H1 (linear) and H2 (nonlinear MLP)
        self.register_buffer("q_r1", torch.randn(channels, generator=g, dtype=torch.float64) * 0.2)
        self.register_buffer("q_r2_w1", torch.randn(channels, channels, generator=g, dtype=torch.float64) * 0.25)
        self.register_buffer("q_r2_w2", torch.randn(channels, generator=g, dtype=torch.float64) * 0.2)

        self.solver = TraceableLongRangeSolver.from_kernel(
            kernel, box_size_max=box_length * 1.25, channel=0
        )

    def _features(self, edge_index: torch.Tensor, edge_vec: torch.Tensor, edge_mask: torch.Tensor, n_nodes: int):
        src, dst = edge_index[0], edge_index[1]
        m0 = torch.tanh(edge_vec @ self.w_e1.t()) * edge_mask.unsqueeze(-1)
        h1 = edge_vec.new_zeros((n_nodes, self.channels)).index_add(0, dst, m0)
        m1 = torch.tanh(h1[src] @ self.w_e2.t()) * edge_mask.unsqueeze(-1)
        h2 = edge_vec.new_zeros((n_nodes, self.channels)).index_add(0, dst, m1)
        return h1, h2

    def _readouts(self, h1: torch.Tensor, h2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e_node = (h1 * self.sr_r1).sum(dim=-1) + (F.silu(h2 @ self.sr_r2_w1.t()) * self.sr_r2_w2).sum(dim=-1)
        q_node = (h1 * self.q_r1).sum(dim=-1) + (F.silu(h2 @ self.q_r2_w1.t()) * self.q_r2_w2).sum(dim=-1)
        return e_node, q_node.unsqueeze(-1)

    def _weighted_q_eval(self, edge_index, edge_vec, edge_mask, coord, node_weights: torch.Tensor):
        """Mimics Symmetrix-XL's native ``_set_alchemical_weights`` on ``mace_q.json`` (w_i >= 0)."""
        assert bool((node_weights >= 0).all()), "alchemical node weights must be nonnegative"
        n_tot = coord.shape[0]
        src, dst = edge_index[0], edge_index[1]
        ev = edge_vec.detach().requires_grad_(True)
        with torch.enable_grad():
            h1, h2 = self._features(edge_index, ev, edge_mask, n_tot)
            _, q_raw = self._readouts(h1, h2)
            weighted = (q_raw.squeeze(-1) * node_weights).sum()
            (g_edge,) = torch.autograd.grad(weighted, (ev,))
        force = torch.zeros_like(coord).index_add(0, src, g_edge).index_add(0, dst, -g_edge)
        vir = -(g_edge.transpose(0, 1) @ edge_vec)
        return q_raw.detach(), force.detach(), 0.5 * (vir + vir.transpose(0, 1)).detach()

    def evaluate_shifted_alchemical_route(self, edge_index, edge_vec, edge_mask, coord, box):
        """Zero-recompile Symmetrix-XL route: SR pass + shifted nonnegative node-weight q response."""
        n_tot = coord.shape[0]
        src, dst = edge_index[0], edge_index[1]
        ev = edge_vec.detach().requires_grad_(True)
        with torch.enable_grad():
            h1, h2 = self._features(edge_index, ev, edge_mask, n_tot)
            e_node, _ = self._readouts(h1, h2)
            e_sr = e_node.sum()
            (g_sr,) = torch.autograd.grad(e_sr, (ev,))
        f_sr = torch.zeros_like(coord).index_add(0, src, g_sr).index_add(0, dst, -g_sr)
        w_sr = -(g_sr.transpose(0, 1) @ edge_vec)
        w_sr = 0.5 * (w_sr + w_sr.transpose(0, 1))

        ones = torch.ones(n_tot, dtype=coord.dtype, device=coord.device)
        q_raw, f_q1, w_q1 = self._weighted_q_eval(edge_index, edge_vec, edge_mask, coord, ones)

        node_mask = torch.ones(n_tot, dtype=torch.bool, device=coord.device)
        atom_e, dq_raw, f_dir, _av, vir9 = self.solver.solve(coord, q_raw, box=box, node_mask=node_mask)

        dq_1d = dq_raw.detach().to(coord.dtype).reshape(n_tot)
        shift = float((-dq_1d.min()).item() + 1.0)
        _, f_qpos, w_qpos = self._weighted_q_eval(edge_index, edge_vec, edge_mask, coord, dq_1d + shift)

        f_resp = f_qpos - shift * f_q1
        w_resp = w_qpos - shift * w_q1
        return {
            "energy": (e_sr.detach() + atom_e.sum()).reshape(1),
            "force": f_sr.detach() + f_resp + f_dir,
            "virial": (w_sr.detach() + w_resp + vir9_to_3x3(vir9[0])).reshape(1, 9),
        }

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
        """Native 1F+1B route (matching C++ ``MACEKokkos`` hook injection into ``H1_adj``/``H2_adj``)."""
        n_tot = coord.shape[0]
        src, dst = edge_index[0], edge_index[1]
        ev = edge_vec.detach().requires_grad_(True)
        with torch.enable_grad():
            h1, h2 = self._features(edge_index, ev, edge_mask, n_tot)
            e_node, q_raw = self._readouts(h1, h2)
            e_sr = e_node.sum()
            node_mask = torch.arange(n_tot, device=coord.device) < n_local.reshape(-1)[0]
            atom_e, dq_raw, f_dir, _av, vir9 = self.solver.solve(
                coord, q_raw.detach(), box=box, node_mask=node_mask
            )
            fused = e_sr + (dq_raw.detach().to(q_raw.dtype) * q_raw).sum()
            (g_edge,) = torch.autograd.grad(fused, (ev,))

        f_sr_resp = torch.zeros_like(coord).index_add(0, src, g_edge).index_add(0, dst, -g_edge)
        w_sr_resp = -(g_edge.transpose(0, 1) @ edge_vec)
        w_tot = 0.5 * (w_sr_resp + w_sr_resp.transpose(0, 1)) + vir9_to_3x3(vir9[0])
        return {
            "energy": (e_sr.detach() + atom_e.sum()).reshape(1),
            "force": f_sr_resp + f_dir,
            "virial": w_tot.reshape(1, 9),
        }

    def _graph_inputs(self, n_node: int = 8):
        N = int(n_node)
        E = max(1, (3 * N) // 2)
        atype = torch.zeros(N, dtype=torch.int64)
        n_node_t = torch.tensor([N], dtype=torch.int64)
        n_local_t = torch.tensor([N], dtype=torch.int64)
        src = torch.arange(E) % N
        dst = (src + 1) % N
        edge_index = torch.stack([src, dst]).to(torch.int64)
        coord, box = make_coord_box_samples(N, self.box_length, dtype=torch.float64)
        coord = coord.reshape(-1, 3)
        cell = box.reshape(3, 3)
        raw_d = coord[dst] - coord[src]
        unit_shifts = -torch.round(raw_d @ torch.linalg.inv(cell))
        edge_vec = (raw_d + unit_shifts @ cell).contiguous()
        edge_mask = torch.ones(E, dtype=torch.float64)
        dest_order = torch.argsort(dst)
        dest_row = torch.searchsorted(dst[dest_order], torch.arange(N + 1))
        src_order = torch.argsort(src)
        src_row = torch.searchsorted(src[src_order], torch.arange(N + 1))
        return (
            atype, n_node_t, n_local_t, edge_index, edge_vec, edge_mask,
            dest_order.to(torch.int64), dest_row.to(torch.int64),
            src_order.to(torch.int64), src_row.to(torch.int64),
            coord, box,
        ), unit_shifts

    def trace_full_lr(self, *inputs, tracing_mode: str = "symbolic"):
        return trace_with_make_fx(_FullLR(self), inputs, tracing_mode=tracing_mode)


class _FullLR(nn.Module):
    def __init__(self, model: SymmetrixMACEStandIn) -> None:
        super().__init__()
        self.model = model

    def forward(self, *args):
        return self.model.full_lr(*args)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile", action="store_true", help="Also run AOTI .pt2 compilation")
    args = parser.parse_args()

    kernel = SOGKernel.from_rcut(6.0, trainable=False)
    model = SymmetrixMACEStandIn(kernel)
    inputs, unit_shifts = model._graph_inputs(n_node=8)
    edge_index, edge_vec, edge_mask, coord, box = inputs[3], inputs[4], inputs[5], inputs[10], inputs[11]

    # 1. Exact equivalence between shifted-alchemical route and native 1F+1B route
    out_1f1b = model.full_lr(*inputs)
    out_shift = model.evaluate_shifted_alchemical_route(edge_index, edge_vec, edge_mask, coord, box)
    for k in FULL_LR_OUTPUT_KEYS:
        assert torch.allclose(out_1f1b[k], out_shift[k], atol=1e-11, rtol=0)
    print(
        f"[ok] shifted-alchemical <-> native 1F+1B parity: "
        f"dE={abs(out_1f1b['energy'].item() - out_shift['energy'].item()):.2e} eV, "
        f"dF={(out_1f1b['force'] - out_shift['force']).abs().max().item():.2e} eV/A, "
        f"dW={(out_1f1b['virial'] - out_shift['virial']).abs().max().item():.2e} eV"
    )

    # 2. Central 3x3 symmetric-strain virial FD check
    eps_h = 1e-6
    cell0 = box.reshape(3, 3)
    w_fd = torch.zeros(3, 3, dtype=torch.float64)
    for a in range(3):
        for b in range(3):
            def _eval(delta: float) -> float:
                E_m = torch.zeros(3, 3, dtype=torch.float64)
                E_m[a, b] = 0.5 * delta
                E_m[b, a] += 0.5 * delta
                I_E = torch.eye(3, dtype=torch.float64) + E_m
                c_p, h_p = coord @ I_E, cell0 @ I_E
                ev_p = c_p[edge_index[1]] - c_p[edge_index[0]] + unit_shifts @ h_p
                return float(model.full_lr(*inputs[:4], ev_p, *inputs[5:10], c_p, h_p.reshape(1, 9))["energy"].item())
            w_fd[a, b] = -(_eval(eps_h) - _eval(-eps_h)) / (2.0 * eps_h)
    fd_err = (w_fd - out_1f1b["virial"].reshape(3, 3)).abs().max().item()
    assert fd_err < 1e-7
    print(f"[ok] 3x3 symmetric-strain virial FD max_err={fd_err:.2e} eV")

    # 3. Trace & export
    traced = model.trace_full_lr(*inputs)
    keys = output_keys_of(traced, inputs)
    validate_output_keys({k: None for k in keys}, FULL_LR_OUTPUT_KEYS, what="symmetrix_full_lr")
    exported = export_program(traced, inputs)
    print(f"[ok] traced & exported full_lr with keys={keys}, E={out_1f1b['energy'].item():.6f} eV")

    if args.compile:
        problems = check_toolchain()
        if problems:
            raise SystemExit("; ".join(problems))
        with tempfile.TemporaryDirectory() as tmp:
            pt2 = pathlib.Path(tmp) / "symmetrix_sog_full_lr.pt2"
            payload = compile_artifact(exported, pt2, cuda=False)
            meta = build_metadata({"full_lr": FULL_LR_OUTPUT_KEYS})
            install_artifacts(pt2, {"full_lr": payload}, metadata=meta)
            fn = load_package(pt2)
            with torch.no_grad():
                loaded = fn(*inputs)
            if isinstance(loaded, dict):
                for k in FULL_LR_OUTPUT_KEYS:
                    assert torch.allclose(loaded[k], out_1f1b[k], atol=1e-8, rtol=0)
            print(f"[ok] AOTI compiled, packaged ({len(payload)} bytes), and verified")


if __name__ == "__main__":
    main()
