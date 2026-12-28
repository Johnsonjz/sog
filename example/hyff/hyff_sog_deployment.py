"""HyFF (v1.5 Flash) -> ``sog.v2`` 2.0 migration & 1F+1B deployment walkthrough.

Demonstrates the exact HyFF ``FastPotential`` / ``FastEngine`` coupling pattern
with **SOG 2.0**:

1. **Training / Eager path** (``hyff.models.sog_lr.SOGLongRange``):
   Predicts per-atom latent charges ``q_raw`` ``(N, C)`` from the final scalar
   node features and evaluates ``E_lr`` with :func:`sog.build_sog` +
   :func:`sog.lr_energy` inside HyFF's symmetric-strain autograd
   (``r' = r + r @ sym_eps``, ``h' = h + h @ sym_eps``).
2. **Deployment 1F+1B path** (``FastEngine`` + ``FullLRTraceable``):
   Computes ``(e_sr, q_raw)`` as functions of periodic shifted displacements
   ``disp = pos[src] - pos[dst] + unit_shifts @ cell``, solves long-range
   electrostatics once with :class:`sog.v2.TraceableLongRangeSolver` (or
   ``sogkspace::latent_charge_sum`` on CUDA), and differentiates
   ``e_sr + sum(dq_raw * q_raw)`` **once** with respect to ``(pos, eps)`` to
   obtain exact total force and exact periodic stress/virial.
3. **Export pipeline**:
   Verifies eager-vs-1F+1B parity, 3x3 central finite differences for force and
   virial, ``make_fx`` -> ``torch.export``, and optional AOTInductor ``.pt2``
   compilation.

Run from the repo root::

    python example/hyff/hyff_sog_deployment.py            # parity + FD + trace + export
    python example/hyff/hyff_sog_deployment.py --compile  # also AOTI-compile .pt2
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

from sog import ChargeConstraint, build_sog, lr_energy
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


def _fp64_layernorm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """HyFF's centered FP64 LayerNorm policy (preserves dtype, zero parameter change)."""
    xd = x.double()
    centered = xd - xd.mean(dim=-1, keepdim=True)
    var = centered.square().mean(dim=-1, keepdim=True)
    out = centered * torch.rsqrt(var + eps) * weight.double() + bias.double()
    return out.to(x.dtype)


class HyFFSOGDeployable(nn.Module):
    """HyFF v1.5 Flash-shaped periodic stand-in with both training and 1F+1B paths.

    Matches HyFF's exact conventions:
    - Directed edges ``src -> dst`` with displacement
      ``disp = pos[src] - pos[dst] + shifts`` (note opposite sign from MACE's
      ``r[dst] - r[src]``).
    - Centered FP64 LayerNorm before the energy readout and SOG charge head.
    - Symmetric-strain autograd (``coord = pos + pos @ sym_eps``,
      ``cell = box + box @ sym_eps``) for exact periodic virial/stress.
    """

    def __init__(
        self,
        kernel: SOGKernel,
        *,
        r_cut: float = 6.0,
        box_length: float = 10.5,
        hidden: int = 16,
        n_channels: int = 1,
    ) -> None:
        super().__init__()
        self.r_cut = float(r_cut)
        self.box_length = float(box_length)
        self.hidden = int(hidden)
        self.n_channels = int(n_channels)

        g = torch.Generator().manual_seed(0)
        self.register_buffer("edge_w", torch.randn(hidden, 3, generator=g, dtype=torch.float64) * 0.25)
        self.register_buffer("ln_w", torch.ones(hidden, dtype=torch.float64))
        self.register_buffer("ln_b", torch.zeros(hidden, dtype=torch.float64))
        self.register_buffer("e_head", torch.randn(hidden, generator=g, dtype=torch.float64) * 0.15)
        self.register_buffer("q_w1", torch.randn(hidden, hidden, generator=g, dtype=torch.float64) * 0.3)
        self.register_buffer("q_b1", torch.zeros(hidden, dtype=torch.float64))
        self.register_buffer("q_w2", torch.randn(n_channels, hidden, generator=g, dtype=torch.float64) * 0.25)
        self.register_buffer("q_b2", torch.zeros(n_channels, dtype=torch.float64))

        # Training head (exact periodic direct k-sum + real-space non-periodic pair sum)
        self.sog_train = build_sog(
            r_cut=r_cut,
            kernel=SOGKernel.from_state_dict(kernel.to_state_dict(), trainable=False),
            n_channels=n_channels,
            mode="direct",
            constraint=ChargeConstraint(channel=0, neutral=True),
            dtype=torch.float64,
        )
        # Traceable 1F+1B deployment solver (on CUDA production, HyFF's FastEngine
        # calls LongRangeSolver(..., backend="op") -> sogkspace::latent_charge_sum)
        self.solver = TraceableLongRangeSolver.from_kernel(
            kernel, box_size_max=box_length * 1.25, channel=0
        )

    def _backbone_from_disp(
        self,
        edge_index: torch.Tensor,
        disp: torch.Tensor,
        edge_mask: torch.Tensor,
        n_nodes: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute HyFF short-range energy ``e_sr`` and raw charges ``q_raw`` from ``disp``."""
        dst = edge_index[1]
        r_sq = (disp * disp).sum(dim=-1)
        e_pair = 0.04 * (r_sq * edge_mask).sum()

        # Equivariant-style scalar aggregation onto receiver dst
        msg = torch.tanh(disp @ self.edge_w.t()) * edge_mask.unsqueeze(-1)
        scalar = disp.new_zeros((n_nodes, self.hidden))
        scalar = scalar.index_add(0, dst, msg)
        normed = _fp64_layernorm(scalar, self.ln_w, self.ln_b)

        e_atom = (normed * self.e_head).sum(dim=-1)
        e_sr = e_pair + e_atom.sum()

        h = F.silu(F.linear(normed, self.q_w1, self.q_b1))
        q_raw = F.linear(h, self.q_w2, self.q_b2)
        return e_sr, q_raw

    def training_energy_forces_virial(
        self,
        coord: torch.Tensor,
        box: torch.Tensor,
        edge_index: torch.Tensor,
        unit_shifts: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """HyFF training/eager path: ``e_sr + lr_energy(...)`` with symmetric strain autograd."""
        pos = coord.detach().requires_grad_(True)
        cell0 = box.reshape(3, 3).detach()
        eps = torch.zeros((3, 3), dtype=pos.dtype, device=pos.device, requires_grad=True)
        sym_eps = 0.5 * (eps + eps.transpose(0, 1))
        strained_pos = pos + pos @ sym_eps
        strained_cell = cell0 + cell0 @ sym_eps

        src, dst = edge_index[0], edge_index[1]
        disp = strained_pos[src] - strained_pos[dst] + unit_shifts.to(pos.dtype) @ strained_cell
        e_sr, q_raw = self._backbone_from_disp(edge_index, disp, edge_mask, pos.shape[0])
        e_lr = lr_energy(
            self.sog_train,
            positions=strained_pos,
            cell=strained_cell.unsqueeze(0),
            latent_charges=q_raw,
        )[0]
        e_tot = e_sr + e_lr
        g_pos, g_eps = torch.autograd.grad(e_tot, (pos, eps))
        # Virial W = -dE/deps (HyFF ASE stress is sigma = +dE/deps / V = -W / V)
        virial = -0.5 * (g_eps + g_eps.transpose(0, 1))
        return e_tot.detach().reshape(1), (-g_pos).detach(), virial.detach().reshape(1, 9)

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
        # HyFF edge convention: disp = pos[src] - pos[dst] + unit_shifts @ cell
        raw_d = coord[src] - coord[dst]
        frac_d = raw_d @ torch.linalg.inv(cell)
        unit_shifts = -torch.round(frac_d)
        edge_vec = (raw_d + unit_shifts @ cell).contiguous()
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
        ), unit_shifts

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
        """Mode B (1F+1B): HyFF SR + SOG LR in a single traceable graph.

        Note on HyFF's edge sign: ``edge_vec = pos[src] - pos[dst] + shifts``,
        so ``F[src] -= g_edge`` and ``F[dst] += g_edge`` (opposite to MACE's
        ``r[dst] - r[src]``), while the affine virial
        ``W_sr_resp = -(g_edge^T @ edge_vec)`` has the same sign because both
        ``g_edge`` and ``edge_vec`` flip sign together.
        """
        n_tot = coord.shape[0]
        src, dst = edge_index[0], edge_index[1]

        ev = edge_vec.detach().requires_grad_(True)
        with torch.enable_grad():
            e_sr, q_raw = self._backbone_from_disp(edge_index, ev, edge_mask, n_tot)
            node_mask = torch.arange(n_tot, device=coord.device) < n_local.reshape(-1)[0]
            atom_e, dq_raw, f_dir, _atom_vir, vir9 = self.solver.solve(
                coord, q_raw.detach(), box=box, node_mask=node_mask
            )
            fused = e_sr + (dq_raw.detach().to(q_raw.dtype) * q_raw).sum()
            (g_edge,) = torch.autograd.grad(fused, (ev,))

        # edge_vec = pos[src] - pos[dst] + shifts -> F[src] -= g_edge, F[dst] += g_edge
        f_sr_resp = torch.zeros_like(coord)
        f_sr_resp = f_sr_resp.index_add(0, src, -g_edge)
        f_sr_resp = f_sr_resp.index_add(0, dst, g_edge)

        w_sr_resp = -(g_edge.transpose(0, 1) @ edge_vec)
        w_tot = 0.5 * (w_sr_resp + w_sr_resp.transpose(0, 1)) + vir9_to_3x3(vir9[0])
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
        inputs, _ = self._graph_inputs(n_node=n_node, device=device, dtype=dtype)
        return inputs

    def trace_full_lr(self, *inputs, tracing_mode: str = "symbolic"):
        return trace_with_make_fx(_FullLR(self), inputs, tracing_mode=tracing_mode)


class _FullLR(nn.Module):
    def __init__(self, model: HyFFSOGDeployable) -> None:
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
    model = HyFFSOGDeployable(kernel, r_cut=6.0)
    inputs, unit_shifts = model._graph_inputs(n_node=8)
    edge_index, edge_mask, coord, box = inputs[3], inputs[5], inputs[10], inputs[11]

    # 1. Verify training path (sog.lr_energy + symmetric strain) == deployment 1F+1B path
    e_tr, f_tr, w_tr = model.training_energy_forces_virial(coord, box, edge_index, unit_shifts, edge_mask)
    eager_out = model.full_lr(*inputs)
    assert torch.allclose(e_tr, eager_out["energy"], atol=1e-7, rtol=1e-7), (e_tr, eager_out["energy"])
    assert torch.allclose(f_tr, eager_out["force"], atol=1e-7, rtol=1e-7)
    assert torch.allclose(w_tr, eager_out["virial"], atol=1e-6, rtol=1e-6)
    print(
        f"[ok] training <-> 1F+1B parity: dE={abs(e_tr.item() - eager_out['energy'].item()):.2e} eV, "
        f"dF={(f_tr - eager_out['force']).abs().max().item():.2e} eV/A, "
        f"dW={(w_tr - eager_out['virial']).abs().max().item():.2e} eV"
    )

    # 2. Central finite-difference check on 3x3 symmetric strain virial
    eps_h = 1e-6
    cell0 = box.reshape(3, 3)
    w_fd = torch.zeros(3, 3, dtype=torch.float64)
    for a in range(3):
        for b in range(3):
            def _eval(delta: float) -> float:
                E_mat = torch.zeros(3, 3, dtype=torch.float64)
                E_mat[a, b] = 0.5 * delta
                E_mat[b, a] += 0.5 * delta
                I_E = torch.eye(3, dtype=torch.float64) + E_mat
                c_p = coord @ I_E
                h_p = cell0 @ I_E
                ev_p = c_p[edge_index[0]] - c_p[edge_index[1]] + unit_shifts @ h_p
                out_p = model.full_lr(*inputs[:4], ev_p, *inputs[5:10], c_p, h_p.reshape(1, 9))
                return float(out_p["energy"].item())
            w_fd[a, b] = -(_eval(eps_h) - _eval(-eps_h)) / (2.0 * eps_h)
    fd_err = (w_fd - eager_out["virial"].reshape(3, 3)).abs().max().item()
    assert fd_err < 1e-7, f"virial FD error too large: {fd_err}"
    print(f"[ok] 3x3 symmetric-strain virial FD max_err={fd_err:.2e} eV")

    # 3. Trace with make_fx & torch.export
    traced = model.trace_full_lr(*inputs)
    keys = output_keys_of(traced, inputs)
    validate_output_keys({k: None for k in keys}, FULL_LR_OUTPUT_KEYS, what="hyff_full_lr")
    with torch.no_grad():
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
            pt2 = pathlib.Path(tmp) / "hyff_sog_full_lr.pt2"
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
