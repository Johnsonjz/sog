"""Runnable DPA-4C (DeePMD-kit) -> SOG 2.0 migration & Mode B deployment walkthrough.

Demonstrates how a strictly local single-hop DPA-4C descriptor + energy fitting
network couples to SOG 2.0 (``sog`` training + ``sog.v2`` 1F+1B deployment):

1. Single-hop cutoff rule: ``SOGKernel.from_rcut(r_cut)`` uses the DPA-4C
   descriptor cutoff (e.g. ``r_cut = 5.0 A``), never scaled by message-passing
   depth.
2. Per-atom ``[64, 64]`` SiLU ``charge_net`` (matching ``deepmd-kit-sog``'s
   ``CHARGE_NET_NEURON = [64, 64]``) predicting scalar latent charges ``q_raw``
   from the shared local descriptor, coupled to ``sog.build_sog(..., mode="direct")``
   for exact periodic k-sum / non-periodic pair-sum training.
3. Single-graph 1F+1B Mode B deployment via ``sog.v2.LongRangeSolver``
   (``sogkspace::latent_charge_sum`` CUDA op or trace-safe reference),
   differentiating ``E_sr + LongRangeSolver.fused_seed(sol, q_raw)`` once w.r.t.
   periodic edge vectors ``edge_vec`` to recover exact conservative forces and
   full 3x3 affine virials (passing central finite differences).
4. ``FullLRTraceable`` export via ``make_fx`` / ``torch.export`` / AOTI ``.pt2``.

Usage
-----
    python3 example/dpa4c/dpa4c_sog_deployment.py            # parity + strain FD + trace
    python3 example/dpa4c/dpa4c_sog_deployment.py --compile  # + AOTI .pt2 package check
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from sog import ChargeConstraint, build_sog, lr_energy
from sog.v2 import (
    LongRangeSolver,
    SOGKernel,
    SolverSettings,
    TraceableLongRangeSolver,
    vir9_to_3x3,
)
from sog.v2.export import (
    FULL_LR_OUTPUT_KEYS,
    FullLRTraceable,
    build_metadata,
    check_toolchain,
    compile_artifact,
    export_program,
    install_artifacts,
    load_package,
    output_keys_of,
    trace_with_make_fx,
    validate_output_keys,
)


def build_periodic_edges(
    coord: torch.Tensor, cell: torch.Tensor, r_cut: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Minimal periodic neighbor list (src, dst, shifts) for standalone verification."""
    n = coord.shape[0]
    device, dtype = coord.device, coord.dtype
    src_l, dst_l, shift_l = [], [], []
    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            for iz in (-1, 0, 1):
                svec = ix * cell[0] + iy * cell[1] + iz * cell[2]
                diff = coord[None, :, :] - coord[:, None, :] + svec[None, None, :]
                dist2 = (diff * diff).sum(dim=-1)
                mask = dist2 < (r_cut * r_cut)
                if ix == 0 and iy == 0 and iz == 0:
                    mask.fill_diagonal_(False)
                ii, jj = torch.nonzero(mask, as_tuple=True)
                if ii.numel():
                    src_l.append(ii)
                    dst_l.append(jj)
                    shift_l.append(svec.expand(ii.numel(), 3))
    return (
        torch.cat(src_l, dim=0),
        torch.cat(dst_l, dim=0),
        torch.cat(shift_l, dim=0).to(dtype=dtype, device=device),
    )


class ToyDPA4CSOG(nn.Module):
    """Minimal strictly-local DPA-4C-style backbone + [64, 64] charge_net + SOG 2.0."""

    def __init__(
        self,
        *,
        r_cut: float = 5.0,
        d_desc: int = 32,
        charge_hidden: tuple[int, ...] = (64, 64),
        n_channels: int = 1,
        seed: int = 7,
    ) -> None:
        super().__init__()
        self.r_cut = float(r_cut)
        self.d_desc = int(d_desc)
        self.n_channels = int(n_channels)

        torch.manual_seed(seed)
        self.radial_w = nn.Parameter(torch.randn(d_desc, 4, dtype=torch.float64) * 0.25)
        self.fitting_net = nn.Sequential(
            nn.Linear(d_desc, 64, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(64, 64, dtype=torch.float64),
            nn.SiLU(),
            nn.Linear(64, 1, dtype=torch.float64),
        )
        # Canonical [64, 64] SiLU latent-charge head (aligned with deepmd-kit-sog)
        q_layers: list[nn.Module] = []
        in_d = d_desc
        for h in charge_hidden:
            q_layers.append(nn.Linear(in_d, h, dtype=torch.float64))
            q_layers.append(nn.SiLU())
            in_d = h
        q_layers.append(nn.Linear(in_d, n_channels, dtype=torch.float64))
        self.charge_net = nn.Sequential(*q_layers)

        self.sog = build_sog(
            r_cut=self.r_cut,
            n_channels=self.n_channels,
            mode="direct",
            constraint=ChargeConstraint(channel=0, neutral=True),
            dtype=torch.float64,
        )

    def _descriptor(self, edge_vec: torch.Tensor, dst: torch.Tensor, n_atoms: int) -> torch.Tensor:
        r = torch.sqrt((edge_vec * edge_vec).sum(dim=-1) + 1e-12)
        u = (r / self.r_cut).clamp(max=1.0)
        env = ((1.0 - u) ** 3) * (1.0 + 3.0 * u + 6.0 * u * u)
        feat = torch.stack(
            [env, env * torch.cos(r), env * torch.sin(r), env * (r / self.r_cut)], dim=-1
        )
        msg = F.silu(feat @ self.radial_w.T)
        desc = edge_vec.new_zeros((n_atoms, self.d_desc))
        desc.index_add_(0, dst, msg)
        return desc

    def sr_and_charges(
        self, edge_vec: torch.Tensor, dst: torch.Tensor, n_atoms: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        desc = self._descriptor(edge_vec, dst, n_atoms)
        e_sr = self.fitting_net(desc).sum()
        q_raw = self.charge_net(desc) * 0.1
        return e_sr, q_raw

    def forward_training(
        self,
        coord: torch.Tensor,
        cell: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        shifts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Training forward: single autograd graph over E_sr + E_lr."""
        eps = torch.zeros((3, 3), dtype=coord.dtype, device=coord.device, requires_grad=True)
        sym = 0.5 * (eps + eps.T)
        r_s = coord + coord @ sym
        cell_s = cell + cell @ sym
        shifts_s = shifts + shifts @ sym
        edge_vec = r_s[dst] - r_s[src] + shifts_s

        e_sr, q_raw = self.sr_and_charges(edge_vec, dst, coord.shape[0])
        e_lr = lr_energy(
            self.sog, positions=r_s, cell=cell_s.unsqueeze(0), latent_charges=q_raw
        ).sum()
        e_tot = e_sr + e_lr
        g_r, g_eps = torch.autograd.grad(e_tot, (coord, eps))
        return e_tot.detach(), (-g_r).detach(), (-g_eps).detach()


class DPA4CSOGDeployable(nn.Module, FullLRTraceable):
    """Single-graph 1F+1B deployable wrapper implementing ``FullLRTraceable``."""

    def __init__(self, model: ToyDPA4CSOG, *, use_cuda_op: bool = False) -> None:
        super().__init__()
        self.model = model
        kernel = SOGKernel(
            amplitude=model.sog.kernel.amplitude.detach().clone(),
            width=model.sog.kernel.widths().detach().clone(),
            trainable=False,
            dtype=torch.float64,
        )
        self.settings = SolverSettings(
            mesh_backend="midtown",
            force_mode="ad",
            order=6,
            accuracy=1e-6,
            channel=0,
        )
        self.solver = (
            LongRangeSolver(kernel, settings=self.settings, backend="op")
            if use_cuda_op
            else TraceableLongRangeSolver(
                kernel,
                kspace_tolerance=1e-8,
                channel=0,
            )
        )
        self._use_cuda_op = bool(use_cuda_op)

    def full_lr(
        self,
        coord: torch.Tensor,
        box: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        shifts: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        n_atoms = coord.shape[0]
        edge_vec = (coord[dst] - coord[src] + shifts).detach().requires_grad_(True)
        e_sr, q_raw = self.model.sr_and_charges(edge_vec, dst, n_atoms)

        if self._use_cuda_op:
            sol = self.solver.solve(coord.detach(), q_raw.detach(), box=box)
            seed = LongRangeSolver.fused_seed(sol, q_raw)
            e_lr = sol.energy().sum()
            f_dir = sol.force
            w_lr = vir9_to_3x3(sol.virial[0])
        else:
            node_mask = torch.ones(n_atoms, dtype=torch.bool, device=coord.device)
            atom_e, dq_raw, f_dir, _av, vir9 = self.solver.solve(
                coord.detach(), q_raw.detach(), box=box, node_mask=node_mask
            )
            seed = (dq_raw.detach().to(q_raw.dtype) * q_raw).sum()
            e_lr = atom_e.sum()
            w_lr = vir9_to_3x3(vir9[0])

        (g_edge,) = torch.autograd.grad(e_sr + seed, (edge_vec,))
        f_sr_resp = coord.new_zeros((n_atoms, 3))
        f_sr_resp.index_add_(0, dst, -g_edge)
        f_sr_resp.index_add_(0, src, g_edge)

        e_tot = (e_sr.detach() + e_lr).reshape(1)
        f_tot = f_sr_resp + f_dir
        # Affine virial W = -dE/deps = -(g_edge^T @ edge_vec) + W_lr
        w_sr = -(g_edge.T @ edge_vec.detach())
        w_tot = (0.5 * (w_sr + w_sr.T) + w_lr).reshape(1, 9)
        return {"energy": e_tot, "force": f_tot, "virial": w_tot}

    forward = full_lr

    def trace_full_lr(self, *inputs, tracing_mode: str = "symbolic"):
        return trace_with_make_fx(self, inputs, tracing_mode=tracing_mode)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile", action="store_true", help="Also verify AOTI .pt2 export")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(11)
    cell = torch.tensor(
        [[11.2, 0.3, 0.0], [0.2, 11.4, -0.2], [0.0, 0.1, 11.6]],
        dtype=torch.float64,
        device=device,
    )
    n_atoms = 24
    coord = (torch.rand(n_atoms, 3, dtype=torch.float64, device=device) @ cell).requires_grad_(True)
    src, dst, shifts = build_periodic_edges(coord.detach(), cell, r_cut=5.0)
    box = cell.reshape(1, 9).detach()
    if device.type == "cuda":
        box = box.cpu().pin_memory()

    model = ToyDPA4CSOG(r_cut=5.0, charge_hidden=(64, 64)).to(device)
    e_tr, f_tr, w_tr = model.forward_training(coord, cell, src, dst, shifts)

    dep = DPA4CSOGDeployable(model, use_cuda_op=(device.type == "cuda")).to(device)
    out = dep(coord.detach(), box, src, dst, shifts)

    dE = float((out["energy"].reshape(()) - e_tr).abs().item())
    dF = float((out["force"] - f_tr).abs().max().item())
    dW = float((out["virial"].reshape(3, 3) - w_tr).abs().max().item())
    print(f"[ok] DPA4C training <-> 1F+1B deploy parity ({device}): dE={dE:.2e} eV, dF={dF:.2e} eV/A, dW={dW:.2e} eV")
    assert dE < 1e-4 and dF < 1e-3 and dW < 5e-3

    # 3x3 symmetric-strain finite-difference virial verification
    dep_ref = DPA4CSOGDeployable(model, use_cuda_op=False).to(device)
    out_ref = dep_ref(coord.detach(), cell.reshape(1, 9), src, dst, shifts)
    eps_h = 1e-6
    w_fd = torch.zeros((3, 3), dtype=torch.float64, device=device)
    for a in range(3):
        for b in range(a, 3):
            d = torch.zeros((3, 3), dtype=torch.float64, device=device)
            d[a, b] = 0.5 * eps_h
            d[b, a] += 0.5 * eps_h
            ep = dep_ref(coord.detach() + coord.detach() @ d, (cell + cell @ d).reshape(1, 9), src, dst, shifts + shifts @ d)["energy"].reshape(())
            em = dep_ref(coord.detach() - coord.detach() @ d, (cell - cell @ d).reshape(1, 9), src, dst, shifts - shifts @ d)["energy"].reshape(())
            val = -(ep - em) / (2.0 * eps_h)
            w_fd[a, b] = val
            w_fd[b, a] = val
    w_err = float((out_ref["virial"].reshape(3, 3) - w_fd).abs().max().item())
    print(f"[ok] 3x3 symmetric-strain virial FD max_err={w_err:.2e} eV")
    assert w_err < 1e-6

    # make_fx + torch.export (+ optional AOTI)
    sample = (coord.detach(), cell.reshape(1, 9), src, dst, shifts)
    traced = dep_ref.trace_full_lr(*sample)
    keys = output_keys_of(traced, sample)
    validate_output_keys({k: None for k in keys}, FULL_LR_OUTPUT_KEYS, what="dpa4c_full_lr")
    ep = export_program(traced, sample)
    print(f"[ok] traced & exported full_lr with keys={keys}, E={float(out_ref['energy'].item()):.6f} eV")
    if args.compile:
        problems = check_toolchain()
        if problems:
            raise SystemExit("; ".join(problems))
        with tempfile.TemporaryDirectory() as td:
            pt2 = Path(td) / "dpa4c_sog.pt2"
            payload = compile_artifact(ep, pt2, cuda=False)
            meta = build_metadata({"full_lr": FULL_LR_OUTPUT_KEYS})
            install_artifacts(pt2, {"full_lr": payload}, metadata=meta)
            fn = load_package(pt2)
            with torch.no_grad():
                loaded = fn(*sample)
            if isinstance(loaded, dict):
                for k in FULL_LR_OUTPUT_KEYS:
                    assert torch.allclose(loaded[k], out_ref[k], atol=1e-8, rtol=0)
            print(f"[ok] AOTI compiled, packaged ({len(payload)} bytes), and verified")


if __name__ == "__main__":
    main()
