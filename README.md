# SOG 2.0

SOG is a lightweight, framework-agnostic **long-range electrostatics** library
for machine-learning interatomic potentials (MLIPs), aligned with
`deepmd-kit-sog` (`main @ b51a23fd`).

A host MLIP predicts per-atom latent charges $q_i \in \mathbb{R}^C$; a
real-space pair kernel (`SOGKernel` or `LESKernel`) evaluates exact long-range
interactions for both **non-periodic** (direct pair sum) and **periodic**
(direct $k$-sum / smooth PME / CubeS₂ / QuadS FFT) systems.  At deployment, a
single PyTorch custom op `sogkspace::latent_charge_sum` runs inside the
exported graph (1F+1B) with full support for orthorhombic & triclinic cells,
`ad` / `ik` forces, variable-cell NPT 100% CUDA Graph Replay, and multi-rank
MPI/NCCL z-slab FFTs.

> **Branches:** `main` (and `2.0.0`) holds the clean 2.0 codebase with
> real-space kernel semantics and the unified `sogkspace::latent_charge_sum` op.
> Legacy 1.x APIs and the standalone Mode-A LAMMPS plugin (`kspace_style sog` +
> `fix sog/response`) are preserved (bug-fixed) on branch `1.0.0`.

## Quick start

### Training (PyTorch autograd)

```python
import torch
from sog import SOGKernel, Sog, build_sog, lr_energy, ChargeConstraint

sog = build_sog(
    r_cut=6.0,
    n_channels=1,
    mode="direct",                              # exact k-sum (periodic) + exact pair sum (non-periodic)
    constraint=ChargeConstraint(channel=0, neutral=True),
)

r = torch.rand(16, 3, dtype=torch.float64, requires_grad=True) * 12.0
q = torch.randn(16, 1, dtype=torch.float64, requires_grad=True)
cell = torch.eye(3, dtype=torch.float64).unsqueeze(0) * 12.0  # or None for non-periodic

e_lr = lr_energy(sog, positions=r, cell=cell, latent_charges=q)
total_energy = e_sr + e_lr                      # single autograd graph -> conservative forces & virial
```

### Deployment (Mode B — single-graph 1F+1B with `sog.v2`)

```python
import torch
from sog.v2 import SOGKernel, LongRangeSolver, SolverSettings

kernel = SOGKernel.from_rcut(6.0, trainable=False)
solver = LongRangeSolver(
    kernel,
    settings=SolverSettings(
        mesh_backend="midtown",                 # "midtown" (CubeS2), "quads", or "bspline"
        force_mode="ad",                        # "ad" (exact mesh grad) or "ik" (Fourier diff)
        order=6,
        accuracy=1e-4,
    ),
    backend="auto",                             # CUDA op when built, pure-PyTorch reference fallback
)

sol = solver.solve(coord, q_raw.detach(), box=box)  # box=None -> non-periodic direct_sum
seed = solver.fused_seed(sol, q_raw)                # sum(charge_gradient * q_raw), constraint VJP included
# Differentiate (e_sr + seed) once -> F_sr + F_resp; add sol.force and sol.virial.
```

## Port SOG into your MLIP (for agents)

SOG 2.0 touches **three coupling points**:

| # | Coupling | SOG 2.0 interface | Direction |
|---|---|---|---|
| 1 | Pair kernel (`amplitude`, `log_width`) | `sog.v2.SOGKernel` / `LESKernel` | framework ↔ SOG |
| 2 | Per-atom latent charges `q` (`(N, C)`) | `LatentChargeProvider` | framework → SOG |
| 3 | Conservative force & virial | Training: autograd on `E_sr + E_lr`<br>Deploy: `LongRangeSolver.fused_seed(sol, q_raw)` | SOG → framework |

See [`AGENTS.md`](AGENTS.md), [`docs/`](docs/README.md), and the runnable
migration walkthroughs in [`example/mace/`](example/mace/),
[`example/hyff/`](example/hyff/), and [`example/symmetrix_xl/`](example/symmetrix_xl/).

## Build the CUDA custom op (`libsog_kspace_op.so`)

```bash
cmake -S op -B op/build \
  -DTORCH_DIR=$(python3 -c "import torch; print(torch.utils.cmake_prefix_path)")/Torch \
  -DSOG_WITH_MPI=ON \
  -DCMAKE_CXX_COMPILER=$(command -v g++) \
  -DCMAKE_CUDA_HOST_COMPILER=$(command -v g++) \
  -DCMAKE_BUILD_TYPE=Release
cmake --build op/build -j
```

Set `-DSOG_WITH_MPI=OFF` for a single-GPU build without MPI.  `sog.v2.kspace_op`
auto-discovers `op/build/libsog_kspace_op.so` (or `$SOG_KS_OP_LIB`).

## Repository layout

```
src/sog/
  __init__.py          Public 2.0 API
  sog.py               Sog training head (charge net + constraint + autograd F/virial + BEC)
  solver.py            Training solver (real-space pair sum, periodic direct k-sum, smooth PME)
  integration.py       build_sog, lr_energy, ChargeConstraint, validators
  module/              Atomwise MLP charge head + Born effective charge (BEC)
  v2/                  Isolated PyTorch 2.x deployment layer (never loads CUDA/op on import)
    kernel.py          Real-space SOGKernel & LESKernel (sole kernel definition)
    grid_rule.py       Single-source-of-truth mesh spacing laws
    kspace_op.py       sogkspace::latent_charge_sum loader + CPU reference + Meta fake
    external_kspace.py LongRangeSolver / SolverSettings + fused_seed / eager_efv
    exportable.py      Trace-safe pure-PyTorch periodic & non-periodic reference solver
    types.py           LatentChargeSolution + virial conversion helpers
    export/            FullLRTraceable ABI · make_fx/torch.export · AOTI .pt2 · metadata
op/                    Standalone CUDA/C++ op synced from deepmd-kit-sog
scripts/               sync_from_deepmd_sog.sh
docs/                  01–05 concise 2.0 specifications
example/mace/          Runnable MACE -> sog.v2 deployment walkthrough
example/hyff/          Runnable HyFF -> sog.v2 training/deployment/LAMMPS walkthrough
example/symmetrix_xl/  Runnable Symmetrix-XL (MACE Kokkos) -> sog.v2 walkthrough
test/                  Full pytest suite (CPU + CUDA op + NPT CUDA Graph + AOTI)
```

## Install & test

```bash
pip install -e .
pytest test/ -q
```
