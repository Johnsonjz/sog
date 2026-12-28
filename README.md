# SOG 2.0

SOG is a lightweight, framework-agnostic **long-range electrostatics** library
for machine-learning interatomic potentials (MLIPs).

A host MLIP predicts per-atom latent charges $q_i \in \mathbb{R}^C$ (default
configurable `charge_net` hidden width `[64, 64]`, adaptable per host
architecture); a real-space pair kernel (`SOGKernel` or `LESKernel`) evaluates
exact long-range interactions for both **non-periodic** (direct pair sum) and
**periodic** (direct $k$-sum / smooth PME / CubeS₂ / QuadS FFT) systems. At
deployment, a single PyTorch custom op `sogkspace::latent_charge_sum` runs
inside the exported graph (1F+1B) with full support for orthorhombic & triclinic
cells, `ad` / `ik` forces, variable-cell NPT CUDA Graph Replay, and multi-rank
MPI/NCCL z-slab FFTs.

> **Branches:** `main` (and `2.0.0`) holds the clean 2.0 codebase with
> real-space kernel semantics and the unified `sogkspace::latent_charge_sum` op.
> Legacy 1.x APIs and the standalone Mode-A LAMMPS plugin (`kspace_style sog` +
> `fix sog/response`) are preserved (bug-fixed) on branch `1.0.0`.

## Ecosystem & Companion `**-sog` Repositories

We apply the SOG 2.0 workflow across four MLIP frameworks whose standard /
lightweight official releases lack general long-range electrostatics:

| Model Family | Base Architecture (Tier) | Official LR Status | Companion `**-sog` Repository | Walkthrough in `sog` |
| :--- | :--- | :--- | :--- | :--- |
| **DPA-4C** | `DPA4C-Plus` (~2.0M, largest lightweight local tier) | Pure short-range ($r_c = 5\text{ Å}$) | [`Johnsonjz/deepmd-kit-sog`](https://github.com/Johnsonjz/deepmd-kit-sog) | [`example/dpa4c/`](example/dpa4c/) |
| **HyFF** | `mat-flash` (2.97M, largest lightweight periodic tier) | Flash tier pure short-range *(Pro/Largo carry heavy 42–123 ms LR)* | [`Johnsonjz/hyff-sog`](https://github.com/Johnsonjz/hyff-sog) | [`example/hyff/`](example/hyff/) |
| **MACE** | `MACE-OMAT-0-medium` (9.06M, MH-0 medium tier) | Mainline foundation models pure short-range | [`Johnsonjz/mace-sog`](https://github.com/Johnsonjz/mace-sog) | [`example/mace/`](example/mace/) |
| **Symmetrix-XL** | Kokkos SM90 runtime for `MACE-OMAT-0-medium` | `MACELES` is ASE-only (no LAMMPS, 1-Gaussian LES) | [`Johnsonjz/symmetrix-xl-sog`](https://github.com/Johnsonjz/symmetrix-xl-sog) | [`example/symmetrix_xl/`](example/symmetrix_xl/) |

> **Shared Weights (`mace-sog` ↔ `symmetrix-xl-sog`):** Because Symmetrix-XL
> accelerates standard two-layer MH-0 MACE checkpoints directly, we train **only
> one** converged `MACE-OMAT-0-medium + SOG 2.0` model per dataset (using MACE's
> native `LinearReadoutBlock` + `NonLinearReadoutBlock(64x0e)` readout) and
> share the identical weights between `mace-sog` (PyTorch / CUDA Graph / AOTI)
> and `symmetrix-xl-sog` (Kokkos SM90 `staged` + LAMMPS NVE/NPT).

## Converged Benchmark Results (Base vs `**-sog`)

All models are evaluated on identical held-out test splits matching `dpa4c-sog`:
- **H2O-SCAN0** (51 systems, 192 atoms/frame: 5,936 train / 697 val / 716 test):
  **energy + forces only** (virials in H2O-SCAN0 are invalid and excluded).
- **LGPS-PBE** ($\text{Li}_{10}\text{GeP}_2\text{S}_{12}$, 50 & 400 atoms: 5,241
  train / 654 val / 654 test) and **LGPS-PBEsol** (2,265 train / 285 val / 285
  test): energy + forces + masked virial/stress.

### 1. Held-out Test Accuracy

| Dataset | Model Family | Base SR `E MAE / RMSE` (meV/at) | `**-sog` `E MAE / RMSE` (meV/at) | Base SR `F MAE / RMSE` (meV/Å) | `**-sog` `F MAE / RMSE` (meV/Å) | `S MAE` (GPa) or `V RMSE` (meV/at): SR → SOG |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **H2O-SCAN0** *(E+F)* | **DPA-4C** (`DPA4C-Plus`, 200k) | — / 0.402 | **0.247 / 0.306** *(val `[64,64]`)* / **0.309** *(test)* | — / 64.0 | **32.66 / 51.43** *(val `[64,64]`)* / **54.8** *(test, -14.4%)* | — |
| **H2O-SCAN0** *(E+F)* | **HyFF** (`mat-flash`, 115 ep) | **0.171 / 0.215** | 0.186 / 0.234 | 27.03 / 44.83 | **26.78 / 44.64 (-0.9%)** | — |
| **H2O-SCAN0** *(E+F)* | **MACE & Symmetrix-XL** (`omat-0-med`, 20 ep) | **0.140 / 0.175** | 0.151 / 0.187 | 26.05 / 44.06 | **25.89 / 43.96 (-0.6%)** | — |
| **LGPS-PBE** *(654 test)* | **DPA-4C** (`DPA4C-Plus`, 200k) | 1.143 / 1.686 | **0.600 / 0.904 (-47.5% / -46.4%)** | 60.80 / 85.03 | **32.37 / 46.39 (-46.7% / -45.4%)** | `V RMSE`: 7.99 → **5.08 (-36.4%)** |
| **LGPS-PBE** *(654 test)* | **HyFF** (`mat-flash`, 115 ep) | 0.575 / 0.867 | **0.544 / 0.830 (-5.4% / -4.3%)** | 27.47 / 37.39 | **25.76 / 35.24 (-6.2% / -5.7%)** | `S MAE`: 0.0375 → **0.0350 (-6.8%)** *(V RMSE 6.10 → 5.68)* |
| **LGPS-PBE** *(654 test)* | **MACE & Symmetrix-XL** (`omat-0-med`, 20 ep) | 0.285 / 0.439 | **0.236 / 0.374 (-17.3% / -14.7%)** | 16.53 / 23.25 | **13.43 / 19.16 (-18.8% / -17.6%)** | `S MAE`: 0.0380 → **0.0351 (-7.6%)** *(400-at E RMSE -30.6%)* |
| **LGPS-PBEsol** *(285 test)* | **DPA-4C** (`DPA4C-Plus`, 200k) | 0.877 / 1.398 | **0.509 / 0.787 (-41.9% / -43.7%)** | 73.80 / 106.05 | **41.16 / 61.34 (-44.2% / -42.2%)** | `V RMSE`: 9.60 → **6.53 (-32.0%)** |
| **LGPS-PBEsol** *(285 test)* | **HyFF** (`mat-flash`, 135 ep) | 0.554 / 0.856 | **0.523 / 0.821 (-5.6% / -4.1%)** | 29.59 / 40.59 | **28.10 / 38.74 (-5.0% / -4.6%)** | `V RMSE`: 5.17 → **5.10 (-1.4%)** |
| **LGPS-PBEsol** *(285 test)* | **MACE & Symmetrix-XL** (`omat-0-med`, 20 ep) | 0.250 / 0.370 | **0.224 / 0.332 (-10.3% / -10.1%)** | 18.01 / 25.57 | **14.92 / 21.31 (-17.1% / -16.6%)** | `S MAE`: 0.0329 → **0.0324 (-1.7%)** |

### 2. Frozen MD Simulation Performance & Overhead (1× NVIDIA H20, `dt = 0.5 fs` H2O / `1.0 fs` LGPS)

| Model Family | System | Execution Path | Base SR (ms/step) | `**-sog` (ms/step) | `**-sog` Throughput | Overhead vs SR |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **DPA-4C** (`.pt2`) | H2O 192 / 1,536 | Kokkos LAMMPS NVE | 0.466 / 0.819 | 0.569 / 1.184 | 75.9 / 36.5 ns/d | +22.1% / +44.4% |
| **DPA-4C** (`.pt2`) | LGPS 400 / 3,200 | Kokkos LAMMPS NVE | 0.421 / 0.972 | 0.549 / 1.215 | 157.4 / 71.1 ns/d | +30.5% / +25.0% |
| **HyFF** (`mat-flash`) | H2O 192 / 1,536 | GPU `FastEngine` CUDA Graph NVE | 0.561 / 0.669 | 0.683 / 0.865 | 63.2 / 50.0 ns/d | +21.7% / +29.2% |
| **HyFF** (`mat-flash`) | H2O 192 / 1,536 | LAMMPS NVE (`virial yes`) | 1.068 / 1.408 | 1.296 / 1.588 | 33.3 / 27.2 ns/d | +21.3% / +12.8% |
| **HyFF** (`mat-flash`) | LGPS 400 / 3,200 | GPU `FastEngine` CUDA Graph NVE | 0.502 / 0.787 | 0.662 / 1.003 | 130.6 / 86.2 ns/d | +31.9% / +27.4% |
| **HyFF** (`mat-flash`) | LGPS 3,200 | LAMMPS NVE / NPT | 1.703 / 2.544 | 1.916 / 2.765 | 45.1 / 31.2 ns/d | +12.5% / +8.7% |
| **MACE** (`omat-0-med`) | H2O 192 / 1,536 | PyTorch GPU CUDA Graph 1F+1B | 19.34 / 139.50 | 19.26 / 139.11 | 2.24 / 0.31 ns/d | **< 1%** |
| **MACE** (`omat-0-med`) | LGPS 400 / 3,200 | PyTorch GPU CUDA Graph 1F+1B | 24.85 / 182.17 | 24.67 / 181.30 | 3.50 / 0.48 ns/d | **< 1%** |
| **Symmetrix-XL** *(shared)* | H2O 192 / 1,536 | FP32 `staged` (Route 1 / Route 2 floor) | 0.824 / 2.284 | 3.64 / 9.30 *(floor 1.07 / 2.52)* | 11.9 / 4.6 ns/d *(15× vs PT)* | floor **+29.3% / +10.2%** |
| **Symmetrix-XL** *(shared)* | LGPS 400 / 3,200 | FP32 `staged` (Route 1 / Route 2 floor) | 0.865 / 2.867 | 3.71 / 11.01 *(floor 1.14 / 3.13)* | 23.3 / 7.8 ns/d *(16.5× vs PT)* | floor **+31.3% / +9.3%** |
| **Symmetrix-XL** *(shared)* | LGPS 3,200 | LAMMPS NVE / NPT (Route 1) | 5.51 / 16.31 | 15.03 / 36.66 | 5.75 / 2.36 ns/d *(34.7× vs PT)* | — |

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
| 2 | Per-atom latent charges `q` (`(N, C)`) | `LatentChargeProvider` (default `[64, 64]`, adaptable) | framework → SOG |
| 3 | Conservative force & virial | Training: autograd on `E_sr + E_lr`<br>Deploy: `LongRangeSolver.fused_seed(sol, q_raw)` | SOG → framework |

See [`AGENTS.md`](AGENTS.md), [`docs/`](docs/README.md), and the runnable
migration walkthroughs in [`example/dpa4c/`](example/dpa4c/),
[`example/hyff/`](example/hyff/), [`example/mace/`](example/mace/), and
[`example/symmetrix_xl/`](example/symmetrix_xl/).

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

Set `-DSOG_WITH_MPI=OFF` for a single-GPU build without MPI. `sog.v2.kspace_op`
auto-discovers `op/build/libsog_kspace_op.so` (or `$SOG_KS_OP_LIB`).

## Repository layout

```
src/sog/
  __init__.py          Public 2.0 API
  sog.py               Sog training head (default [64, 64] charge net + constraint + autograd F/virial + BEC)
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
op/                    Standalone CUDA/C++ reciprocal & direct-sum op (libsog_kspace_op.so)
docs/                  01–05 concise 2.0 specifications
example/dpa4c/         Runnable DPA-4C -> sog.v2 deployment & AOTI walkthrough
example/hyff/          Runnable HyFF -> sog.v2 training/deployment/LAMMPS walkthrough
example/mace/          Runnable MACE -> sog.v2 deployment walkthrough
example/symmetrix_xl/  Runnable Symmetrix-XL (MACE Kokkos) -> sog.v2 walkthrough
test/                  Full pytest suite (CPU + CUDA op + NPT CUDA Graph + AOTI)
```

## Install & test

```bash
pip install -e .
pytest test/ -q
```

## References

If you use **SOG 2.0** or any of its companion `**-sog` ports in academic work,
please cite the SOG papers together with the respective host MLIP, dataset, and
simulation software:

```bibtex
@article{ji2025sognet,
  author  = {Ji, Yajie and Liang, Jiuyang and Xu, Zhenli},
  title   = {Machine-learning interatomic potentials for long-range systems},
  journal = {Phys. Rev. Lett.},
  volume  = {135},
  number  = {17},
  pages   = {178001},
  year    = {2025},
  doi     = {10.1103/ssp9-7s81},
}

@article{ji2026sognet,
  author  = {Ji, Yajie and Liang, Jiuyang and Xu, Zhenli},
  title   = {Accurate learning of long-range interatomic potentials by coupling
             {C}artesian atomic cluster expansion and sum-of-{G}aussians neural
             networks},
  journal = {J. Chem. Phys.},
  volume  = {164},
  number  = {2},
  pages   = {024109},
  year    = {2026},
  doi     = {10.1063/5.0303312},
}

@article{predescu2020midtown,
  author  = {Predescu, Cristian and Bergdorf, Michael and Shaw, David E.},
  title   = {Midtown splines: An optimal charge assignment for electrostatics
             calculations},
  journal = {J. Chem. Phys.},
  volume  = {153},
  number  = {22},
  pages   = {224117},
  year    = {2020},
  doi     = {10.1063/5.0021496},
}

@article{cheng2025les,
  author  = {Cheng, Bingqing},
  title   = {Latent {E}wald summation for machine learning of long-range
             interactions},
  journal = {npj Comput. Mater.},
  volume  = {11},
  pages   = {80},
  year    = {2025},
  doi     = {10.1038/s41524-025-01577-7},
}

@article{zeng2025deepmdv3,
  author  = {Zeng, Jinzhe and Zhang, Duo and Peng, Anyang and Zhang, Xiangyu and
             He, Sensen and Wang, Yan and Liu, Xinzijian and Bi, Hangrui and Li,
             Yifan and Cai, Chun and others},
  title   = {{DeePMD-kit v3}: A multiple-backend framework for machine learning
             potentials},
  journal = {J. Chem. Theory Comput.},
  volume  = {21},
  number  = {9},
  pages   = {4375--4385},
  year    = {2025},
  doi     = {10.1021/acs.jctc.5c00340},
}

@techreport{hyff2026,
  author      = {{Hyra Team}},
  title       = {{HyFF}: Atomic Foundation Models on the Speed--Accuracy Frontier},
  institution = {Tencent Hunyuan},
  year        = {2026},
  url         = {https://github.com/Tencent-Hunyuan/Hyra-results/tree/main/AI4Science/hyff},
}

@inproceedings{mace,
  author    = {Batatia, Ilyes and Kov\'acs, D\'avid P\'eter and Simm, Gregor N.
               C. and Ortner, Christoph and Cs\'anyi, G\'abor},
  title     = {{MACE}: Higher order equivariant message passing neural networks
               for fast and accurate force fields},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {35},
  pages     = {11423--11436},
  year      = {2022},
}

@misc{fu2026symmetrix_xl,
  author        = {Fu, L. and Feng, Z. and Li, Y. and Du, H. and He, X. and
                   Wu, J. and Bao, K. and Zhang, Y. and Deng, Z. and Lu, Z. and
                   Zhu, B.},
  title         = {Train for Accuracy, Execute at Scale: Architecture-Preserving
                   Inference for Equivariant Atomistic Foundation Models},
  year          = {2026},
  eprint        = {2610.01036},
  archivePrefix = {arXiv},
  url           = {https://github.com/bonan-group/symmetrix-xl},
}

@article{zhang2021scan0,
  author  = {Zhang, Chunyi and Tang, Fujie and Chen, Mohan and Xu, Jianhang and
             Zhang, Linfeng and Qiu, Diana Y. and Perdew, John P. and
             Klein, Michael L. and Wu, Xifan},
  title   = {Modeling liquid water by climbing up {J}acob's ladder in density
             functional theory facilitated by using deep neural network potentials},
  journal = {J. Phys. Chem. B},
  volume  = {125},
  number  = {41},
  pages   = {11444--11456},
  year    = {2021},
  doi     = {10.1021/acs.jpcb.1c03884},
}

@article{huang2021lgps,
  author  = {Huang, Jianxing and Zhang, Linfeng and Wang, Han and Zhao, Jinbao and
             Cheng, Jun and E, Weinan},
  title   = {Deep potential generation scheme and simulation protocol for the
             {Li$_{10}$GeP$_2$S$_{12}$}-type superionic conductors},
  journal = {J. Chem. Phys.},
  volume  = {154},
  number  = {9},
  pages   = {094703},
  year    = {2021},
  doi     = {10.1063/5.0041849},
}

@article{lammps,
  author  = {Thompson, Aidan P. and Aktulga, H. Metin and Berger, Richard and
             Bolintineanu, Dan S. and Brown, W. Michael and Crozier, Paul S.
             and in 't Veld, Pieter J. and Kohlmeyer, Axel and Moore, Stan G.
             and Nguyen, Trung Dac and others},
  title   = {{LAMMPS}---a flexible simulation tool for particle-based materials
             modeling at the atomic, meso, and continuum scales},
  journal = {Comput. Phys. Commun.},
  volume  = {271},
  pages   = {108171},
  year    = {2022},
  doi     = {10.1016/j.cpc.2021.108171},
}
```
