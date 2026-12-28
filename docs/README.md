# SOG 2.0 Documentation

| Page | Covers |
|---|---|
| [01-physics-and-kernel](01-physics-and-kernel.md) | Real-space `SOGKernel` / `LESKernel`, single-hop ladder, closed-form self-energy, `grid_rule` |
| [02-training-guide](02-training-guide.md) | Training integration (`Sog`, `build_sog`, `lr_energy`), periodic & non-periodic modes, constraints |
| [03-op-and-deployment](03-op-and-deployment.md) | `sogkspace::latent_charge_sum`, 1F+1B `fused_seed`, triclinic, NPT CUDA Graph Replay, AOTI `.pt2` |
| [04-validation](04-validation.md) | Numerical acceptance tests (finite difference, real-space ↔ periodic limit, op ↔ reference, NPT replay) |
| [05-upstream-sync](05-upstream-sync.md) | Syncing `op/` and `grid_rule.py` across CUDA/C++ operator releases |

Runnable reference ports: [`../example/dpa4c/`](../example/dpa4c/),
[`../example/hyff/`](../example/hyff/),
[`../example/mace/`](../example/mace/), and
[`../example/symmetrix_xl/`](../example/symmetrix_xl/).
