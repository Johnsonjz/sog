# 03 — In-Graph CUDA Op & PyTorch 2.x Deployment

## The unified custom op: `sogkspace::latent_charge_sum`

Synced from `deepmd-kit-sog/source/op/pt/long_range`, registered under the
`sogkspace` namespace so it never collides with DeePMD-kit:

```
sogkspace::latent_charge_sum(
    Tensor coord,              # (N, 3) float64, CUDA (or CPU reference)
    Tensor charge,             # (N, C) float32, 1 <= C <= 8
    Tensor node_mask,          # (N,)   bool (True = owned/charged, False = ghost/padding)
    Tensor n_node_per_frame,   # (F,)   int64
    Tensor total_charge,       # (F,)   float64
    Tensor? box,               # (F, 9) float64 on CPU (row-major 3x3), or None for non-periodic
    Tensor coefficient,        # float64 (CPU for midtown/quads; device for bspline/direct)
    Tensor communicator,       # (1,)   int64 on CPU (0 for single rank, or &MPI_Comm)
    int kernel,                # 0 = LES, 1 = SOG
    int channel,               # constrained channel index, or -1 for unconstrained
    float prefactor,           # 14.3996454784255 (eV * A / e^2)
    int order,                 # 4 or 6 for midtown/quads; 2..12 for bspline
    float spacing,             # mesh spacing (A) from sog.v2.grid_rule.spacing()
    int mesh_backend=0,        # 0 = bspline, 1 = midtown (CubeS2), 2 = quads
    int force_mode=0           # 0 = ad (exact mesh grad), 1 = ik (Fourier diff)
) -> (atom_energy, charge_gradient, force, atom_virial, virial)
```

### Key capabilities

- **Non-periodic** (`box=None` or zero row): tiled $O(N)$-memory CUDA direct
  pair sum with double-float relative coordinates and Kahan compensation.
- **Periodic backends**:
  - `mesh_backend="midtown"` (default for SOG): CubeS₂ order 4/6, Form A
    (`SOG_MIDTOWN_FORM_A=1`), orthorhombic & triclinic, `ad` or `ik` forces.
  - `mesh_backend="quads"`: separable QuadS order 4/6 with exact window inversion.
  - `mesh_backend="bspline"`: SPME B-spline order 2–12 (supports multi-channel & LES).
- **100% CUDA Graph Replay under variable-cell NPT**: pass a **pinned CPU**
  `box` tensor (`box.pin_memory()`). After one eager warmup call, mutating
  `box` in place between replays recomputes the green table and geometry on
  device without host sync or graph recapture.
- **Multi-rank MPI + NCCL z-slab**: pass `&MPI_Comm` in `communicator` and set
  `SOG_MIDTOWN_SLAB=1` (and optionally `SOG_SLAB_IK=1`).

## Single-graph 1F+1B composition

Inside your traced `full_lr(...)` method:

1. Compute short-range energy `e_sr` and raw charges `q_raw` from your backbone.
2. Call `sol = solver.solve(coord, q_raw.detach(), box=box, node_mask=owned_mask, ...)`.
3. Form the fused scalar seed:
   ```python
   seed = solver.fused_seed(sol, q_raw)   # == (sol.charge_gradient.detach() * q_raw).sum()
   ```
   `charge_gradient` **already includes the exact Jacobian of the total-charge
   constraint** and zeroes ghost rows. Never multiply `seed` by `0.5`.
4. Differentiate `e_sr + seed` once with respect to positions/edges to obtain
   `f_sr + f_resp` and their virial contribution; add `sol.force` and `sol.virial`.
5. Report total energy `e_sr + sol.energy()`.

## Exporting `.pt2` artifacts

Use `sog.v2.export`:
`trace_with_make_fx` → `export_program` → `compile_artifact` →
`build_metadata` / `install_artifacts`.
See [`../example/mace/mace_sog_deployment.py`](../example/mace/mace_sog_deployment.py)
for a complete runnable script.
