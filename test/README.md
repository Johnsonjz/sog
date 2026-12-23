# SOG 2.0 Test Suite

Run from repo root:

```bash
pytest test/ -q
```

| File | Scope |
|---|---|
| `test/test_kernel_and_grid_rule.py` | Real-space `SOGKernel` / `LESKernel`, k-space conversions, `evaluate_and_slope` / `kspace_virial` FD, `grid_rule.spacing` |
| `test/test_training_solver.py` | `Sog` + `LongRangeTrainingSolver`: real-space vs Coulomb & large-box periodic limit, direct vs PME, triclinic virial, multi-channel & charged constraints, chunking, autograd |
| `test/v2/test_import_isolated.py` | Lazy isolation: importing `sog.v2` never initializes CUDA or loads the op |
| `test/v2/test_exportable_kernel.py` | `TraceableLongRangeSolver` analytic vs autograd (periodic, non-periodic, triclinic) + `make_fx` |
| `test/v2/test_external_kspace_algebra.py` | `LongRangeSolver` + `fused_seed` + `eager_efv` vs FD (periodic, non-periodic, charged, multi-channel) |
| `test/v2/test_kspace_op.py` | Live CUDA `sogkspace::latent_charge_sum`: `direct_sum`, `bspline`, `midtown` (CubeS₂ 4/6, Form A), `quads` (4/6), `ad`/`ik`, triclinic, NPT CUDA Graph Capture & Replay |
| `test/v2/test_export_pipeline.py` | `make_fx` → `torch.export` → AOTInductor `.pt2` + metadata packaging |
