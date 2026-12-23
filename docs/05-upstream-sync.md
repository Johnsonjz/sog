# 05 — Upstream Sync (`deepmd-kit-sog`)

The CUDA/C++ operator sources in `op/` and the grid error laws in
`src/sog/v2/grid_rule.py` are synced from `deepmd-kit-sog`.

## Pinned upstream

```
repo:   /root/code/sog_h20/deepmd-kit-sog  (git@github.com:Johnsonjz/deepmd-kit-sog.git)
branch: main
commit: b51a23fd
```

## Synced files

| File here | Upstream in `deepmd-kit-sog` | Modification |
|---|---|---|
| `op/communicator.h` | `source/op/pt/communicator.h` | verbatim |
| `op/long_range/{charge_sum.h, domain_exchange.*, frame_sums.cuh, direct_sum.cu, mesh_sum.cu, midtown_sum.cu}` | `source/op/pt/long_range/...` | verbatim |
| `op/long_range/midtown/{sog_gpu.cu, sog_gpu.cuh, sog_green.h, sog_spline.h}` | `source/op/pt/long_range/midtown/...` | verbatim |
| `op/long_range/{ops.cc, latent_charge_sum.cu}` | `source/op/pt/long_range/{ops.cc, latent_charge_sum.cu}` | namespace `deepmd` → `sogkspace` |
| `src/sog/v2/grid_rule.py` | `deepmd/dpmodel/long_range/grid_rule.py` | verbatim error-law tables |

## How to sync

```bash
bash scripts/sync_from_deepmd_sog.sh
cmake --build op/build -j
pytest test/ -q
```
