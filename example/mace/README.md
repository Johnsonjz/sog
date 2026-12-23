# MACE → SOG 2.0 Migration Example

This directory shows how to wire a MACE-style MLIP onto **SOG 2.0** for both
training (`Sog` / `build_sog` / `lr_energy`) and single-graph 1F+1B deployment
(`sog.v2` + `sogkspace::latent_charge_sum`).

## 1. Training side

```python
from sog import build_sog, ChargeConstraint, lr_energy

self.sog = build_sog(
    r_cut=r_cut,                                       # single-hop cutoff, NEVER r_cut * nlayers
    n_channels=1,
    mode="direct",
    constraint=ChargeConstraint(channel=0, neutral=True),
)
# In forward():
e_lr = lr_energy(self.sog, positions=positions, cell=cell, latent_charges=q, batch=batch)
total_energy = e_sr + e_lr
```

## 2. Deployment side (1F+1B single graph)

In `full_lr(...)`:
1. Run the MACE backbone to get `e_sr` and raw charges `q_raw` `(N, C)`.
2. Call `sogkspace::latent_charge_sum` (or `TraceableLongRangeSolver.solve` for
   CPU fallback) with `q_raw.detach()` and `node_mask = arange(N) < n_local`.
3. Seed one backward with `e_sr + (charge_gradient * q_raw).sum()` (the
   constraint VJP is already inside `charge_gradient`; never multiply by `0.5`).
4. Return `{"energy": e_sr + atom_energy.sum(), "force": f_sr + f_resp + f_dir, "virial": w_tot}`.

Run the self-contained reference script:

```bash
python example/mace/mace_sog_deployment.py
python example/mace/mace_sog_deployment.py --compile
```
