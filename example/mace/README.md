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
# In forward(): pass strained positions & strained (nf, 3, 3) cell (zero-masked for non-PBC frames)
e_lr = lr_energy(self.sog, positions=positions, cell=cell_3x3, latent_charges=q, batch=batch)
total_energy = e_sr + e_lr
```

## 2. Deployment side (1F+1B single graph)

In `full_lr(...)`:
1. Run the MACE backbone on periodic edge vectors `edge_vec = r[dst] - r[src] + shifts`
   to get `e_sr` and raw charges `q_raw` `(N, C)`.
2. Call `sogkspace::latent_charge_sum` (or `TraceableLongRangeSolver.solve` for
   CPU fallback) with `q_raw.detach()` and `node_mask = arange(N) < n_local`.
3. Differentiate `e_sr + (charge_gradient * q_raw).sum()` **once** with respect
   to `edge_vec` (`g_edge`):
   - Scatter `±g_edge` onto `src` / `dst` for `f_sr + f_resp`;
   - Form the exact periodic virial `w_sr_resp = -(g_edge.T @ edge_vec)` (do
     **not** use `f_resp.T @ coord` on periodic systems — it omits periodic shifts);
   - Return `{"energy": e_sr + atom_energy.sum(), "force": f_sr_resp + f_dir, "virial": w_sr_resp + vir9_to_3x3(vir9[0])}`.

### Real `e3nn` / MACE export checklist
- Rebuild with `mace.tools.compile.disable_e3nn_codegen()`, call
  `load_state_dict(..., strict=True)` **before** `mace.tools.compile.simplify()`.
- Replace `e3nn.o3.SphericalHarmonics` (`@torch.jit.script`) with a pure-PyTorch
  spherical-harmonics module before CUDA `make_fx` tracing.
- Name dynamic dimensions `"n_atoms"` / `"n_edges"` (not `"N"`, which collides
  with `sympy.N`).

Run the self-contained reference script:

```bash
python example/mace/mace_sog_deployment.py
python example/mace/mace_sog_deployment.py --compile
```
