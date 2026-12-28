# HyFF → SOG 2.0 Migration Example

This directory shows how to add **SOG 2.0** real-space long-range electrostatics
onto Tencent Hunyuan's **HyFF** (`hyff-v15-flash`: `mat-flash` / `mol-flash`,
[`Tencent-Hunyuan/Hyra-results/AI4Science/hyff`](https://github.com/Tencent-Hunyuan/Hyra-results/tree/main/AI4Science/hyff))
for training (`hyff.finetune`), CUDA-graphed GPU inference (`FastEngine` 1F+1B),
real LAMMPS MD (`HyFFLAMMPSDriver`), and standalone AOTInductor `.pt2` export.

## 1. Training side (`FastPotential` + `sog.build_sog` / `sog.lr_energy`)

In `FastPotential` (`src/hyff/models/fast/model.py`), add a `SOGLongRange` head
(`lr_mode="sog"`) that predicts per-atom latent charges `q_raw` `(N, C)` from
the final scalar node features `(LayerNorm(scalar), chem, alloc)`:

```python
from sog import ChargeConstraint, build_sog, lr_energy

class SOGLongRange(nn.Module):
    def __init__(self, hidden, chem_dim, *, r_cut, n_channels=1, charge_hidden=(64, 64), ...):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)  # promoted to HyFF FP64 LayerNorm automatically
        self.charge_mlp = nn.Sequential(
            nn.Linear(hidden + chem_dim + 2, charge_hidden[0]),
            nn.SiLU(),
            nn.Linear(charge_hidden[0], charge_hidden[1]),
            nn.SiLU(),
            nn.Linear(charge_hidden[1], n_channels),
        )
        nn.init.normal_(self.charge_mlp[-1].weight, std=0.02)
        nn.init.zeros_(self.charge_mlp[-1].bias)
        self.sog = build_sog(
            r_cut=r_cut,                  # single-hop outer cutoff (e.g. 6.0 A), NEVER r_cut * nlayers
            n_channels=n_channels,
            mode="direct",                # exact k-sum (periodic) + exact pair sum (non-periodic)
            constraint=ChargeConstraint(channel=0, neutral=True),
            dtype=torch.float64,
        )

    def forward(self, *, pos, scalar, chem, elec_alloc, batch_idx, total_charge, cell=None, pbc=None, **_):
        with torch.amp.autocast(device_type=pos.device.type, enabled=False):
            q_raw = self.charge_mlp(torch.cat((self.norm(scalar), chem, elec_alloc), -1)).double() * 0.1
            cell_in = None
            if cell is not None:
                if pbc is not None:
                    is_per = pbc.any(dim=-1)
                    if bool(is_per.any()):
                        cell_in = torch.where(is_per[:, None, None], cell.double(), torch.zeros_like(cell, dtype=torch.float64))
                else:
                    cell_in = cell.double()
            return lr_energy(
                self.sog,
                positions=pos.double(),
                cell=cell_in,
                latent_charges=q_raw,
                batch=batch_idx,
                total_charge=total_charge.double() if self.sog.charge_neutral else None,
            ).double()
```

Key HyFF details:
- **Strain stress/virial works out of the box**: `hyff.graph.energy_forces_stress`
  already passes both strained `positions` (`r + r @ sym_strain`) and strained
  `cell` (`h + h @ sym_strain`) into `model(batch)`, so `lr_energy` is
  differentiated consistently with the short-range backbone.
- **Checkpoint serialization**: add `"sog"` to `_STRING_VALUES` and the `sog_*`
  fields to `V15_FLASH_CONFIG_FIELDS` in `src/hyff/models/factory.py`.
  `safetensors` preserves FP32 backbone weights and FP64 `SOGKernel` parameters
  (`amplitude`, `log_width`) side-by-side without casting.
- **Fine-tuning from pretrained `mat-flash`**: load pretrained weights with
  `strict=False`, initialize the `SOGLongRange` head with small output variance,
  and run standard `hyff.finetune(weights=..., stress_weight=...)`.

## 2. Deployment side (`FastEngine` 1F+1B + CUDA Graph Replay + LAMMPS)

In `FastEngine` (`src/hyff/models/fast/engine.py`):

1. Run the compiled Triton short-range backbone plus the charge head to obtain
   `(e_sr, q_raw)` as functions of `(coord, cell_def)` where
   `coord = pos + pos @ sym_eps` and `cell_def = cell + cell @ sym_eps`
   (when `strain=True`).
2. Call `sol = self.sog_solver.solve(pos.detach().double(), q_raw.detach(), box=self._sog_box_pinned, ...)`
   backed by `sogkspace::latent_charge_sum` (`mesh_backend="midtown"`, `order=6`,
   `force_mode="ad"`, `accuracy=1e-5`), where `self._sog_box_pinned` is a pinned
   CPU `(1, 9)` float64 tensor mutated in place by `set_cell()`.
3. Differentiate `e_sr + LongRangeSolver.fused_seed(sol, q_raw).double()`
   **once** with respect to `(pos, eps)` (or `(pos,)` when `strain=False`):
   - Total energy: `e_sr + sol.energy()`
   - Total force: `-grad_pos + sol.force`
   - Total ASE Voigt stress:
     `d_tot = grad_eps.double() - vir9_to_3x3(sol.virial[0].double())`
     (because `sol.virial` is $W_{\text{dir}} = -\partial E_{\text{lr}}/\partial\varepsilon|_q$,
     while `grad_eps` is $+\partial(E_{\text{sr}} + g_q \cdot q_{\text{raw}})/\partial\varepsilon$),
     symmetrize `d = 0.5 * (d_tot + d_tot.T)`, and divide by cell volume $V$.
4. **NPT CUDA Graph Replay**: inside `FastEngine.set_cell(cell_np)`, update
   `self._sog_box_pinned` in place. As long as the new cell stays in the same
   FFT mesh-size bucket (`ceil(L / spacing)` rounded to `2-3-5` for `midtown`/`quads`
   or even `2-3-5-7` for `bspline`), the captured CUDA graph replays with zero
   recapture; when a bucket boundary is crossed, call `self._reset_single_graphs()`
   so the next step recaptures automatically.
5. **LAMMPS MD**: use HyFF's built-in `HyFFLAMMPSDriver` (`fix external pf/callback`
   in `units metal`, `fix_modify hyff energy yes virial yes`) directly with the
   fine-tuned `weights=` checkpoint:

```python
from lammps import lammps
from hyff.lammps import HyFFLAMMPSDriver

with HyFFLAMMPSDriver(None, {1: 8, 2: 1}, weights="ft/best", device="cuda", engine="auto") as driver:
    lmp.set_fix_external_callback("hyff", driver.callback, lmp)
    lmp.command("run 200")
```

> **Note on HyFF edge-vector sign (for standalone `FullLRTraceable` export):**
> HyFF uses `disp = pos[src] - pos[dst] + shifts` (opposite to MACE's
> `r[dst] - r[src] + shifts`), so scattering `g_edge = d(fused)/d(disp)` puts
> `-g_edge` on `src` and `+g_edge` on `dst`, while the periodic affine virial
> `W_sr_resp = -(g_edge.T @ disp)` keeps the same sign.

## 3. Verified H20 acceptance metrics (`mat-flash` + SOG 2.0 on H2O-SCAN0 DFT)

End-to-end verification on NVIDIA H20 (64-H2O = 192-atom periodic liquid water
from SCAN0 DFT, 200 train / 40 valid frames, 15 epochs `hyff.finetune`,
`LAMMPS 20260331` with `HyFFLAMMPSDriver` + CUDA-graphed `FastEngine` 1F+1B):

- **Training**: valid force MAE `301.37 -> 36.12 meV/Å`, valid energy MAE `2.81 meV/atom`, `SOGKernel` parameters trained smoothly (`σ₀: 2.180 -> 2.145 Å`).
- **Eager vs FastEngine 1F+1B parity**: `ΔE = 1.42e-05 eV`, `max|ΔF| = 2.32e-05 eV/Å`, `max|Δσ| = 2.44e-08 eV/Å³`.
- **LAMMPS NVE** (200 steps, 0.5 fs, `virial yes`): `1.13 ms/step`, CUDA Graph captured & replayed, detrended `Etot` std `0.138 meV/atom`.
- **LAMMPS NPT** (200 steps, 0.5 fs, `fix npt` 300 K / 1 bar): `2.28 ms/step`, CUDA Graph captured & replayed across variable cell (`1828 -> 2257 Å³`, mean density `0.952 g/cm³`).

## 4. Run the self-contained reference script

Full production integration lives in [`Johnsonjz/hyff-sog`](https://github.com/Johnsonjz/hyff-sog).

```bash
python example/hyff/hyff_sog_deployment.py
python example/hyff/hyff_sog_deployment.py --compile
```

## References

- Y. Ji, J. Liang, and Z. Xu, *"Machine-learning interatomic potentials for long-range systems"*, Phys. Rev. Lett. **135**, 178001 (2025). doi:[10.1103/ssp9-7s81](https://doi.org/10.1103/ssp9-7s81)
- Y. Ji, J. Liang, and Z. Xu, *"Accurate learning of long-range interatomic potentials by coupling Cartesian atomic cluster expansion and sum-of-Gaussians neural networks"*, J. Chem. Phys. **164**, 024109 (2026). doi:[10.1063/5.0303312](https://doi.org/10.1063/5.0303312)
- Hyra Team, *"HyFF: Atomic Foundation Models on the Speed–Accuracy Frontier"*, Technical Report (2026), [`Tencent-Hunyuan/Hyra-results`](https://github.com/Tencent-Hunyuan/Hyra-results/tree/main/AI4Science/hyff).
- C. Predescu, M. Bergdorf, and D. E. Shaw, *"Midtown splines: An optimal charge assignment for electrostatics calculations"*, J. Chem. Phys. **153**, 224117 (2020). doi:[10.1063/5.0021496](https://doi.org/10.1063/5.0021496)
- A. P. Thompson *et al.*, *"LAMMPS — a flexible simulation tool for particle-based materials modeling at the atomic, meso, and continuum scales"*, Comput. Phys. Commun. **271**, 108171 (2022). doi:[10.1016/j.cpc.2021.108171](https://doi.org/10.1016/j.cpc.2021.108171)
