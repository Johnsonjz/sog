# Symmetrix-XL → SOG 2.0 Migration Example

This directory shows how to couple **Symmetrix-XL**
([`bonan-group/symmetrix-xl`](https://github.com/bonan-group/symmetrix-xl),
native C++/Kokkos CUDA & CPU inference engine for MACE) with **SOG 2.0**
(`sog.v2.LongRangeSolver` / `sogkspace::latent_charge_sum`) for ASE, Python, and
real **LAMMPS** (`units metal`) NVE/NPT molecular dynamics.

## Architecture overview

Train your two-layer MH-0 `MACESOG` model in PyTorch (`r_cut = r_max`,
`interaction_cls_first = RealAgnosticInteractionBlock`,
`interaction_cls = RealAgnosticResidualInteractionBlock`, so it is admitted by
Symmetrix-XL's fastest `staged` FP32 CUDA pipeline), then deploy on
Symmetrix-XL via either of two routes:

### Route 1 — Zero-recompile prebuilt wheels (`symmetrix.sog`)

Works directly on prebuilt `symmetrix-xl-cuda13-sm90` / `symmetrix-xl` wheels
with **no C++ recompile** and unlocks **real LAMMPS NVE & NPT MD** (which
upstream Symmetrix-XL's `MACELES` does not support):

1. **Export bundle (`export_mace_sog_bundle`)**:
   - `mace_sr.json`: compact format-4 Symmetrix-XL JSON of the SR `ScaleShiftMACE` backbone.
   - `mace_q.json`: compact format-4 JSON sharing the identical backbone with
     `atomic_energies = 0`, `atomic_inter_scale = mace_sog.sog_output_scale`
     (crucial: omitting `sog_output_scale` scales `q` by `1/s` and `E_lr` by `1/s²`),
     and `readouts = mace_sog.sog_readouts`.
   - `sog_kernel.json`: real-space `SOGKernel` / `LESKernel` parameters and
     charge-constraint metadata.
2. **Evaluate exact forces & periodic virials (`SymmetrixSOGEvaluator`)**:
   - Run `mace_sr.json` on native Symmetrix-XL Kokkos (`E_sr`, `F_sr`, `W_sr`).
   - Run `mace_q.json` unweighted (`w = 1`) to obtain `q_raw` plus `(F_1, W_1)`.
   - Solve long-range electrostatics with `sog.v2.LongRangeSolver`
     (`sogkspace::latent_charge_sum`, `midtown` order 6 `ad`) → `(E_lr, dq_raw, F_dir, W_dir)`.
   - Because Symmetrix-XL's native `_set_alchemical_weights` requires nonnegative
     node weights, shift by $c = -\min_i(\mathrm{dq}_i) + 1 > 0$ so
     $w_i^+ = \mathrm{dq}_i + c \ge 1$ and reuse the live device graph
     (`factorized_graph_generation` / `prepared_positions`):
     $$F_{\text{resp}} = F_q(w^+) - c\,F_q(1), \qquad W_{\text{resp}} = W_q(w^+) - c\,W_q(1)$$
   - Total conservative outputs:
     `E = E_sr + E_lr`, `F = F_sr + F_resp + F_dir`, `W = W_sr + W_resp + W_dir`.
3. **LAMMPS MD (`SymmetrixSOGLAMMPSDriver`)**:
   Wraps `SymmetrixSOGEvaluator` in `fix external pf/callback` (`units metal`,
   `fix_modify symmetrix energy yes virial yes`).

### Route 2 — Native C++ 1F+1B inside `libsymmetrix`

To eliminate the extra backbone passes of Route 1, subclass `MACEKokkos<Precision>`
mirroring `libsymmetrix/source/mace_les_kokkos.{hpp,cpp}` and override its
existing 1F+1B hooks:
- `prepare_model_readouts(num_nodes)`: evaluate `sog_readouts[0]` (`H1`) and
  `sog_readouts[1]` (`H2`) on device.
- `evaluate_model_after_readouts(num_nodes)`: invoke `sogkspace::latent_charge_sum`
  on the Kokkos CUDA stream to obtain `(atom_e, dq_raw, f_dir, vir_dir)` and
  accumulate `dq_raw` directly into `H1_adj` and `H2_adj` before the single
  MACE reverse pass (`reverse_H2 -> ... -> reverse_A0_streamed`).
- `compose_model_forces` / `compose_model_stress`: add `f_dir` and `vir_dir`.

## Verified H20 SM90 acceptance metrics (H2O-SCAN0 liquid water)

Trained MH-0 `MACESOG` (64×0e+64×1o, 2 layers, `r_max=5.0 Å`), exported to
Symmetrix-XL `0.3.0` (`cuda13-sm90`, `SYMMETRIX_JIT_PUBLISH=lock-fallback` on
overlayfs) + `sogkspace::latent_charge_sum` (`midtown` order 6 `ad`):

- **PyTorch `MACESOG` ↔ Symmetrix-XL+SOG parity**:
  - Periodic orthorhombic (192 atoms): FP64 `ΔE = 2.19e-06 eV`, `Δσ = 1.14e-07 eV/Å³`; FP32 `staged` `ΔE = 6.50e-06 eV`.
  - Periodic triclinic (192 atoms): FP64 `ΔE = 5.90e-06 eV`, `Δσ = 1.53e-07 eV/Å³`.
  - Non-periodic (`direct_sum`): FP64 `ΔE = 7.98e-09 eV`, `max|ΔF| = 1.28e-07 eV/Å`.
- **3×3 central finite difference (triclinic)**:
  `force max_err = 2.96e-08 eV/Å`, `stress max_err = 1.71e-11 eV/Å³`.
- **Speed on NVIDIA H20 (1,536-atom periodic water, FP32 `staged`)**:
  - Pure SR Symmetrix-XL: `1.236 ms/step` (30.6× faster than PyTorch MACE `37.81 ms/step`).
  - Route 1 (`SymmetrixSOG` prebuilt wheel): `5.166 ms/step` (7.4× faster than PyTorch MACE+SOG `38.07 ms/step`); real LAMMPS NVE `12.10 ms/step` (`Etot std = 0.122 meV/atom`), LAMMPS NPT `29.24 ms/step` (`ρ = 1.008 g/cm³`).
  - Route 2 native C++ 1F+1B floor (`SR + sogkspace op 0.219 ms`): `1.455 ms/step` (**+17.7%** over pure SR).

## Run the self-contained reference script

Full production integration lives in [`Johnsonjz/symmetrix-xl-sog`](https://github.com/Johnsonjz/symmetrix-xl-sog)
(sharing converged `MACE-OMAT-0-medium + SOG 2.0` weights with [`Johnsonjz/mace-sog`](https://github.com/Johnsonjz/mace-sog)).

```bash
python example/symmetrix_xl/symmetrix_sog_deployment.py
python example/symmetrix_xl/symmetrix_sog_deployment.py --compile
```

## References

- Y. Ji, J. Liang, and Z. Xu, *"Machine-learning interatomic potentials for long-range systems"*, Phys. Rev. Lett. **135**, 178001 (2025). doi:[10.1103/ssp9-7s81](https://doi.org/10.1103/ssp9-7s81)
- Y. Ji, J. Liang, and Z. Xu, *"Accurate learning of long-range interatomic potentials by coupling Cartesian atomic cluster expansion and sum-of-Gaussians neural networks"*, J. Chem. Phys. **164**, 024109 (2026). doi:[10.1063/5.0303312](https://doi.org/10.1063/5.0303312)
- I. Batatia, D. P. Kovács, G. N. C. Simm, C. Ortner, and G. Csányi, *"MACE: Higher order equivariant message passing neural networks for fast and accurate force fields"*, Adv. Neural Inf. Process. Syst. **35**, 11423–11436 (2022).
- L. Fu, Z. Feng, Y. Li, H. Du, X. He, J. Wu, K. Bao, Y. Zhang, Z. Deng, Z. Lu, and B. Zhu, *"Train for Accuracy, Execute at Scale: Architecture-Preserving Inference for Equivariant Atomistic Foundation Models"*, arXiv:[2610.01036](https://arxiv.org/abs/2610.01036) (2026), [`bonan-group/symmetrix-xl`](https://github.com/bonan-group/symmetrix-xl).
- C. R. Trott *et al.*, *"Kokkos 3: Programming model extensions for the exascale era"*, IEEE Trans. Parallel Distrib. Syst. **33**, 805–817 (2022).
- A. P. Thompson *et al.*, *"LAMMPS — a flexible simulation tool for particle-based materials modeling at the atomic, meso, and continuum scales"*, Comput. Phys. Commun. **271**, 108171 (2022). doi:[10.1016/j.cpc.2021.108171](https://doi.org/10.1016/j.cpc.2021.108171)
