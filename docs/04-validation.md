# 04 — Numerical Validation Criteria

A port is accepted only on **numerical parity**, never on "it compiles". Run
the following checks (all exercised in `test/`):

1. **Real-space kernel ↔ analytic $1/r$ & large-box periodic limit**:
   - Two opposite unit charges at $r = 5\text{ Å}$ with default `SOGKernel.from_rcut(6.0)` match $-k_e/r$ within 2% and converge to the periodic direct $k$-sum as $L \to \infty$ (< 1% at $L = 60\text{ Å}$).
   - Toggling `remove_self_interaction` shifts energy by exactly $\frac{1}{2} k_e K(0)\sum q_i^2$.
2. **Conservative forces & virial (finite difference)**:
   - Non-periodic, orthorhombic periodic, and **triclinic** periodic systems: autograd and `LongRangeSolver.eager_efv` match central finite differences in positions ($< 10^{-5}\text{ eV/Å}$) and affine cell strain ($< 10^{-5}\text{ eV}$).
3. **Training ↔ Deployment parity**:
   - `Sog(mode="direct")` vs `sogkspace::latent_charge_sum` (`bspline`, `midtown`, `quads`, `ad` & `ik`) agree within the target `grid_rule` accuracy (`1e-4` energy-relative by default).
   - Non-periodic `Sog` vs CUDA `direct_sum` match to float32 precision ($< 10^{-5}$ relative).
   - Multi-channel charges and non-zero `total_charge` constraints match CPU float64 reference.
4. **NPT CUDA Graph Replay**:
   - Capture one CUDA graph with pinned `box`, mutate `box` within the same FFT
     mesh-size bucket (anisotropic length changes and triclinic shear), replay,
     and verify energy/force/virial match eager evaluation to $< 10^{-6}$ (larger
     cell excursions that cross a mesh-size boundary require recapturing or
     switching to another bucketed graph).
5. **Export & AOTInductor parity**:
   - `make_fx` → `torch.export` → `aoti_compile_and_package` → `aoti_load_package` outputs match eager `full_lr` to $< 10^{-8}$.
