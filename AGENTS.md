# AGENTS.md

Agent-facing guide for porting **SOG 2.0** long-range electrostatics onto any
MLIP framework (DPA-4C, HyFF, MACE, Symmetrix-XL, NequIP, SevenNet, etc.).

| Need | Go to |
|---|---|
| Quick overview, benchmark results, companion `**-sog` repos | [`README.md`](README.md) |
| Numbered specs (01–05) | [`docs/README.md`](docs/README.md) |
| Real-space kernel & grid spacing law | [`docs/01-physics-and-kernel.md`](docs/01-physics-and-kernel.md) |
| Training integration (`Sog`, `build_sog`, `lr_energy`) | [`docs/02-training-guide.md`](docs/02-training-guide.md) |
| In-graph CUDA op (`sogkspace::latent_charge_sum`) & AOTI export | [`docs/03-op-and-deployment.md`](docs/03-op-and-deployment.md) |
| Numerical acceptance criteria | [`docs/04-validation.md`](docs/04-validation.md) |
| Runnable DPA-4C migration (`[64, 64]` charge net + AOTI) | [`example/dpa4c/`](example/dpa4c/) |
| Runnable HyFF migration (training + CUDA Graph + LAMMPS) | [`example/hyff/`](example/hyff/) |
| Runnable MACE migration | [`example/mace/`](example/mace/) |
| Runnable Symmetrix-XL migration (Kokkos CUDA + LAMMPS) | [`example/symmetrix_xl/`](example/symmetrix_xl/) |

## Must know (easily missed)

1. **Real-space kernel is the sole contract in 2.0.**
   `SOGKernel` defines $K(r) = \sum_m a_m e^{-r^2/(2\sigma_m^2)}$ via
   `(amplitude, log_width)` in real space (Å⁻¹ and $\ln\text{Å}$), so
   $K(0) = \sum_m a_m$ and $\hat{K}(k) = \sum_m a_m (2\pi)^{3/2}\sigma_m^3 e^{-\frac{1}{2}\sigma_m^2 k^2}$.
   Never mix k-space amplitudes with real-space formulas.
2. **Single-hop cutoff rule — never multiply by `nlayers`.**
   Default ladder: `SOGKernel.from_rcut(r_cut)` sets
   $\sigma_0 = r_{\text{cut}} / 2.75200265$ (`RCUT_TO_SIGMA`), $b = 1.629767$,
   $M = 7$. Scaling $\sigma_0$ with message-passing depth makes Gaussians wider
   than typical periodic cells so only the dropped $k=0$ mode survives.
3. **`charge_net` default is `[64, 64]` (configurable, not hardcoded).**
   `Sog(use_atomwise=True)` and `AtomwiseChargeProvider` default to
   `n_hidden=[64, 64]` (SiLU). Keep it configurable per host architecture:
   - Compact / strictly local descriptors (e.g. DPA-4C, HyFF `mat-flash`):
     `[64, 64]` balances multi-element charge transfer against sub-ms latency.
   - Native C++ exporters with fixed readout schemas (e.g. MACE → Symmetrix-XL
     format-4 JSON): mirror MACE's native two-stage readout
     (`LinearReadoutBlock` + `NonLinearReadoutBlock(64x0e)`) so a single
     converged checkpoint is shared across `mace-sog` and `symmetrix-xl-sog`
     with zero C++ format changes.
4. **One unified inference op: `sogkspace::latent_charge_sum`.**
   Handles both **non-periodic** (`box=None`, tiled $O(N)$ CUDA `direct_sum`)
   and **periodic** (`bspline` / `midtown` CubeS₂ / `quads`, `ad` / `ik` force,
   orthorhombic + triclinic, NPT CUDA Graph Replay, multi-rank MPI/NCCL z-slab).
5. **Fused 1F+1B response seed needs no manual neutralize VJP or `1/n_owned`.**
   `latent_charge_sum` applies the total-charge constraint internally and
   returns `charge_gradient = dE_lr/dq_raw` with the exact constraint Jacobian
   folded in. Seed the single backward with
   `seed = LongRangeSolver.fused_seed(sol, q_raw)` (i.e. `sum(charge_gradient * q_raw)` —
   **never** `0.5 * sum(...)`).
6. **Grid spacing has one source of truth: `sog.v2.grid_rule.spacing()`.**
   Never duplicate error-law constants in C++. `metric="energy"` (default)
   gives one grid shared by `ad` and `ik`; pass `metric="force"` when a
   force-relative bound is required. `LongRangeSolver` caches resolved spacing
   by kernel version so CUDA Graph capture and symbolic `make_fx` do not sync.
7. **Periodic 1F+1B virial MUST differentiate w.r.t. `edge_vec`, NOT `f_resp.T @ coord`.**
   In any real periodic MLIP with shifted neighbor edges (`edge_vec = r[dst] - r[src] + shifts`),
   `f_resp.T @ coord` drops the periodic shift contribution and fails strain FD.
   Differentiate `e_sr + LongRangeSolver.fused_seed(sol, q_raw)` once w.r.t. `edge_vec`
   to get `g_edge`, scatter `±g_edge` to atoms for `f_sr + f_resp`, and form
   `virial = -(g_edge.T @ edge_vec) + vir9_to_3x3(sol.virial[0])`.
8. **NPT CUDA Graph Replay requires a pinned CPU `box` tensor**
   (`box.pin_memory()`, shape `(F, 9)`, float64) and one eager warmup call per
   mesh size before capture. Replay without recapture holds as long as the cell
   stays inside the same FFT mesh-size bucket (`ceil(L / spacing)` rounded to
   the backend's smooth grid size); crossing a bucket requires recapture or
   bucketed graphs.
9. **`e3nn` / MACE `torch.export` & AOTI traps:**
   - Rebuild with `disable_e3nn_codegen()`, call `load_state_dict(..., strict=True)`
     **before** `simplify()` (which drops unused zeroed buffers).
   - `e3nn.o3.SphericalHarmonics` uses `@torch.jit.script`, which crashes under
     CUDA `make_fx` (`FakeTensor.data_ptr`); swap in a pure-PyTorch polynomial
     spherical-harmonics module before tracing on CUDA.
   - Never name a `torch.export.Dim` `"N"` (collides with `sympy.N` when deriving
     expressions like `N + 1`); use `"n_atoms"` / `"n_edges"`.
10. **Branch policy:** `main` / `2.0.0` carries only the clean 2.0 codebase.
    Legacy 1.x k-space APIs and Mode A LAMMPS `kspace_style sog` + `fix sog/response`
    live on branch `1.0.0`.
