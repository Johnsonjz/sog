# 02 — Training Integration Guide

To add a SOG long-range head to any PyTorch MLIP during training:

1. **Create the head** with `build_sog(...)` (or construct `Sog(kernel=...)` directly):
   ```python
   from sog import build_sog, ChargeConstraint, lr_energy

   self.sog = build_sog(
       r_cut=6.0,
       n_channels=1,
       mode="direct",   # exact k-sum for periodic cells; exact pair sum for non-periodic
       constraint=ChargeConstraint(channel=0, neutral=True),
   )
   ```
2. **Predict latent charges** `q` with shape `(N, C)` from your model's per-atom
   invariant features (keep `q` attached to the autograd graph — never `.detach()`).
   - **Recommended `charge_net` default**: `sog.Sog(use_atomwise=True)` and
     `sog.AtomwiseChargeProvider` default to `n_hidden=[64, 64]` (SiLU MLP),
     which is configurable rather than hardcoded.
   - **Per-architecture guidance**:
     - Strictly local / compact descriptors (e.g. **DPA-4C**, **HyFF `mat-flash`**):
       `[64, 64]` provides strong multi-element charge-transfer capacity with
       negligible parameter/latency overhead (<10k–30k parameters).
     - Equivariant message-passing backbones targeting native C++ exporters
       (e.g. **MACE** / **Symmetrix-XL**): mirroring MACE's native two-stage
       readout (`LinearReadoutBlock` + `NonLinearReadoutBlock(64x0e)`) preserves
       zero-change compatibility with Symmetrix-XL format-4 JSON export while
       matching the 64-channel hidden width.
3. **Add `E_lr` to your short-range energy**:
   ```python
   e_lr = lr_energy(self.sog, positions=r, cell=cell, latent_charges=q, batch=batch)
   total_energy = e_sr + e_lr
   ```
   Differentiating `total_energy` with respect to `positions` and `cell` (strain)
   automatically produces the conservative force
   $\mathbf{F}_j = -\partial E_{\text{SR}}/\partial \mathbf{r}_j - \partial E_{\text{LR}}/\partial \mathbf{r}_j|_q - \sum_i (\partial E_{\text{LR}}/\partial q_i)\,\partial q_i/\partial \mathbf{r}_j$
   and the complete affine virial.

## Modes & options

- **Periodic vs non-periodic**: Pass `cell=None` (or a zero-volume cell row) for
  molecules/clusters — `LongRangeTrainingSolver` automatically runs the exact
  real-space pair sum $E = \frac{1}{2}k_e\sum_{i\ne j} (q_i\cdot q_j)K(r_{ij})$
  (set `realspace_chunk_size` for large clusters).
- **`mode="direct"` vs `mode="pme"`**:
  - Use `mode="direct"` (default) for small-to-medium periodic DFT cells
    (100–2,000 atoms): exact $k$-sum with zero mesh aliasing and freely evolving
    widths $\sigma_m$.
  - Use `mode="pme"` for large periodic training cells; uses smooth cardinal
    B-spline PME sized by `grid_rule.spacing`.
- **Non-zero total charge**: Pass `total_charge` tensor of shape `(nf,)` to
  `lr_energy` / `Sog.forward`; the constrained channel is shifted uniformly per
  frame so $\sum_{i\in f} q_i^c = Q_f$.
- **Strain virials in MACE-style graphs (`get_symmetric_displacement`)**:
  When the host MLIP computes virial/stress by differentiating with respect to
  a symmetric displacement `sym_disp`, pass **both** the strained `positions`
  (`r + r @ sym_disp`) and the strained `cell` (`h + h @ sym_disp`) into
  `lr_energy` / `Sog.forward`. Note that MACE stores `data["cell"]` with shape
  `(nf * 3, 3)` whereas `sog` expects `(nf, 3, 3)` (zero-mask rows of frames
  where `~pbc.any(dim=-1)` so non-periodic frames inside a mixed batch route to
  the real-space solver).
