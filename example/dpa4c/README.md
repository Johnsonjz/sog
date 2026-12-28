# DPA-4C (DeePMD-kit) → SOG 2.0 Migration & Deployment Example

This directory demonstrates how a strictly local single-hop **DPA-4C** model
(DeePMD-kit v3) is coupled to **SOG 2.0** long-range electrostatics for both
training and single-graph Mode B (`1F+1B`) AOTI/LAMMPS deployment.

The full production DeePMD-kit implementation lives in the companion repository
[`Johnsonjz/deepmd-kit-sog`](https://github.com/Johnsonjz/deepmd-kit-sog).

## Architecture & coupling points

1. **Single-hop cutoff rule**: DPA-4C uses a single-hop local descriptor
   ($r_c = 5.0\text{ Å}$). `SOGKernel.from_rcut(5.0)` initializes the
   7-Gaussian real-space ladder with $\sigma_0 = r_c / 2.75200265 \approx 1.817\text{ Å}$
   and geometric ratio $b = 1.629767$.
2. **`[64, 64]` latent-charge network**: A lightweight `[64, 64]` SiLU MLP
   (`CHARGE_NET_NEURON = [64, 64]`, with per-species bias `bias_atom_q` and
   per-frame neutrality constraint) predicts scalar latent charges $q_i$ from
   the shared DPA-4C descriptor.
3. **Training (`mode="direct"`)**: Exact reciprocal $k$-sum (periodic) and
   direct pair sum (non-periodic) inside a single autograd graph over
   $E_{\text{tot}} = E_{\text{SR}} + E_{\text{LR}}$.
4. **Deployment (`1F+1B` AOTI `.pt2` + Kokkos LAMMPS)**:
   `sogkspace::latent_charge_sum` (`midtown` CubeS₂ order 6, `ad` force,
   `accuracy=1e-4`) evaluates $E_{\text{LR}}$, $\mathbf{F}_{\text{dir}}$,
   $\mathbf{W}_{\text{LR}}$, and $\partial E_{\text{LR}}/\partial q_{\text{raw}}$
   (with the neutrality Jacobian folded in). A single backward pass on
   $E_{\text{SR}} + \text{LongRangeSolver.fused\_seed}(\text{sol}, q_{\text{raw}})$
   produces conservative forces and full $3\times 3$ affine virials, supporting
   CUDA Graph Replay (NVE/NVT), fast GPU variable-cell NPT updates, and
   multi-GPU MPI/NCCL z-slab FFTs.

## DeepMD-kit JSON snippet (`dpa4c-sog`)

```json
"long_range": {
  "type": "latent_charge",
  "channels": 1,
  "charge_net": {
    "neuron": [64, 64],
    "activation_function": "silu",
    "precision": "float32"
  },
  "kernel": {
    "type": "sog",
    "n_gaussian": 7,
    "trainable": true
  },
  "charge_constraint": { "source": "neutral", "channel": 0 },
  "periodic": true,
  "k_grid_mode": "ragged",
  "kspace_tolerance": 1e-8,
  "mesh_backend": "midtown",
  "force_mode": "ad",
  "pme_order": 6
}
```

## Run the standalone walkthrough

```bash
python3 example/dpa4c/dpa4c_sog_deployment.py
python3 example/dpa4c/dpa4c_sog_deployment.py --compile   # also builds AOTI .pt2
```

## References

- Y. Ji, J. Liang, and Z. Xu, *"Machine-learning interatomic potentials for long-range systems"*, Phys. Rev. Lett. **135**, 178001 (2025). doi:[10.1103/ssp9-7s81](https://doi.org/10.1103/ssp9-7s81)
- Y. Ji, J. Liang, and Z. Xu, *"Accurate learning of long-range interatomic potentials by coupling Cartesian atomic cluster expansion and sum-of-Gaussians neural networks"*, J. Chem. Phys. **164**, 024109 (2026). doi:[10.1063/5.0303312](https://doi.org/10.1063/5.0303312)
- J. Zeng *et al.*, *"DeePMD-kit v3: A multiple-backend framework for machine learning potentials"*, J. Chem. Theory Comput. **21**, 4375–4385 (2025). doi:[10.1021/acs.jctc.5c00340](https://doi.org/10.1021/acs.jctc.5c00340)
- C. Predescu, M. Bergdorf, and D. E. Shaw, *"Midtown splines: An optimal charge assignment for electrostatics calculations"*, J. Chem. Phys. **153**, 224117 (2020). doi:[10.1063/5.0021496](https://doi.org/10.1063/5.0021496)
- A. P. Thompson *et al.*, *"LAMMPS — a flexible simulation tool for particle-based materials modeling at the atomic, meso, and continuum scales"*, Comput. Phys. Commun. **271**, 108171 (2022). doi:[10.1016/j.cpc.2021.108171](https://doi.org/10.1016/j.cpc.2021.108171)

