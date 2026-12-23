# 01 — Physics, Real-Space Kernel, and Grid Rule

## Real-space kernel definition (sole contract in 2.0)

Every interaction kernel in `sog.v2.kernel` is defined in **real space** as
$K(r)$ in $\text{Å}^{-1}$, so charges in units of $e$ interact with energy
$k_e q_i q_j K(r_{ij})$ in eV ($k_e = 14.3996454784255\text{ eV}\cdot\text{Å}$).

### `SOGKernel`

$$
K(r) = \sum_{m=0}^{M-1} a_m \exp\!\left(-\frac{r^2}{2\sigma_m^2}\right)
$$

- Trainable parameters: `amplitude` $a_m \in \mathbb{R}$ ($\text{Å}^{-1}$) and
  `log_width` $\ln \sigma_m$ (guarantees $\sigma_m > 0$ smoothly).
- Contact (self) value: $K(0) = \sum_m a_m$.
- 3D Fourier transform:
  $$\hat{K}(k) = \sum_m a_m (2\pi)^{3/2}\sigma_m^3 \exp\!\left(-\tfrac{1}{2}\sigma_m^2 k^2\right)$$
- Virial kernel:
  $$K_v(k^2) = -2\frac{\partial \hat{K}}{\partial(k^2)} = \sum_m a_m (2\pi)^{3/2}\sigma_m^5 \exp\!\left(-\tfrac{1}{2}\sigma_m^2 k^2\right)$$
- Converting legacy 1.x k-space parameters $(A_m, \beta_m)$:
  `SOGKernel.from_kspace_params(A, beta)` applies
  $a_m = A_m (2\pi\beta_m)^{-3/2}$, $\sigma_m = \sqrt{\beta_m}$.

### Single-hop default ladder (`sog_default_ladder`)

`SOGKernel.from_rcut(r_cut)` initializes:
- $\sigma_0 = r_{\text{cut}} / \text{RCUT\_TO\_SIGMA}$ with $\text{RCUT\_TO\_SIGMA} = 10 / 3.633717409009413 \approx 2.75200265$ (at $r_{\text{cut}} = 6\text{ Å}$, $\sigma_0 = 2.180230\text{ Å}$);
- $b = 1.62976708826776469$, $M = 7$;
- $\sigma_m = \sigma_0 b^m$, $a_m = \sqrt{2/\pi}\ln(b) / \sigma_m$.

Always pass the **single-hop** cutoff $r_{\text{cut}}$, never `r_cut * nlayers`.

### `LESKernel`

$$K(r) = \frac{\mathrm{erf}(\alpha r)}{r}, \quad K(0) = \frac{2\alpha}{\sqrt{\pi}}, \quad \hat{K}(k) = \frac{4\pi e^{-k^2/(4\alpha^2)}}{k^2}$$

Stored as `log_alpha`; uses a 9-term Taylor series for $(\alpha r)^2 < 0.0625$.

## Closed-form self-energy

In periodic cells, dropping $\mathbf{k}=\mathbf{0}$ and subtracting the exact
$i=j, \mathbf{R}=\mathbf{0}$ pair term gives:

$$
E_{\text{periodic}} = k_e \left[ \frac{1}{2V} \sum_{\mathbf{k}\ne\mathbf{0}} \sum_c \hat{K}(k)|\hat\rho_c(\mathbf{k})|^2 - \frac{1}{2} K(0) \sum_{i,c} (q_i^c)^2 \right]
$$

Because $K(0)$ is cell-independent, the self-energy is strictly volume-extensive
and contributes **zero** self virial.

## Grid spacing rule (`sog.v2.grid_rule`)

`grid_rule.spacing(backend, order, sigma_min, k_max, accuracy, force_mode, metric)`
is the **single source of truth** (ported directly from `deepmd-kit-sog`):

- `metric="energy"` (default): uses `ENERGY_RULE` ($|\Delta E|/|E_k|$), giving
  one shared mesh for `ad` and `ik` at a given `accuracy` (default `1e-4`).
- `metric="force"`: uses `FORCE_RULE` (`ad`, where weight differentiation loses
  ~1 order) or `IK_FORCE_RULE` (`ik`, which preserves order $2\nu$).
- For `midtown`, spacing is capped at $0.95\,\sigma_{\min}/(\sqrt{2}\xi)$.
- C++ never re-derives spacing; Python passes `spacing` explicitly to the op.
