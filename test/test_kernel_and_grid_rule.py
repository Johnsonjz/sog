"""Tests for real-space SOGKernel / LESKernel and single-source-of-truth grid_rule."""

import math

import pytest
import torch

from sog import (
    COULOMB_CONSTANT,
    RCUT_TO_SIGMA,
    SOG_DEFAULT_B,
    SOG_DEFAULT_M,
    BaseInteractionKernel,
    LESKernel,
    SOGKernel,
    grid_rule,
    sog_default_ladder,
)


def test_sog_default_ladder_single_hop_and_coulomb_approx():
    widths, amps = sog_default_ladder(6.0)
    assert len(widths) == SOG_DEFAULT_M
    assert abs(widths[0] - 6.0 / RCUT_TO_SIGMA) < 1e-12
    assert abs(widths[1] / widths[0] - SOG_DEFAULT_B) < 1e-12

    # Default 7-band ladder matches 1/r up to a small nearly constant long-range offset;
    # its radial force -K'(r) = -r * slope matches 1/r^2 accurately at intermediate r,
    # and a 14-band ladder matches 1/r directly.
    k = SOGKernel.from_rcut(6.0, trainable=False)
    r = torch.tensor([6.0, 10.0, 15.0], dtype=torch.float64)
    _, slope = k.evaluate_and_slope(r * r)
    force_approx = -r * slope
    assert torch.allclose(force_approx, 1.0 / (r * r), rtol=0.05)

    k_wide = SOGKernel.from_rcut(6.0, n_gaussian=14, trainable=False)
    val_wide = k_wide.evaluate(r * r)
    assert torch.allclose(val_wide, 1.0 / r, rtol=0.02)


def test_sog_kspace_conversion_roundtrip_and_derivatives():
    k = SOGKernel.from_rcut(6.0, n_gaussian=5, trainable=True)
    amp_k, bw2 = k.to_kspace_params()
    k2 = SOGKernel.from_kspace_params(amp_k.detach(), bw2.detach(), trainable=False)
    assert torch.allclose(k.amplitude.detach(), k2.amplitude.detach(), atol=1e-12, rtol=1e-12)
    assert torch.allclose(k.widths().detach(), k2.widths().detach(), atol=1e-12, rtol=1e-12)

    # Check evaluate_and_slope vs autograd dK/dr / r
    r = torch.tensor([0.5, 2.0, 5.5], dtype=torch.float64, requires_grad=True)
    val, slope = k.evaluate_and_slope(r * r)
    (dr,) = torch.autograd.grad(val.sum(), r)
    assert torch.allclose(slope, dr / r, atol=1e-12, rtol=1e-12)

    # Check kspace_virial = -2 dK_hat / d(k^2)
    k_sq = torch.tensor([0.1, 0.8, 2.5], dtype=torch.float64, requires_grad=True)
    kh = k.kspace(k_sq)
    (dk2,) = torch.autograd.grad(kh.sum(), k_sq)
    assert torch.allclose(k.kspace_virial(k_sq), -2.0 * dk2, atol=1e-11, rtol=1e-11)

    # Check state_dict round-trip and trainable override
    sd = k.to_state_dict()
    k_loaded = BaseInteractionKernel.from_state_dict(sd)
    assert isinstance(k_loaded, SOGKernel)
    assert k_loaded.trainable is True and k_loaded.amplitude.requires_grad is True
    assert torch.allclose(k_loaded.amplitude, k.amplitude, atol=1e-15)
    assert torch.allclose(k_loaded.log_width, k.log_width, atol=1e-15)

    k_frozen = BaseInteractionKernel.from_state_dict(sd, trainable=False)
    assert k_frozen.trainable is False
    assert k_frozen.amplitude.requires_grad is False
    assert k_frozen.log_width.requires_grad is False


def test_les_kernel_taylor_continuity_and_derivatives():
    k = LESKernel(alpha=0.5, trainable=True)
    # Span across the x^2 = 0.0625 Taylor threshold (x = 0.25 -> r = 0.5)
    r = torch.tensor([1e-4, 0.1, 0.4999, 0.5001, 2.0, 8.0], dtype=torch.float64, requires_grad=True)
    val, slope = k.evaluate_and_slope(r * r)
    (dr,) = torch.autograd.grad(val.sum(), r)
    assert torch.allclose(slope, dr / r, atol=1e-10, rtol=1e-10)
    assert abs(val[0].item() - k.contact_value(r).item()) < 1e-6

    k_sq = torch.tensor([0.2, 1.5, 4.0], dtype=torch.float64, requires_grad=True)
    kh = k.kspace(k_sq)
    (dk2,) = torch.autograd.grad(kh.sum(), k_sq)
    assert torch.allclose(k.kspace_virial(k_sq), -2.0 * dk2, atol=1e-11, rtol=1e-11)

    sd = k.to_state_dict()
    k2 = BaseInteractionKernel.from_state_dict(sd)
    assert isinstance(k2, LESKernel)
    assert torch.allclose(k2.log_alpha, k.log_alpha, atol=1e-15)


def test_grid_rule_energy_force_and_ik_laws():
    k = SOGKernel.from_rcut(6.0, trainable=False)
    smin = k.sigma_min()
    kmax = k.kspace_cutoff(1e-8)

    # Default energy metric gives identical spacing for ad and ik
    d_ad = grid_rule.spacing("midtown", 6, smin, kmax, accuracy=1e-4, force_mode="ad", metric="energy")
    d_ik = grid_rule.spacing("midtown", 6, smin, kmax, accuracy=1e-4, force_mode="ik", metric="energy")
    assert d_ad == d_ik

    # Force metric gives a coarser (larger) spacing for ik than ad at the same target
    df_ad = grid_rule.spacing("midtown", 6, smin, kmax, accuracy=1e-4, force_mode="ad", metric="force")
    df_ik = grid_rule.spacing("midtown", 6, smin, kmax, accuracy=1e-4, force_mode="ik", metric="force")
    assert df_ik > df_ad

    # Midtown validity ceiling holds
    ceil_6 = 0.95 * smin / (math.sqrt(2.0) * grid_rule.CUBES2_XI[6])
    d_loose = grid_rule.spacing("midtown", 6, smin, kmax, accuracy=1.0, metric="energy")
    assert d_loose <= ceil_6 + 1e-12

    with pytest.raises(ValueError):
        grid_rule.spacing("bspline", 6, smin, kmax, force_mode="ik", metric="force")
