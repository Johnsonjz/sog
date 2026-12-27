"""Tests for SOG 2.0 training head (Sog + LongRangeTrainingSolver)."""

import pytest
import torch

from sog import (
    COULOMB_CONSTANT,
    ChargeConstraint,
    LESKernel,
    SOGKernel,
    Sog,
    build_sog,
    lr_energy,
    validate_batch,
)


def test_realspace_matches_coulomb_and_large_box_periodic_limit():
    """Real-space SOG energy must match 1/r and the large-box periodic limit."""
    model = build_sog(r_cut=6.0, n_gaussian=12, width_ratio=2.0, trainable_kernel=False)
    r = torch.tensor([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], dtype=torch.float64)
    q = torch.tensor([[1.0], [-1.0]], dtype=torch.float64)

    e_real = model(positions=r, cell=None, latent_charges=q)["E_lr"].item()
    e_coul = -COULOMB_CONSTANT / 5.0
    assert abs(e_real - e_coul) / abs(e_coul) < 0.05

    cell = torch.eye(3, dtype=torch.float64).unsqueeze(0) * 60.0
    e_per = model(positions=r, cell=cell, latent_charges=q)["E_lr"].item()
    assert abs(e_real - e_per) / abs(e_real) < 1e-2


def test_realspace_self_toggle_chunking_and_fd_forces_virial():
    torch.manual_seed(7)
    k = SOGKernel.from_rcut(6.0, n_gaussian=5, trainable=False)
    m_rm = Sog(kernel=k, remove_self_interaction=True)
    m_keep = Sog(kernel=k, remove_self_interaction=False)
    m_chunk = Sog(kernel=k, remove_self_interaction=True, realspace_chunk_size=3)

    r = torch.rand(10, 3, dtype=torch.float64) * 8.0
    q = torch.randn(10, 2, dtype=torch.float64)

    out_rm = m_rm(
        positions=r.clone().requires_grad_(True),
        cell=None,
        latent_charges=q,
        compute_force=True,
        compute_virial=True,
    )
    out_keep = m_keep(positions=r, cell=None, latent_charges=q)
    out_chunk = m_chunk(positions=r, cell=None, latent_charges=q)

    # Chunked exact parity
    assert torch.allclose(out_rm["E_lr"], out_chunk["E_lr"], atol=1e-12, rtol=1e-12)

    # Self-interaction shift == 0.5 * k_e * K(0) * sum(q^2)
    expected_self = 0.5 * COULOMB_CONSTANT * k.contact_value(q).item() * (q * q).sum().item()
    assert abs((out_keep["E_lr"].item() - out_rm["E_lr"].item()) - expected_self) < 1e-10

    # Force matches finite difference
    eps = 1e-6
    rp, rm = r.clone(), r.clone()
    rp[1, 2] += eps
    rm[1, 2] -= eps
    fd = -(m_rm(positions=rp, cell=None, latent_charges=q)["E_lr"].item()
           - m_rm(positions=rm, cell=None, latent_charges=q)["E_lr"].item()) / (2.0 * eps)
    assert abs(out_rm["forces"][1, 2].item() - fd) < 1e-7

    # Non-periodic virial == sum F (x) r
    assert torch.allclose(
        out_rm["virial"][0], torch.einsum("ic,id->cd", out_rm["forces"], r), atol=1e-11
    )


def test_periodic_direct_vs_pme_and_triclinic_virial_fd():
    torch.manual_seed(13)
    k = SOGKernel.from_rcut(6.0, n_gaussian=5, trainable=False)
    m_dir = Sog(kernel=k, mode="direct", kspace_tolerance=1e-8)
    m_pme = Sog(kernel=k, mode="pme", pme_order=6, pme_accuracy=1e-5)

    cell = torch.tensor(
        [[11.0, 0.0, 0.0], [1.1, 10.5, 0.0], [0.5, 0.8, 10.2]], dtype=torch.float64
    ).unsqueeze(0)
    frac = torch.rand(16, 3, dtype=torch.float64)
    r = frac @ cell[0]
    q = torch.randn(16, 2, dtype=torch.float64)
    q = q - q.mean(dim=0, keepdim=True)

    out_dir = m_dir(
        positions=r.clone().requires_grad_(True),
        cell=cell.clone().requires_grad_(True),
        latent_charges=q,
        compute_force=True,
        compute_virial=True,
    )
    out_pme = m_pme(
        positions=r.clone().requires_grad_(True),
        cell=cell.clone().requires_grad_(True),
        latent_charges=q,
        compute_force=True,
        compute_virial=True,
    )

    # Direct vs smooth PME energy/force/virial agreement on a triclinic cell
    assert abs(out_dir["E_lr"].item() - out_pme["E_lr"].item()) / abs(out_dir["E_lr"].item()) < 5e-4
    assert torch.allclose(out_dir["forces"], out_pme["forces"], rtol=5e-3, atol=5e-3)
    assert torch.allclose(out_dir["virial"], out_pme["virial"], rtol=5e-3, atol=5e-3)

    # Affine strain virial check W_ab = -dE/d eps_ab at fixed fractional coords
    eps = 1e-6
    for a, b in [(0, 0), (0, 1), (2, 1)]:
        eye = torch.eye(3, dtype=torch.float64)
        ep = eye.clone(); ep[a, b] += eps
        em = eye.clone(); em[a, b] -= eps
        cp = (cell[0] @ ep.transpose(0, 1)).unsqueeze(0)
        cm = (cell[0] @ em.transpose(0, 1)).unsqueeze(0)
        e_p = m_dir(positions=frac @ cp[0], cell=cp, latent_charges=q)["E_lr"].item()
        e_m = m_dir(positions=frac @ cm[0], cell=cm, latent_charges=q)["E_lr"].item()
        fd_w = -(e_p - e_m) / (2.0 * eps)
        assert abs(out_dir["virial"][0, a, b].item() - fd_w) < 1e-5


def test_batched_mixed_noncontiguous_and_charge_constraint_grads():
    torch.manual_seed(21)
    sog = build_sog(
        r_cut=6.0,
        n_channels=2,
        trainable_kernel=True,
        constraint=ChargeConstraint(channel=0, neutral=True),
    )
    r = (torch.rand(10, 3, dtype=torch.float64) * 10.0).requires_grad_(True)
    q = torch.randn(10, 2, dtype=torch.float64, requires_grad=True)
    cell = torch.stack([
        torch.eye(3, dtype=torch.float64) * 10.0,
        torch.eye(3, dtype=torch.float64) * 11.0,
    ])
    batch = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])

    e = lr_energy(sog, r, cell, q, batch=batch, total_charge=torch.tensor([1.0, -0.5]))
    assert e.shape == (2,)
    e.sum().backward()
    assert r.grad is not None and torch.isfinite(r.grad).all()
    assert q.grad is not None and torch.isfinite(q.grad).all()
    assert sog.kernel.amplitude.grad is not None and torch.isfinite(sog.kernel.amplitude.grad).all()
    assert sog.kernel.log_width.grad is not None and torch.isfinite(sog.kernel.log_width.grad).all()

    # Non-contiguous batch must match canonical per-frame evaluation
    perm = torch.tensor([0, 4, 1, 5, 2, 6, 3, 7, 8, 9])
    e_perm = sog(positions=r.detach()[perm], cell=cell, latent_charges=q.detach()[perm],
                 batch=batch[perm], total_charge=torch.tensor([1.0, -0.5]))["E_lr"]
    assert torch.allclose(e.detach(), e_perm, atol=1e-12, rtol=1e-12)

    with pytest.raises(ValueError):
        validate_batch(batch[perm], 10)


def test_les_kernel_training_realspace_and_periodic():
    k = LESKernel(alpha=0.4, trainable=True)
    m = Sog(kernel=k, mode="direct", kspace_tolerance=1e-8)
    r = torch.tensor([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
    q = torch.tensor([[1.0], [-1.0]], dtype=torch.float64)
    e_real = m(positions=r, cell=None, latent_charges=q)["E_lr"]
    cell = torch.eye(3, dtype=torch.float64).unsqueeze(0) * 50.0
    e_per = m(positions=r, cell=cell, latent_charges=q)["E_lr"]
    assert abs(e_real.item() - e_per.item()) / abs(e_real.item()) < 1e-2
    e_real.backward()
    assert k.log_alpha.grad is not None


def test_validate_batch_none_respects_device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    b = validate_batch(None, 8, device=torch.device("cuda"))
    assert b.is_cuda and b.shape == (8,)

    sog = build_sog(r_cut=6.0, n_channels=1, trainable_kernel=False).cuda()
    r = torch.rand(8, 3, dtype=torch.float64, device="cuda") * 10.0
    q = torch.randn(8, 1, dtype=torch.float64, device="cuda")
    e = lr_energy(sog, positions=r, cell=None, latent_charges=q, batch=None)
    assert e.is_cuda and e.shape == (1,) and torch.isfinite(e).all()
