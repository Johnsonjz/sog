import torch

from sog import Sog


def test_force_matches_fd_in_realspace():
    torch.manual_seed(11)

    model = Sog(
        {
            "use_atomwise": False,
            "use_nufft": False,
            "remove_self_interaction": True,
            "trainable_kernel": False,
        }
    )

    r = torch.rand(6, 3, dtype=torch.float64)
    q = torch.rand(6, dtype=torch.float64) - 0.5
    q = q - q.mean()

    # The non-periodic real-space path has no analytic derivatives; forces come
    # from autograd, so the positions must carry grad.
    out = model(
        positions=r.clone().requires_grad_(True),
        cell=None,
        latent_charges=q,
        compute_energy=True,
        compute_force=True,
    )
    force = out["forces"]
    assert force is not None

    eps = 1e-6
    r_p = r.clone()
    r_m = r.clone()
    r_p[0, 0] += eps
    r_m[0, 0] -= eps

    e_p = model(
        positions=r_p,
        cell=None,
        latent_charges=q,
        compute_energy=True,
        compute_force=False,
    )["E_lr"]
    e_m = model(
        positions=r_m,
        cell=None,
        latent_charges=q,
        compute_energy=True,
        compute_force=False,
    )["E_lr"]

    assert e_p is not None and e_m is not None
    fd = -((e_p[0] - e_m[0]) / (2.0 * eps))

    assert torch.allclose(force[0, 0], fd, rtol=1e-6, atol=1e-8)


def test_realspace_matches_coulomb_and_large_box_periodic_limit():
    """Real-space SOG kernel must match (2π bw²)^(-3/2) inverse FT and 1/r."""
    model = Sog(
        {
            "use_atomwise": False,
            "r_cut": 6.0,
            "m": 12,
            "b": 2.0,
            "remove_self_interaction": True,
            "trainable_kernel": False,
        }
    )
    r = torch.tensor([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], dtype=torch.float64)
    q = torch.tensor([1.0, -1.0], dtype=torch.float64)

    e_real = model(positions=r, cell=None, latent_charges=q)["E_lr"].item()
    e_coulomb = -14.3996454784255 / 5.0
    assert abs(e_real - e_coulomb) / abs(e_coulomb) < 2e-2

    # Periodic direct k-sum on a large box must converge to the real-space value.
    cell = torch.eye(3, dtype=torch.float64).unsqueeze(0) * 60.0
    e_periodic = model(positions=r, cell=cell, latent_charges=q)["E_lr"].item()
    assert abs(e_real - e_periodic) / abs(e_real) < 1e-2


def test_realspace_respects_remove_self_interaction_and_virial():
    """Toggle remove_self_interaction and compute position virial when cell=None."""
    from sog.module._self import self_diag

    cfg = {
        "use_atomwise": False,
        "r_cut": 6.0,
        "m": 6,
        "b": 2.0,
        "trainable_kernel": False,
    }
    m_rm = Sog({**cfg, "remove_self_interaction": True})
    m_keep = Sog({**cfg, "remove_self_interaction": False})

    r = torch.tensor([[0.0, 0.0, 0.0], [3.5, 1.2, -0.8]], dtype=torch.float64)
    q = torch.tensor([0.7, -0.7], dtype=torch.float64)

    out_rm = m_rm(
        positions=r.clone().requires_grad_(True),
        cell=None,
        latent_charges=q,
        compute_force=True,
        compute_virial=True,
    )
    out_keep = m_keep(positions=r, cell=None, latent_charges=q)

    amp = m_rm.gaussian.amp.detach().double()
    bw2 = m_rm.gaussian._bw2().detach().double()
    expected_self = (q * q).sum().item() * self_diag(amp, bw2).item() * m_rm.norm_factor
    assert abs((out_keep["E_lr"].item() - out_rm["E_lr"].item()) - expected_self) < 1e-10

    expected_virial = torch.einsum("ic,id->cd", out_rm["forces"], r)
    assert out_rm["virial"] is not None
    assert torch.allclose(out_rm["virial"][0], expected_virial, atol=1e-10, rtol=1e-10)


def test_cubes2_compute_dq_matches_fd():
    """compute_cubes2_fft(..., compute_dq=True) must match finite-difference dE/dq."""
    from sog.module.cubes2_fft import compute_cubes2_fft
    from sog.module.cubes2_spline import XI_4

    torch.manual_seed(3)
    m = Sog({"use_atomwise": False, "r_cut": 5.0, "trainable_kernel": False})
    r = torch.rand(6, 3, dtype=torch.float64) * 10.0
    q = torch.randn(6, dtype=torch.float64)
    q = q - q.mean()
    cell = torch.eye(3, dtype=torch.float64) * 10.0
    amp = m.gaussian.amp.detach().double()
    bw2 = m.gaussian._bw2().detach().double()

    res = compute_cubes2_fft(
        q, r, cell, amp, bw2,
        volume=torch.tensor(1000.0, dtype=torch.float64),
        diag_sum=torch.tensor(0.0, dtype=torch.float64),
        cubes2_phi_max=0.1, r_c=5.0, b=2.0, xi=XI_4, order=4,
        norm_factor=14.3996454784255, compute_dq=True,
    )
    eps = 1e-6
    qp = q.clone(); qp[0] += eps
    qm = q.clone(); qm[0] -= eps
    ep = compute_cubes2_fft(
        qp, r, cell, amp, bw2,
        volume=torch.tensor(1000.0, dtype=torch.float64),
        diag_sum=torch.tensor(0.0, dtype=torch.float64),
        cubes2_phi_max=0.1, r_c=5.0, b=2.0, xi=XI_4, order=4,
        norm_factor=14.3996454784255,
    )["energy"]
    em = compute_cubes2_fft(
        qm, r, cell, amp, bw2,
        volume=torch.tensor(1000.0, dtype=torch.float64),
        diag_sum=torch.tensor(0.0, dtype=torch.float64),
        cubes2_phi_max=0.1, r_c=5.0, b=2.0, xi=XI_4, order=4,
        norm_factor=14.3996454784255,
    )["energy"]
    fd_dq0 = (ep - em) / (2.0 * eps)
    assert torch.allclose(res["dq"][0], fd_dq0, rtol=1e-5, atol=1e-5)


def test_multichannel_charge_neutral_lambda_and_noncontiguous_batch():
    """Batched direct path must match loop for multi-channel penalty and non-contiguous batch."""
    torch.manual_seed(5)
    r = torch.rand(8, 3, dtype=torch.float64) * 10.0
    q = torch.randn(8, 2, dtype=torch.float64)
    cell = torch.eye(3, dtype=torch.float64).unsqueeze(0).expand(2, 3, 3).clone() * 10.0
    batch = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])

    m = Sog(
        {
            "use_atomwise": False,
            "r_cut": 5.0,
            "charge_neutral_lambda": 10.0,
            "trainable_kernel": False,
        }
    )
    e_bat = m(positions=r, cell=cell, latent_charges=q, batch=batch)["E_lr"]
    m.gaussian._enable_batched_direct = False
    e_loop = m(positions=r, cell=cell, latent_charges=q, batch=batch)["E_lr"]
    m.gaussian._enable_batched_direct = True
    assert torch.allclose(e_bat, e_loop, rtol=1e-12, atol=1e-12)

    # Interleaved mixed-nloc batch must not corrupt frames.
    batch_interleaved = torch.tensor([0, 1, 0, 1, 0, 1, 1, 1])
    e_inter = m(positions=r, cell=cell, latent_charges=q, batch=batch_interleaved)["E_lr"]
    m.gaussian._enable_batched_direct = False
    e_inter_loop = m(positions=r, cell=cell, latent_charges=q, batch=batch_interleaved)["E_lr"]
    assert torch.allclose(e_inter, e_inter_loop, rtol=1e-12, atol=1e-12)
