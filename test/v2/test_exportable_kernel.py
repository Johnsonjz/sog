"""Pure-PyTorch TraceableLongRangeSolver: analytic derivatives and make_fx."""

import pytest
import torch

from sog import Sog
from sog.v2 import TraceableLongRangeSolver

from _helpers import make_kernel, make_system

pytestmark = pytest.mark.v2


@pytest.mark.parametrize("triclinic", [False, True])
def test_periodic_analytic_matches_training_autograd(triclinic):
    k = make_kernel(r_cut=6.0, n_gaussian=5)
    q, pos, box = make_system(n=24, L=11.0, seed=1, channels=2, neutral=False, triclinic=triclinic)
    cell = box.reshape(1, 3, 3)

    solver = TraceableLongRangeSolver.from_kernel(k, box_size_max=13.0, channel=0)
    ae, dq, force, av, vir = solver.solve(pos, q, box=box, detach=True)

    # Compare against training Sog autograd (exact same physics + constraint)
    sog = Sog(kernel=k, mode="direct", kspace_tolerance=1e-8, charge_neutral=True, constrained_channel=0)
    r1 = pos.clone().requires_grad_(True)
    c1 = cell.clone().requires_grad_(True)
    q1 = q.clone().requires_grad_(True)
    out = sog(positions=r1, cell=c1, latent_charges=q1, compute_force=True, compute_virial=True)
    (gq_ref,) = torch.autograd.grad(out["E_lr"].sum(), q1)

    assert torch.allclose(ae.sum(), out["E_lr"].sum(), atol=1e-9, rtol=1e-9)
    assert torch.allclose(dq, gq_ref, atol=1e-9, rtol=1e-9)
    assert torch.allclose(force, out["forces"], atol=1e-9, rtol=1e-9)
    assert torch.allclose(vir.reshape(3, 3), out["virial"][0], atol=1e-8, rtol=1e-8)
    assert torch.allclose(av.sum(dim=0, keepdim=True), vir, atol=1e-10, rtol=1e-10)


def test_nonperiodic_analytic_matches_training_autograd():
    k = make_kernel(r_cut=6.0, n_gaussian=5)
    q, pos, _ = make_system(n=20, L=10.0, seed=2, channels=2, neutral=False)

    solver = TraceableLongRangeSolver.from_kernel(k, nk=4, channel=0)
    ae, dq, force, av, vir = solver.solve(pos, q, box=None, detach=True)

    sog = Sog(kernel=k, charge_neutral=True, constrained_channel=0)
    r1 = pos.clone().requires_grad_(True)
    q1 = q.clone().requires_grad_(True)
    out = sog(positions=r1, cell=None, latent_charges=q1, compute_force=True, compute_virial=True)
    (gq_ref,) = torch.autograd.grad(out["E_lr"].sum(), q1)

    assert torch.allclose(ae.sum(), out["E_lr"].sum(), atol=1e-10, rtol=1e-10)
    assert torch.allclose(dq, gq_ref, atol=1e-10, rtol=1e-10)
    assert torch.allclose(force, out["forces"], atol=1e-10, rtol=1e-10)
    assert torch.allclose(vir.reshape(3, 3), out["virial"][0], atol=1e-10, rtol=1e-10)


def test_make_fx_traceable_periodic_and_nonperiodic():
    from torch.fx.experimental.proxy_tensor import make_fx

    k = make_kernel(r_cut=6.0, n_gaussian=4)
    solver = TraceableLongRangeSolver.from_kernel(k, box_size_max=12.0, channel=0)
    q, pos, box = make_system(n=12, L=10.0, seed=3)

    traced_per = make_fx(lambda r, qq, b: solver.solve(r, qq, box=b), tracing_mode="symbolic")(pos, q, box)
    traced_non = make_fx(lambda r, qq: solver.solve(r, qq, box=None), tracing_mode="symbolic")(pos, q)
    with torch.no_grad():
        for a, b in zip(traced_per(pos, q, box), solver.solve(pos, q, box=box)):
            assert torch.allclose(a, b, atol=1e-10)
        for a, b in zip(traced_non(pos, q), solver.solve(pos, q, box=None)):
            assert torch.allclose(a, b, atol=1e-10)
