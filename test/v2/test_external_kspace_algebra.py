"""LongRangeSolver algebra: fused_seed, constraint VJP, and eager_efv vs FD."""

import pytest
import torch

from sog.v2 import LongRangeSolver, SolverSettings, vir9_to_3x3, vir9_to_lammps6

from _helpers import make_kernel, make_system

pytestmark = pytest.mark.v2


def test_virial_conversions():
    m = torch.tensor([[1.0, 4.0, 5.0, 4.0, 2.0, 6.0, 5.0, 6.0, 3.0]])
    assert vir9_to_lammps6(m).tolist() == [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]
    assert vir9_to_3x3(m).shape == (1, 3, 3)


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("total_q", [0.0, 1.5])
def test_eager_efv_conservative_force_matches_fd(periodic, total_q):
    """Differentiating fused_seed = sum(charge_gradient * q_raw) reproduces exact conservative force."""
    k = make_kernel(r_cut=6.0, n_gaussian=5)
    solver = LongRangeSolver(
        k, settings=SolverSettings(channel=0), backend="reference"
    )
    _, pos0, box = make_system(n=18, L=11.0, seed=4, triclinic=periodic)
    box_arg = box if periodic else None
    qtot = torch.tensor([total_q], dtype=torch.float64)

    g = torch.Generator().manual_seed(9)
    W = torch.randn(3, 2, generator=g, dtype=torch.float64)

    def charges(r):
        # Deliberately non-zero mean raw charges -> exercises constraint VJP!
        return r @ W + torch.tensor([[0.7, -0.3]], dtype=torch.float64)

    p = pos0.clone().requires_grad_(True)
    out = solver.eager_efv(p, charges(p), box=box_arg, total_charge=qtot)

    def energy_at(r):
        return solver.solve(r, charges(r), box=box_arg, total_charge=qtot).energy().item()

    eps = 1e-6
    for idx in (0, 5, 11):
        for axis in (0, 2):
            dp = torch.zeros_like(pos0)
            dp[idx, axis] = eps
            fd = -(energy_at(pos0 + dp) - energy_at(pos0 - dp)) / (2.0 * eps)
            assert abs(out["force"][idx, axis].item() - fd) < 1e-5


def test_ghost_mask_zeroes_ghost_energy_and_gradient():
    k = make_kernel(r_cut=6.0, n_gaussian=4)
    solver = LongRangeSolver(k, backend="reference")
    q, pos, box = make_system(n=20, L=11.0, seed=5, neutral=False)
    mask = torch.arange(20) < 15
    q[15:] = 99.0  # junk ghost charges
    sol = solver.solve(pos, q, box=box, node_mask=mask)
    assert sol.atom_energy[15:].abs().max().item() == 0.0
    assert sol.charge_gradient[15:].abs().max().item() == 0.0
