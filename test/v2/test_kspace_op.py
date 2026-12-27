"""Live CUDA tests for ``sogkspace::latent_charge_sum`` synced from ``deepmd-kit-sog``.

Exercises:
* Non-periodic tiled O(N)-memory ``direct_sum`` (SOG & LES, multi-channel, charged)
* Periodic ``bspline``, ``midtown`` (CubeS2 order 4/6, Form A), ``quads`` (order 4/6)
* ``force_mode="ad"`` and ``force_mode="ik"``
* Triclinic cells
* 100% CUDA Graph Capture & Replay under variable-cell NPT (pinned CPU box)
"""

import pytest
import torch

from sog import Sog
from sog.v2 import LongRangeSolver, SolverSettings, kspace_op

from _helpers import make_kernel, make_les_kernel, make_system, op_ready

pytestmark = [
    pytest.mark.v2,
    pytest.mark.torch_op,
    pytest.mark.skipif(not op_ready(), reason="sogkspace op library / CUDA not available"),
]


def test_schema_and_cpu_reference_registered():
    assert hasattr(torch.ops.sogkspace, "latent_charge_sum")
    schema = str(torch.ops.sogkspace.latent_charge_sum.default._schema)
    assert "latent_charge_sum" in schema and "mesh_backend" in schema and "force_mode" in schema


@pytest.mark.parametrize("kernel_kind", ["sog", "les"])
def test_cuda_nonperiodic_direct_sum_matches_cpu_reference(kernel_kind):
    k = make_kernel(6.0, n_gaussian=6) if kernel_kind == "sog" else make_les_kernel(0.5)
    q, pos, _ = make_system(n=48, L=12.0, seed=10, channels=2, neutral=False)
    mask = torch.arange(48) < 40
    n_node = torch.tensor([48], dtype=torch.int64)
    qtot = torch.tensor([0.75], dtype=torch.float64)

    ref = kspace_op.latent_charge_sum(
        pos, q, mask, n_node, qtot, k, channel=0, box=None
    )
    gpu = kspace_op.latent_charge_sum(
        pos.cuda(), q.cuda(), mask.cuda(), n_node.cuda(), qtot.cuda(), k, channel=0, box=None
    )

    for a, b, tol in zip(gpu, ref, [1e-4, 2e-4, 2e-4, 2e-4, 5e-4]):
        diff = (a.cpu().double() - b.double()).abs().max().item()
        scale = max(b.double().abs().max().item(), 1.0)
        assert diff / scale < tol, f"{kernel_kind} direct_sum mismatch: rel={diff/scale:.2e}"


@pytest.mark.parametrize(
    "mesh_backend,order,force_mode",
    [
        ("bspline", 6, "ad"),
        ("midtown", 4, "ad"),
        ("midtown", 6, "ad"),
        ("midtown", 6, "ik"),
        ("quads", 4, "ad"),
        ("quads", 6, "ik"),
    ],
)
def test_cuda_periodic_backends_match_direct_reference(mesh_backend, order, force_mode):
    k = make_kernel(6.0, n_gaussian=5)
    q, pos, box = make_system(n=48, L=13.0, seed=11, channels=1, neutral=False)
    sog_ref = Sog(kernel=k, mode="direct", kspace_tolerance=1e-8, charge_neutral=True)
    r_ref = pos.clone().requires_grad_(True)
    c_ref = box.reshape(1, 3, 3).clone().requires_grad_(True)
    q_ref = q.clone().requires_grad_(True)
    out_ref = sog_ref(positions=r_ref, cell=c_ref, latent_charges=q_ref, compute_force=True, compute_virial=True)
    (dq_ref,) = torch.autograd.grad(out_ref["E_lr"].sum(), q_ref)

    solver = LongRangeSolver(
        k,
        settings=SolverSettings(
            mesh_backend=mesh_backend,
            force_mode=force_mode,
            order=order,
            accuracy=1e-4,
            accuracy_metric="force",
            channel=0,
        ),
        backend="op",
    )
    sol = solver.solve(pos.cuda(), q.cuda(), box=box)

    e_op = sol.energy().cpu().item()
    e_ref = out_ref["E_lr"].item()
    assert abs(e_op - e_ref) / max(abs(e_ref), 1e-6) < 2e-3, f"{mesh_backend}/{order}/{force_mode}: E {e_op} vs {e_ref}"

    df = (sol.force.cpu().double() - out_ref["forces"]).abs().max().item()
    assert df / out_ref["forces"].abs().max().item() < 5e-3

    ddq = (sol.charge_gradient.cpu().double() - dq_ref).abs().max().item()
    assert ddq / dq_ref.abs().max().item() < 5e-3

    dv = (sol.virial.cpu().double().reshape(3, 3) - out_ref["virial"][0]).abs().max().item()
    assert dv / max(out_ref["virial"][0].abs().max().item(), 1.0) < 5e-3


@pytest.mark.parametrize("mesh_backend", ["bspline", "midtown"])
def test_cuda_triclinic_cell_matches_direct_reference(mesh_backend):
    k = make_kernel(6.0, n_gaussian=5)
    q, pos, box = make_system(n=36, L=12.0, seed=12, channels=1, neutral=False, triclinic=True)

    sog_ref = Sog(kernel=k, mode="direct", kspace_tolerance=1e-8, charge_neutral=True)
    r_ref = pos.clone().requires_grad_(True)
    c_ref = box.reshape(1, 3, 3).clone().requires_grad_(True)
    out_ref = sog_ref(positions=r_ref, cell=c_ref, latent_charges=q, compute_force=True, compute_virial=True)

    solver = LongRangeSolver(
        k,
        settings=SolverSettings(
            mesh_backend=mesh_backend, order=6, accuracy=1e-4, accuracy_metric="force", channel=0
        ),
        backend="op",
    )
    sol = solver.solve(pos.cuda(), q.cuda(), box=box)

    e_rel = abs(sol.energy().cpu().item() - out_ref["E_lr"].item()) / max(abs(out_ref["E_lr"].item()), 1e-6)
    assert e_rel < 5e-3, f"{mesh_backend} triclinic E rel={e_rel:.2e}"
    f_rel = (sol.force.cpu().double() - out_ref["forces"]).abs().max().item() / out_ref["forces"].abs().max().item()
    assert f_rel < 1e-2, f"{mesh_backend} triclinic F rel={f_rel:.2e}"


def test_cuda_npt_variable_cell_cuda_graph_replay():
    """Verify 100% CUDA Graph Capture & Replay under variable-cell NPT (pinned box)."""
    k = make_kernel(6.0, n_gaussian=5)
    q, pos, box_base = make_system(n=64, L=14.0, seed=15, channels=1, neutral=True)
    solver = LongRangeSolver(
        k,
        settings=SolverSettings(mesh_backend="midtown", order=6, accuracy=1e-4, channel=0),
        backend="op",
    )

    pos_d = pos.cuda().contiguous()
    q_d = q.cuda().to(torch.float32).contiguous()
    mask_d = torch.ones(64, dtype=torch.bool, device="cuda")
    n_node_d = torch.tensor([64], dtype=torch.int64, device="cuda")
    qtot_d = torch.zeros(1, dtype=torch.float64, device="cuda")
    box_pinned = box_base.clone().pin_memory()
    spacing = solver.mesh_spacing()

    # Mandatory eager warmup before CUDA graph capture.
    torch.cuda.synchronize()
    _ = kspace_op.latent_charge_sum(
        pos_d, q_d, mask_d, n_node_d, qtot_d, k,
        channel=0, box=box_pinned, order=6, spacing=spacing, mesh_backend="midtown",
    )
    torch.cuda.synchronize()

    # Capture CUDA graph on a side stream.
    stream = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(g, stream=stream):
            ae_g, dq_g, f_g, av_g, vir_g = kspace_op.latent_charge_sum(
                pos_d, q_d, mask_d, n_node_d, qtot_d, k,
                channel=0, box=box_pinned, order=6, spacing=spacing, mesh_backend="midtown",
            )
    stream.synchronize()

    # Mutate box in place (NPT anisotropic fluctuation within the same mesh size bucket)
    for scale in ([1.004, 0.996, 1.002], [0.997, 1.003, 0.998]):
        new_box = torch.diag(torch.tensor([14.0 * s for s in scale], dtype=torch.float64)).reshape(1, 9)
        box_pinned.copy_(new_box)
        g.replay()
        torch.cuda.synchronize()
        e_graph = ae_g.sum().cpu().item()
        f_graph = f_g.cpu().clone()

        # Compare against fresh eager evaluation at the mutated cell
        ae_e, _, f_e, _, _ = kspace_op.latent_charge_sum(
            pos_d, q_d, mask_d, n_node_d, qtot_d, k,
            channel=0, box=new_box.clone(), order=6, spacing=spacing, mesh_backend="midtown",
        )
        assert abs(e_graph - ae_e.sum().cpu().item()) / max(abs(e_graph), 1.0) < 1e-6
        assert torch.allclose(f_graph, f_e.cpu(), atol=1e-5, rtol=1e-5)


def test_long_range_solver_default_spacing_cuda_graph_and_make_fx_no_poison():
    """Regression tests for two issues caught during real MACE blind porting:
    1) LongRangeSolver(settings.spacing=None).solve() must NOT do GPU->CPU .item()
       inside CUDA Graph Capture or symbolic make_fx.
    2) Symbolic make_fx before any eager call on a fresh kernel must NOT poison
       kernel._sog_op_args_cache with a FakeTensor.
    """
    from sog.v2.export import trace_with_make_fx

    # 1) Fresh kernel traced symbolically BEFORE any eager call
    k_fresh = make_kernel(6.0, n_gaussian=5).cuda()
    q, pos, box = make_system(n=32, L=13.0, seed=21, channels=1, neutral=True)
    pos_d = pos.cuda().contiguous()
    q_d = q.cuda().to(torch.float32).contiguous()
    mask_d = torch.ones(32, dtype=torch.bool, device="cuda")
    n_node_d = torch.tensor([32], dtype=torch.int64, device="cuda")
    qtot_d = torch.zeros(1, dtype=torch.float64, device="cuda")
    box_pinned = box.clone().pin_memory()

    # Symbolic make_fx on raw kspace_op.latent_charge_sum with spacing=None before eager
    traced = trace_with_make_fx(
        lambda r, c, m, nf, qt, b: kspace_op.latent_charge_sum(
            r, c, m, nf, qt, k_fresh, channel=0, box=b, order=6,
            spacing=None, mesh_backend="midtown",
        ),
        (pos_d, q_d, mask_d, n_node_d, qtot_d, box_pinned),
        tracing_mode="symbolic",
    )

    # Subsequent eager call on the same kernel must NOT see a poisoned FakeTensor cache
    eager_out = kspace_op.latent_charge_sum(
        pos_d, q_d, mask_d, n_node_d, qtot_d, k_fresh,
        channel=0, box=box_pinned, order=6, spacing=None, mesh_backend="midtown",
    )
    with torch.no_grad():
        traced_out = traced(pos_d, q_d, mask_d, n_node_d, qtot_d, box_pinned)
    assert torch.allclose(traced_out[0], eager_out[0], atol=1e-12)

    # 2) LongRangeSolver with settings.spacing=None inside CUDA Graph Capture
    k_graph = make_kernel(6.0, n_gaussian=5).cuda()
    solver = LongRangeSolver(
        k_graph,
        settings=SolverSettings(mesh_backend="midtown", order=6, spacing=None, channel=0),
        backend="op",
    )
    # Warmup eager once
    torch.cuda.synchronize()
    _ = solver.solve(pos_d, q_d, box=box_pinned, node_mask=mask_d, n_node_per_frame=n_node_d, total_charge=qtot_d)
    torch.cuda.synchronize()

    # Capture LongRangeSolver.solve() directly (no host .item() sync!)
    stream = torch.cuda.Stream()
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        with torch.cuda.graph(cg, stream=stream):
            sol_g = solver.solve(
                pos_d, q_d, box=box_pinned, node_mask=mask_d,
                n_node_per_frame=n_node_d, total_charge=qtot_d,
            )
    stream.synchronize()
    cg.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(sol_g.energy()).all()
