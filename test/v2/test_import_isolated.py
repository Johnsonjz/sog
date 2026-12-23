"""``sog.v2`` must be lazy and import-safe without CUDA or the op library."""

import os
import pathlib
import subprocess
import sys

import pytest

pytestmark = pytest.mark.v2


def _run(code: str, env: dict | None = None):
    e = dict(os.environ)
    e.pop("SOG_KS_OP_LIB", None)
    src = str(pathlib.Path(__file__).resolve().parents[2] / "src")
    e["PYTHONPATH"] = src + (os.pathsep + e["PYTHONPATH"] if e.get("PYTHONPATH") else "")
    if env:
        e.update(env)
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=e)


def test_import_sog_exposes_realspace_v2_kernel():
    r = _run(
        "import sog; from sog import SOGKernel, LESKernel, Sog, grid_rule, build_sog, lr_energy; "
        "from sog.v2 import SOGKernel as K2; assert SOGKernel is K2; print('ok')"
    )
    assert r.returncode == 0, r.stderr


def test_v2_imports_without_op_library():
    code = "\n".join(
        [
            "from sog.v2 import SOGKernel, LongRangeSolver, SolverSettings, TraceableLongRangeSolver",
            "import sog.v2.kspace_op as k",
            "assert k.op_available() is False, 'import must not load the op'",
            "try:",
            "    k.load_op_library('/nonexistent/libsog_kspace_op.so')",
            "except k.OpUnavailableError:",
            "    pass",
            "else:",
            "    raise AssertionError('an explicit missing path must raise')",
            "print('ok')",
        ]
    )
    r = _run(code, env={"SOG_KS_OP_LIB": "/nonexistent/libsog_kspace_op.so"})
    assert r.returncode == 0, r.stderr


def test_import_v2_does_not_initialize_cuda():
    r = _run(
        "import torch, sog.v2; "
        "from sog.v2 import SOGKernel, LongRangeSolver, TraceableLongRangeSolver; "
        "assert not torch.cuda.is_initialized(); print('ok')"
    )
    assert r.returncode == 0, r.stderr
