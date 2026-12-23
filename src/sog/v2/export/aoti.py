"""AOTInductor ``.pt2`` compilation and loading helpers for SOG 2.0 (PyTorch >= 2.6)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

DEFAULT_INDUCTOR_OPTIONS = {
    "assert_indirect_indexing": False,
    "scalar_asserts": False,
    "size_asserts": False,
}


def default_inductor_configs(*, cuda: bool = False) -> dict[str, Any]:
    """Return the Inductor options an SOG artifact should be compiled with."""
    cfg = dict(DEFAULT_INDUCTOR_OPTIONS)
    if cuda:
        cfg["realize_opcount_threshold"] = 0
    return cfg


def filter_inductor_configs(cfg: dict[str, Any]) -> dict[str, Any]:
    """Drop keys unknown to the installed PyTorch Inductor config."""
    try:
        from torch._inductor import config as _cfg

        known = set(_cfg.get_config_copy().keys())
    except Exception:  # pragma: no cover
        return dict(cfg)
    return {k: v for k, v in cfg.items() if k in known}


def compile_artifact(
    exported: torch.export.ExportedProgram,
    package_path: str | os.PathLike,
    *,
    sample_inputs: Optional[Sequence[torch.Tensor]] = None,
    inductor_configs: Optional[dict[str, Any]] = None,
    cuda: bool = False,
) -> bytes:
    """Compile ``exported`` into an AOTInductor ``.pt2`` package and return its bytes."""
    del sample_inputs
    from torch._inductor import aoti_compile_and_package

    path = Path(package_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = (
        default_inductor_configs(cuda=cuda)
        if inductor_configs is None
        else dict(inductor_configs)
    )
    cfg = filter_inductor_configs(cfg)
    aoti_compile_and_package(exported, package_path=str(path), inductor_configs=cfg)
    return path.read_bytes()


def load_package(path: str | os.PathLike):
    """Load an AOTInductor ``.pt2`` package."""
    from torch._inductor import aoti_load_package

    return aoti_load_package(str(path))


def check_toolchain() -> list[str]:
    """Return human-readable warnings about the AOTI compile environment."""
    problems: list[str] = []
    cxx = os.environ.get("CXX", "")
    if cxx and any(tag in Path(cxx).name for tag in ("mpiCC", "mpicxx", "mpic++")):
        problems.append(
            f"CXX={cxx} is an MPI compiler wrapper; use plain g++ for AOTI compilation."
        )
    gcc = shutil.which("g++")
    if gcc:
        try:
            out = subprocess.run([gcc, "-dumpversion"], capture_output=True, text=True)
            major = int((out.stdout.strip() or "0").split(".")[0])
            if major < 9:
                problems.append(f"g++ {major} is too old for libtorch (needs >= 9).")
        except Exception:  # pragma: no cover
            pass
    return problems


__all__ = [
    "DEFAULT_INDUCTOR_OPTIONS",
    "default_inductor_configs",
    "filter_inductor_configs",
    "compile_artifact",
    "load_package",
    "check_toolchain",
]
