"""Export pipeline: make_fx -> torch.export -> metadata packaging / AOTI .pt2."""

import zipfile

import pytest
import torch

from sog.v2.export import (
    ARTIFACT_NAMES,
    FULL_LR_OUTPUT_KEYS,
    PT2_EXTRA_PREFIX,
    build_metadata,
    check_toolchain,
    compile_artifact,
    export_program,
    install_artifacts,
    load_package,
    output_keys_of,
    read_metadata,
)

from _helpers import make_kernel
from tiny_charge_model import TinyChargeModel

pytestmark = pytest.mark.v2


@pytest.fixture(scope="module")
def model():
    return TinyChargeModel(make_kernel(r_cut=6.0, n_gaussian=5), box_length=10.0)


def test_full_lr_trace_and_export(model):
    inputs = model.full_lr_sample_inputs()
    traced = model.trace_full_lr(*inputs)

    keys = output_keys_of(traced, inputs)
    assert keys == FULL_LR_OUTPUT_KEYS, keys
    with torch.no_grad():
        out = traced(*inputs)
    assert out["energy"].shape == (1,)
    assert out["force"].shape == (8, 3)
    assert out["virial"].shape == (1, 9)

    exported = export_program(traced, inputs)
    gm = exported.module() if hasattr(exported, "module") else exported
    with torch.no_grad():
        got = gm(*inputs)
    if isinstance(got, dict):
        pairs = [(got[k], out[k]) for k in FULL_LR_OUTPUT_KEYS]
    else:
        flat = tuple(got) if isinstance(got, (tuple, list)) else (got,)
        pairs = list(zip(flat, (out["energy"], out["force"], out["virial"])))
    for a, b in pairs:
        assert torch.allclose(a, b, atol=1e-10, rtol=0)


def test_install_artifacts_and_metadata(tmp_path):
    pt2 = tmp_path / "model.pt2"
    with zipfile.ZipFile(pt2, "w") as zf:
        zf.writestr("model/data.pkl", b"payload")

    meta = build_metadata({"full_lr": FULL_LR_OUTPUT_KEYS})
    merged = install_artifacts(pt2, {"full_lr": b"FLR"}, metadata=meta)
    assert merged["has_full_lr_artifact"] is True
    assert merged["full_lr_output_keys"] == list(FULL_LR_OUTPUT_KEYS)

    with zipfile.ZipFile(pt2) as zf:
        names = zf.namelist()
    assert len(names) == len(set(names))
    assert PT2_EXTRA_PREFIX + ARTIFACT_NAMES["full_lr"] in names
    assert read_metadata(pt2)["has_full_lr_artifact"] is True

    # Re-installing must rewrite atomically without duplicate zip entries
    install_artifacts(pt2, {"full_lr": b"FLR2"})
    with zipfile.ZipFile(pt2) as zf:
        assert zf.read(PT2_EXTRA_PREFIX + ARTIFACT_NAMES["full_lr"]) == b"FLR2"
        assert len(zf.namelist()) == len(set(zf.namelist()))


@pytest.mark.aoti
@pytest.mark.slow
def test_aoti_compile_and_load(model, tmp_path):
    problems = check_toolchain()
    if problems:
        pytest.skip("; ".join(problems))
    inputs = model.full_lr_sample_inputs()
    traced = model.trace_full_lr(*inputs)
    with torch.no_grad():
        ref = traced(*inputs)
    exported = export_program(traced, inputs)
    pt2 = tmp_path / "full_lr.pt2"
    payload = compile_artifact(exported, pt2, cuda=False)
    assert payload
    fn = load_package(pt2)
    with torch.no_grad():
        got = fn(*inputs)
    if isinstance(got, (tuple, list)) and len(got) == 1 and isinstance(got[0], dict):
        got = got[0]
    if isinstance(got, dict):
        pairs = [(got[k], ref[k]) for k in FULL_LR_OUTPUT_KEYS]
    else:
        flat = tuple(got) if isinstance(got, (tuple, list)) else (got,)
        pairs = list(zip(flat, (ref["energy"], ref["force"], ref["virial"])))
    for a, b in pairs:
        assert torch.allclose(a, b, atol=1e-8, rtol=0)
