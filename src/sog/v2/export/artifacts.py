"""Artifact names and ``model/extra/metadata.json`` packaging helpers (1F+1B)."""

from __future__ import annotations

import json
import os
import zipfile
from pathlib import Path
from typing import Any, Mapping

PT2_EXTRA_PREFIX = "model/extra/"

ARTIFACT_NAMES = {
    "full_lr": "sog_full_lr.pt2",
    "full_lr_wc": "sog_full_lr_wc.pt2",
}

ARTIFACT_FLAGS = {
    "full_lr": "has_full_lr_artifact",
    "full_lr_wc": "has_full_lr_artifact_wc",
}

_OUTPUT_KEY_NAMES = {
    "full_lr": "full_lr_output_keys",
}

METADATA_ENTRY = PT2_EXTRA_PREFIX + "metadata.json"


def artifact_entry(kind_or_name: str) -> str:
    name = ARTIFACT_NAMES.get(kind_or_name, kind_or_name)
    return PT2_EXTRA_PREFIX + name


def build_metadata(
    present: Mapping[str, Any],
    *,
    base: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    meta = dict(base or {})
    for kind, value in present.items():
        if kind not in ARTIFACT_FLAGS and kind not in _OUTPUT_KEY_NAMES:
            raise KeyError(f"unknown artifact kind {kind!r}")
        if kind in ARTIFACT_FLAGS:
            meta[ARTIFACT_FLAGS[kind]] = True
        if isinstance(value, (list, tuple)) and kind in _OUTPUT_KEY_NAMES:
            meta[_OUTPUT_KEY_NAMES[kind]] = list(value)
    return meta


def read_metadata(pt2_path: str | os.PathLike) -> dict[str, Any]:
    with zipfile.ZipFile(pt2_path) as zf:
        if METADATA_ENTRY not in set(zf.namelist()):
            return {}
        return json.loads(zf.read(METADATA_ENTRY).decode("utf-8"))


def install_artifacts(
    pt2_path: str | os.PathLike,
    artifacts: Mapping[str, bytes],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically install/replace SOG artifacts and metadata in a ``.pt2`` archive."""
    path = Path(pt2_path)
    with zipfile.ZipFile(path) as zf:
        entries = {name: zf.read(name) for name in zf.namelist()}

    existing = (
        json.loads(entries[METADATA_ENTRY].decode("utf-8"))
        if METADATA_ENTRY in entries
        else {}
    )
    if metadata:
        existing.update(dict(metadata))
    entries[METADATA_ENTRY] = json.dumps(existing).encode("utf-8")

    for kind, payload in artifacts.items():
        entries[artifact_entry(kind)] = bytes(payload)

    tmp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    os.replace(tmp, path)
    return existing


__all__ = [
    "PT2_EXTRA_PREFIX",
    "ARTIFACT_NAMES",
    "ARTIFACT_FLAGS",
    "METADATA_ENTRY",
    "artifact_entry",
    "build_metadata",
    "read_metadata",
    "install_artifacts",
]
