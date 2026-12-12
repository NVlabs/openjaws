# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Marker label registry -- ``fiducial_models/registry.json`` as Python.

The user-supplied registry maps marker labels to target kinds and configuration
paths relative to the repository root. ``fiducial_models/`` is gitignored; see
``specs/slam_fiducial.md`` for the registry format.
"""
from __future__ import annotations

import json
from pathlib import Path

from openjaws.fiducial.targets import Target, make_target

_REPO_ROOT = Path(__file__).resolve().parents[2]
_REGISTRY_PATH = _REPO_ROOT / "fiducial_models" / "registry.json"


def load_registry() -> dict:
    if not _REGISTRY_PATH.exists():
        raise FileNotFoundError(
            f"{_REGISTRY_PATH} not found -- fiducial_models/ is gitignored and "
            "must be populated locally (see specs/slam_fiducial.md).")
    return json.loads(_REGISTRY_PATH.read_text())


def marker_config_path(label: str) -> Path:
    registry = load_registry()
    if label not in registry:
        raise ValueError(f"unknown marker label {label!r}, known: {sorted(registry)}")
    return _REPO_ROOT / registry[label]["config"]


def make_marker_target(label: str) -> Target:
    """Build a checkerboard or ChArUco target from measured registry geometry."""
    registry = load_registry()
    if label not in registry:
        raise ValueError(f"unknown marker label {label!r}, known: {sorted(registry)}")
    kind = registry[label]["kind"]
    if kind not in {"checkerboard", "charuco"}:
        raise ValueError(f"unsupported marker kind {kind!r} for label {label!r}")
    cfg = json.loads((_REPO_ROOT / registry[label]["config"]).read_text())
    geometry = {"squares": tuple(cfg["squares"]), "square_m": cfg["square_mm"] / 1000.0}
    if kind == "charuco":
        geometry.update(marker_m=cfg["marker_mm"] / 1000.0, charuco_dict=cfg["dict"])
    return make_target(kind, **geometry)
