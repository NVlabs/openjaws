# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fiducial-based ground truth for SLAM evaluation.

See ``specs/slam_fiducial.md``.  The package provides a common ``Target``
interface over checkerboard and ChArUco targets, plus a
shared PnP solver with ambiguity handling and quality gates.

The core assumption everywhere in this package is that the target is **rigidly
static in the world**; that is what lets us call the target frame "the world"
and turn a per-frame relative measurement ``cam_T_target`` into a globally
consistent camera trajectory.  See ``specs/slam_fiducial.md``.
"""
from openjaws.fiducial.targets import (
    Detection,
    Target,
    CheckerboardTarget,
    CharucoBoardTarget,
    make_target,
)
from openjaws.fiducial.pnp import (PoseSolution, solve_pose, solve_pose_stereo,
                                 rotation_distance_deg)
from openjaws.fiducial.solve import solve_stream
from openjaws.fiducial.io import load_stereo_calib
from openjaws.fiducial.registry import (
    load_registry,
    marker_config_path,
    make_marker_target,
)

__all__ = [
    "Detection",
    "Target",
    "CheckerboardTarget",
    "CharucoBoardTarget",
    "make_target",
    "PoseSolution",
    "solve_pose",
    "solve_pose_stereo",
    "rotation_distance_deg",
    "solve_stream",
    "load_stereo_calib",
    "load_registry",
    "marker_config_path",
    "make_marker_target",
]
