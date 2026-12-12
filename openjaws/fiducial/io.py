# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recording calibration I/O for fiducial evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_stereo_calib(rec: Path, allow_unrectified: bool = False):
    """Return ``(calib_dict, K_left, K_right, dist)`` for a rectified recording.

    Refuses on unrectified input: PnP assumes a pinhole model, and raw fisheye
    yields plausible-looking but meaningless poses (specs/slam_fiducial.md).
    """
    calib = json.loads((rec / "calib.json").read_text())
    if not calib.get("rectified", False) and not allow_unrectified:
        raise SystemExit(
            f"[fiducial] {rec.name} is not rectified.\n"
            "  PnP assumes a pinhole model; raw fisheye yields plausible-looking\n"
            "  but meaningless poses (specs/slam_fiducial.md). Run\n"
            "  scripts/rectify_slam_recording.py first, or pass --allow-unrectified.")
    dist = np.asarray(calib.get("distortion", [0, 0, 0, 0, 0]), np.float64).reshape(-1, 1)
    if not allow_unrectified and np.abs(dist).max() > 1e-9:
        raise SystemExit("[fiducial] calib.json reports non-zero distortion on a "
                         "'rectified' recording -- refusing to guess.")
    K = np.array([[calib["fx"], 0, calib["cx"]],
                  [0, calib["fy"], calib["cy"]],
                  [0, 0, 1]], np.float64)
    # The two rectified eyes do NOT share intrinsics: the rectifier nudges the
    # right cy by dy_bias_px to null the residual epipolar row offset (see
    # specs/slam_fiducial.md, "Target geometry and calibration").  Using the left K for the right eye injects
    # exactly that offset as a fake y-translation in the stereo self-check.
    K_right = K.copy()
    if "P2" in calib:
        P2 = np.asarray(calib["P2"], np.float64)
        K_right = np.array([[P2[0, 0], 0, P2[0, 2]],
                            [0, P2[1, 1], P2[1, 2]],
                            [0, 0, 1]], np.float64)
    return calib, K, K_right, dist
