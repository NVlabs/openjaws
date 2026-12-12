#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Detection overlay for ONE frame index, left+right side by side, saved as a PNG.

Uses the fiducial detector, PnP solver, and drawing utilities to inspect one
stereo frame pair.

Accepts either an already-rectified ``*_rect`` dir, or a RAW recording, in
which case just the one requested frame pair is rectified on the fly, via the
same ``cv2.fisheye.stereoRectify`` path as
``scripts/rectify_slam_recording.py`` (PnP assumes pinhole; raw fisheye yields
invalid poses with this pinhole model).

Caveat on the on-the-fly path: the offline rectifier also estimates a residual
constant vertical stereo offset (``dy_bias``) from ORB matches across ~16
frames and folds it into the rectified right ``cy``. That is skipped here by
default (``--dy-bias``, default 0) since it costs a multi-frame pass for a
sub-pixel-to-few-pixel right-eye principal-point nudge -- fine for judging
DETECTION quality, which is this script's purpose, but it means the right
eye's pose here is not bit-identical to what the full pipeline would produce.

ENV: the OpenJaws environment (has OpenCV)::

    .venv/bin/python scripts/fiducial_frame_overlay.py \
        --recording /path/to/take \
        --marker A --frame-index 0 --out /tmp/frame0.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

from openjaws.fiducial import load_registry, load_stereo_calib, make_marker_target, solve_pose  # noqa: E402

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "scripts"))
from rectify_slam_recording import _load_stereo_intrinsics  # noqa: E402


def build_single_frame_rectifier(rec: Path, balance: float, fov_scale: float,
                                 dy_bias: float):
    """Rectification maps + pinhole K for a RAW recording, same path as
    scripts/rectify_slam_recording.py (minus its multi-frame dy estimation)."""
    K1, D1, K2, D2, R, T, (w, h), model, intr_path = _load_stereo_intrinsics(rec)
    if model != "fisheye":
        raise SystemExit(f"intrinsics model is {model!r}; this path assumes fisheye")
    size = (w, h)
    R1, R2, P1, P2, _Q = cv2.fisheye.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY,
        balance=balance, fov_scale=fov_scale)
    P2 = P2.copy()
    P2[1, 2] += dy_bias
    maps_l = cv2.fisheye.initUndistortRectifyMap(K1, D1, R1, P1, size, cv2.CV_32FC1)
    maps_r = cv2.fisheye.initUndistortRectifyMap(K2, D2, R2, P2, size, cv2.CV_32FC1)
    K_l = np.array([[P1[0, 0], 0, P1[0, 2]], [0, P1[1, 1], P1[1, 2]], [0, 0, 1]], np.float64)
    K_r = np.array([[P2[0, 0], 0, P2[0, 2]], [0, P2[1, 1], P2[1, 2]], [0, 0, 1]], np.float64)
    print(f"[frame_overlay] on-the-fly rectify from {intr_path} "
          f"(fx={P1[0,0]:.2f} cx={P1[0,2]:.2f} cy={P1[1,2]:.2f}, dy_bias={dy_bias:+.2f})")
    return maps_l, maps_r, K_l, K_r




def draw_panel(img_bgr, det, sol, K, label_lines):
    out = img_bgr.copy()
    if det is not None:
        for (x, y) in det.img.astype(int):
            cv2.circle(out, (int(x), int(y)), 5, (0, 255, 0), -1)
    if sol is not None:
        rvec, tvec = cv2.Rodrigues(sol.R)[0], sol.t.reshape(3, 1)
        try:
            cv2.drawFrameAxes(out, K, np.zeros((5, 1)), rvec, tvec, 0.05, 4)
        except cv2.error:
            pass
    y = 40
    for text, color in label_lines:
        cv2.putText(out, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(out, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
        y += 40
    return out


def solve_eye(img_bgr, target, K, dist):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    det = target.detect(gray)
    sol = solve_pose(det, K, dist) if det is not None else None
    return det, sol


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recording", type=Path, required=True,
                    help="a rectified (*_rect) dir, or a RAW recording (the one "
                         "requested frame pair is then rectified on the fly)")
    ap.add_argument("--marker", choices=["A", "B", "C", "D", "E"], required=True)
    ap.add_argument("--frame-index", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--panel-width", type=int, default=640)
    ap.add_argument("--balance", type=float, default=0.0,
                    help="raw path only: fisheye rectify balance (matches "
                         "rectify_slam_recording.py's default)")
    ap.add_argument("--fov-scale", type=float, default=1.0,
                    help="raw path only: fisheye rectify fov scale")
    ap.add_argument("--dy-bias", type=float, default=0.0,
                    help="raw path only: constant nudge to the rectified right cy. "
                         "The offline rectifier ESTIMATES this per recording from "
                         "ORB matches; skipped here (see module docstring)")
    args = ap.parse_args()

    rec = args.recording
    calib = json.loads((rec / "calib.json").read_text())
    raw = not calib.get("rectified", False)
    dist = np.zeros((5, 1), np.float64)   # both paths feed PnP rectified pinhole images
    if raw:
        maps_l, maps_r, K, K_right = build_single_frame_rectifier(
            rec, args.balance, args.fov_scale, args.dy_bias)
    else:
        maps_l = maps_r = None
        _calib, K, K_right, dist = load_stereo_calib(rec)

    entry = load_registry()[args.marker]
    target = make_marker_target(args.marker)

    lefts = sorted((rec / "left").glob("*.png"))
    rights = sorted((rec / "right").glob("*.png"))
    i = args.frame_index
    if i >= len(lefts) or i >= len(rights):
        raise SystemExit(f"frame index {i} out of range ({len(lefts)} frames)")

    panels = []
    for eye, path, Keye, maps in (("left", lefts[i], K, maps_l),
                                  ("right", rights[i], K_right, maps_r)):
        img = cv2.imread(str(path))
        if maps is not None:
            img = cv2.remap(img, maps[0], maps[1], cv2.INTER_LINEAR)
        det, sol = solve_eye(img, target, Keye, dist)
        valid = sol is not None
        lines = [(f"{rec.name} [{eye}] marker {args.marker} ({entry['kind']})",
                  (255, 255, 255))]
        if sol is not None:
            lines.append((f"rms={sol.rms_px:.2f}px n={sol.n_points} "
                          f"ambig={sol.ambiguity_rms_ratio:.2f}",
                          (80, 230, 80)))
        else:
            lines.append(("NO DETECTION", (60, 60, 240)))
        panel = draw_panel(img, det, sol, Keye, lines)
        h, w = panel.shape[:2]
        pw = args.panel_width
        ph = int(h * pw / w)
        panels.append(cv2.resize(panel, (pw, ph)))

    combined = np.hstack(panels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), combined)
    print(f"[frame_overlay] wrote {args.out}")


if __name__ == "__main__":
    main()
