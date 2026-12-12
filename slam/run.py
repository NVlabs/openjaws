# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run stereo cuVSLAM on a rectified OpenJaws recording.

    python -m slam.run <recording_dir> --cuvslam-slam

Install cuVSLAM separately and set CUVSLAM_PYTHON to its Python interpreter.
The stereo baseline is read from calib.json unless --baseline-m is provided.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from slam.backends import cuvslam
from slam.recording import Recording
from slam.result import SlamResult


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording_dir", type=Path)
    parser.add_argument("--backends", nargs="+", choices=["cuvslam"], default=["cuvslam"],
                        help="Only stereo cuVSLAM is supported.")
    parser.add_argument("--intrinsics", nargs=4, type=float, metavar=("FX", "FY", "CX", "CY"))
    parser.add_argument("--baseline-m", type=float, help="Override the calibrated stereo baseline (metres).")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing results.")
    parser.add_argument("--cuvslam-slam", action="store_true", help="Enable loop closure.")
    parser.add_argument("--cuvslam-max-frames", type=int, metavar="N")
    args = parser.parse_args(argv)
    if args.cuvslam_max_frames is not None and args.cuvslam_max_frames <= 0:
        parser.error("--cuvslam-max-frames must be positive")
    if args.baseline_m is not None and (not math.isfinite(args.baseline_m) or args.baseline_m <= 0):
        parser.error("--baseline-m must be finite and positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    rec_path = args.recording_dir.resolve()
    if not rec_path.is_dir():
        raise SystemExit(f"Recording directory not found: {rec_path}")
    calib_path = rec_path / "calib.json"
    calib = json.loads(calib_path.read_text()) if calib_path.exists() else {}
    if not calib.get("rectified", False):
        raise SystemExit("cuVSLAM requires a rectified recording; run rectify_slam_recording.py first.")
    baseline = args.baseline_m if args.baseline_m is not None else calib.get("baseline_m")
    if not isinstance(baseline, (int, float)) or not math.isfinite(baseline) or baseline <= 0:
        raise SystemExit("A positive stereo baseline is required in calib.json or --baseline-m.")
    recording = Recording.load(rec_path, intrinsics_override=tuple(args.intrinsics) if args.intrinsics else None)
    output = rec_path / "slam" / "cuvslam"
    if SlamResult.exists(output) and not args.overwrite:
        print(f"Results already exist: {output} (--overwrite to re-run)")
        return
    # Do not leave a previous successful result looking current if a rerun fails.
    if args.overwrite:
        for name in ("poses.npz", "meta.json", "trajectory_tum.txt", "poses_raw.npz", "runtime.json"):
            (output / name).unlink(missing_ok=True)
    cuvslam.run(recording, output, baseline_m=float(baseline),
                enable_slam=args.cuvslam_slam, max_frames=args.cuvslam_max_frames)
    print(f"Visualize: python -m slam.visualise {rec_path}")


if __name__ == "__main__":
    main()
