# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stereo cuVSLAM adapter using a separately installed external runtime.

Set CUVSLAM_PYTHON to the interpreter that provides cuvslam, numpy, and Pillow.
OpenJaws does not bundle cuVSLAM source, wheels, or native libraries.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

from slam.recording import Recording
from slam.result import SlamResult

BACKEND = "cuvslam"
_WORKER = Path(__file__).parent / "_cuvslam_worker.py"


def _find_python() -> str:
    configured = os.environ.get("CUVSLAM_PYTHON")
    if not configured:
        raise RuntimeError("Set CUVSLAM_PYTHON to a separately installed cuVSLAM Python "
                           "interpreter. See docs/slam_eval_handheld.md.")
    python = shutil.which(configured)
    if python is None:
        raise FileNotFoundError(f"CUVSLAM_PYTHON is not executable: {configured}")
    return python


def run(
    recording: Recording,
    output_dir: Path,
    *,
    baseline_m: float,          # required — stereo baseline in metres
    enable_slam: bool = False,  # True = loop closure; False = VO only
    max_frames: Optional[int] = None,
) -> SlamResult:
    """Run cuVSLAM stereo VO on all frames (stride=1)."""
    if not recording.has_stereo:
        raise RuntimeError("cuVSLAM requires stereo (left/ + right/ frames).")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    python = _find_python()
    frame_paths_left = recording.frames_left
    frame_paths_right = recording.frames_right

    # Stereo requires one image from each camera at every timestamp.
    if len(frame_paths_left) != len(frame_paths_right):
        raise ValueError("Stereo frame counts differ; repair the recording before tracking.")
    if not frame_paths_left:
        raise ValueError("The recording has no stereo frames.")
    if len(recording.timestamps_ns) < len(frame_paths_left):
        raise ValueError("The recording has fewer timestamps than stereo pairs.")
    if max_frames is not None:
        frame_paths_left = frame_paths_left[:max_frames]
        frame_paths_right = frame_paths_right[:max_frames]

    print(f"[cuvslam] {len(frame_paths_left)} stereo frames, baseline={baseline_m*1000:.1f} mm")

    t0 = time.time()

    # Write frame list to a temp file to avoid very long arg lists
    frame_list_path = output_dir / "frame_list.json"
    with open(frame_list_path, "w") as f:
        json.dump({
            "left": [str(p) for p in frame_paths_left],
            "right": [str(p) for p in frame_paths_right],
            "timestamps_ns": recording.timestamps_ns[:len(frame_paths_left)].tolist(),
        }, f)

    cmd = [
        python, str(_WORKER),
        "--frame-list", str(frame_list_path),
        "--output-dir", str(output_dir),
        "--fx", str(recording.fx),
        "--fy", str(recording.fy),
        "--cx", str(recording.cx),
        "--cy", str(recording.cy),
        "--baseline-m", str(baseline_m),
        "--width", str(recording.width),
        "--height", str(recording.height),
    ]
    if enable_slam:
        cmd.append("--slam")

    log_path = output_dir / "run.log"
    with open(log_path, "w") as log:
        log.write(f"cuVSLAM run — baseline={baseline_m} m, slam={enable_slam}\n\n")
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, text=True)

    if result.returncode != 0:
        raise RuntimeError(f"cuVSLAM worker failed (exit {result.returncode}). See {log_path}")

    runtime = time.time() - t0

    # Worker writes poses.npz directly; load and re-save with our meta
    raw = np.load(output_dir / "poses_raw.npz")
    poses = raw["poses"].astype(np.float64)  # (N, 4, 4) cam2world
    timestamps_ns = raw["timestamps_ns"]
    if len(poses) == 0:
        raise RuntimeError(f"cuVSLAM tracked no frames. See {log_path}")

    meta = {
        "backend": BACKEND,
        "version": json.loads((output_dir / "runtime.json").read_text())["version"],
        "run_params": {
            "baseline_m": baseline_m,
            "enable_slam": enable_slam,
            "max_frames": max_frames,
            "stride": 1,
        },
        "frame_count": len(frame_paths_left),
        "tracked_count": int(len(poses)),
        "runtime_s": round(runtime, 1),
        "intrinsics_source": recording.intrinsics_source,
        "intrinsics": {"fx": recording.fx, "fy": recording.fy,
                       "cx": recording.cx, "cy": recording.cy},
        "metric": True,
        "note": "cuVSLAM stereo VO — metric scale.",
    }

    slam_result = SlamResult(
        backend=BACKEND,
        poses=poses,
        timestamps_ns=timestamps_ns,
        meta=meta,
    )
    slam_result.save(output_dir)
    print(
        f"[cuvslam] done in {runtime:.1f}s — "
        f"{len(poses)}/{len(frame_paths_left)} poses tracked, "
        f"path={slam_result.path_length_m():.3f} m"
    )
    return slam_result
