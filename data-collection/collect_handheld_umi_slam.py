# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Handheld stereo PNG capture with timestamps and gripper signals.

Keys: a start, s save, c cancel, q quit. Supply your camera's stereo calibration.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from umi_datacollect import cli_common
from umi_datacollect.slam_recorder import SlamTakeRecorder

def check_capture_size(calibration: str | None, eye_w: int, eye_h: int) -> str | None:
    """Return an error message if the camera is not at the calibrated size.

    The single failure this exists to stop: intrinsics and image size are
    written to ``calib.json`` from two *different* sources — fx/fy/cx/cy come
    from the calibration file, width/height from whatever the camera actually
    delivered. Nothing downstream cross-checks them, so capturing at 1280x720
    against a 1600x1200 calibration yields a recording claiming cy=580 on a
    720-tall image. It rectifies without complaint and every backend then
    reports plausible, meaningless numbers — the same class of silent loss as
    running on unrectified fisheye.

    Returns ``None`` when the sizes agree, or when the calibration predates
    ``image_size`` and there is nothing to compare against.
    """
    if not calibration:
        return None
    try:
        c = json.loads(Path(calibration).read_text())
    except Exception as e:  # noqa: BLE001
        return f"could not read --calibration {calibration}: {e}"

    size = (c.get("left") or {}).get("image_size")
    if not size or len(size) != 2:
        return None                     # pre-image_size calibration; cannot check
    cal_w, cal_h = int(size[0]), int(size[1])
    if (cal_w, cal_h) == (eye_w, eye_h):
        return None
    return (
        f"camera resolution does not match the calibration.\n"
        f"  camera delivers : {eye_w}x{eye_h} per eye "
        f"({eye_w * 2}x{eye_h} side-by-side)\n"
        f"  calibration is  : {cal_w}x{cal_h} per eye "
        f"({cal_w * 2}x{cal_h} side-by-side)   [{calibration}]\n"
        f"  Rectification maps are only valid at the calibrated size, so this\n"
        f"  recording would be unusable for SLAM. Either capture at\n"
        f"  --usb-size {cal_w * 2}x{cal_h}, or pass a calibration solved at "
        f"{eye_w}x{eye_h}.")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    cli_common.add_session_args(p, default_task="handheld stereo capture")
    cli_common.add_camera_args(p, default_usb_size="3200x1200")
    cli_common.add_gripper_args(p)
    p.add_argument("--joystick-start-stop", action="store_true",
                   help="double-tap the gripper button to start/save a take")
    p.add_argument("--writer-threads", type=int, default=8,
                   help="number of PNG writer threads")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if not args.calibration:
        sys.exit("Supply --calibration /path/to/stereo.json; see docs/intrinsic_calibration_handheld.md.")
    if args.fps <= 0 or args.camera_fps <= 0 or args.writer_threads <= 0:
        sys.exit("Recording FPS, camera FPS and writer thread count must be positive.")

    def build_recorder(a, ctx):
        err = check_capture_size(a.calibration, ctx["eye_w"], ctx["eye_h"])
        if err:
            sys.exit(err)
        return SlamTakeRecorder(
            ctx["root_parent"], a.dataset_name, a.fps, ctx["grabber"],
            ctx["gripper"], ctx["eye_w"], ctx["eye_h"],
            calibration=a.calibration, task=a.task,
            writer_threads=a.writer_threads,
            extra_meta={"gripper_open_ticks": a.right_open,
                        "gripper_close_ticks": a.right_close})

    cli_common.run_collector(args, build_recorder=build_recorder,
                             banner=("format  : stereo PNGs + timestamps + gripper.npz",))


if __name__ == "__main__":
    main()
