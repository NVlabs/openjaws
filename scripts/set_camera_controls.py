# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Apply (or inspect) the shared V4L2 control profile on a USB stereo camera.

The capture path applies this automatically, so you normally do not need to run
this. It is useful to reset a camera by hand -- e.g. after another application
(guvcview) has left it in manual exposure at a value that renders everything
dark -- or to see what the device is currently holding:

    .venv/bin/python scripts/set_camera_controls.py --device 0
    .venv/bin/python scripts/set_camera_controls.py --device 0 --show

The values live in ``openjaws/camera/controls.py``; edit them there, not here.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from openjaws.camera.controls import (CAMERA_CONTROLS,  # noqa: E402
                                    apply_v4l2_controls, controls_enabled)


def show(device: int) -> int:
    from openjaws.camera.v4l2 import control_info
    print(f"/dev/video{device}:")
    for info in control_info(device).values():
        value, default = info["value"], info["default"]
        mark = f"   <- not the device default ({default})" if value != default else ""
        print(f"  {info['label']:34s} = {value}{mark}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", type=int, default=0, help="/dev/videoN index")
    ap.add_argument("--show", action="store_true",
                    help="print current control values and exit")
    args = ap.parse_args()

    if args.show:
        return show(args.device)

    if not controls_enabled():
        # Explicitly opted out -- apply_v4l2_controls() already said so, and
        # that is not a failure.
        return 0

    applied = apply_v4l2_controls(args.device)
    if not applied:
        print(f"no controls applied to /dev/video{args.device} -- is the camera "
              "plugged in? Run scripts/list_cameras.py to see devices.")
        return 1
    if len(applied) != len(CAMERA_CONTROLS):
        print(f"note: {len(CAMERA_CONTROLS) - len(applied)} control(s) in the "
              "profile are not exposed by this device")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
