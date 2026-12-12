# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Poll a V4L2 device's controls and print every change, with timestamps.

Run this in one terminal while another app (guvcview, OpenCV, ...) streams the
camera, to see which control that app writes -- e.g. to catch an auto-exposure
loop or a GUI slider driving the image dark:

    .venv/bin/python scripts/monitor_uvc_controls.py --device 0

It only reads controls, so it is safe to run next to a streaming client.
"""
from __future__ import annotations

import argparse
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openjaws.camera.v4l2 import control_info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0, help="/dev/videoN index")
    ap.add_argument("--hz", type=float, default=4.0, help="poll rate")
    ap.add_argument("--seconds", type=float, default=300.0)
    ap.add_argument("--delay", type=float, default=0.0,
                    help="wait this long before the first poll, so the streaming "
                         "app can finish VIDIOC_S_FORMAT first")
    args = ap.parse_args()

    def snapshot():
        return {info["label"]: info["value"]
                for info in control_info(args.device).values()}

    if args.delay:
        time.sleep(args.delay)

    prev = snapshot()
    t0 = time.time()
    print(f"[{0.0:7.2f}s] baseline:", flush=True)
    for k, v in prev.items():
        print(f"            {k:34s} = {v}", flush=True)
    print("--- watching for changes (Ctrl-C to stop) ---", flush=True)

    try:
        while time.time() - t0 < args.seconds:
            time.sleep(1.0 / args.hz)
            try:
                cur = snapshot()
            except Exception as e:
                print(f"[{time.time()-t0:7.2f}s] poll failed: {e}", flush=True)
                continue
            for k, v in cur.items():
                if k in prev and prev[k] != v:
                    print(f"[{time.time()-t0:7.2f}s] {k:34s} {prev[k]} -> {v}", flush=True)
            prev = cur
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
