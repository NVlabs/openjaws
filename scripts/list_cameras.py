# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""List Linux video devices and supported capture sizes."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from openjaws.camera.v4l2 import capture_sizes


def main():
    nodes = sorted(Path("/dev").glob("video[0-9]*"))
    if not nodes:
        print("no /dev/video* devices found -- is the camera plugged in?")
    for node in nodes:
        index = int(node.name.removeprefix("video"))
        print(f"{node}  (--usb-device {index})")
        try:
            for name, sizes in capture_sizes(index).items():
                size = max(sizes, key=lambda s: s[0] * s[1]) if sizes else None
                print(f"    {name:8} max {size[0]}x{size[1]}" if size else f"    {name:8} size unknown")
        except OSError as exc:
            print(f"    cannot query capture formats: {exc}")


if __name__ == "__main__":
    main()
