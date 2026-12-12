# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Print live joystick readings from the OpenRB-150.

Usage:
    uv run --extra serial python3 scripts/test_joystick.py --device /dev/cu.usbmodem101
"""

import argparse
import time
from openjaws.dynamixel.openrb import OpenRBBus


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="/dev/ttyACM0")
    parser.add_argument("--baud", type=int, default=115200)
    args = parser.parse_args()

    bus = OpenRBBus(args.device, args.baud)
    print(f"connecting to {args.device}...")
    bus.connect()
    print("connected. move the joystick — Ctrl-C to quit.\n")
    print(f"{'joy_x':>8}  {'joy_y':>8}  {'btn':>5}")
    print("-" * 28)

    prev = None
    try:
        while True:
            s = bus.get_sensor()
            if s is not None and s != prev:
                print(f"{s.joy_x:>8}  {s.joy_y:>8}  {'PRESS' if s.joy_btn else '     ':>5}")
                prev = s
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        bus.disconnect()


if __name__ == "__main__":
    main()
