# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ping Dynamixel motors through the OpenRB-150 firmware (no U2D2 needed).

Uses the gripper firmware's PING command over the USB-serial bridge. Handy
for bring-up / renumbering: connect one motor at a time and see which ID it
answers on.

    uv run --extra serial python3 scripts/ping_motor_openrb.py            # scan 0,1,2
    uv run --extra serial python3 scripts/ping_motor_openrb.py --ids 1    # ping one id
    uv run --extra serial python3 scripts/ping_motor_openrb.py --ids 0 1 2 3
"""

import argparse
import time

import serial


def main():
    p = argparse.ArgumentParser(description="Ping motors via the OpenRB-150 firmware.")
    p.add_argument("--device", default="/dev/ttyACM0", help="OpenRB serial port (default: /dev/ttyACM0)")
    p.add_argument("--baud", type=int, default=115200, help="USB-serial baud to the OpenRB (default: 115200)")
    p.add_argument("--ids", type=int, nargs="+", default=[0, 1, 2], help="motor IDs to ping (default: 0 1 2)")
    args = p.parse_args()

    s = serial.Serial(args.device, args.baud, timeout=1)
    time.sleep(2.0)  # OpenRB resets when the port opens
    s.reset_input_buffer()

    def cmd(c):
        s.write((c + "\n").encode())
        for _ in range(20):  # skip unsolicited DATA,... joystick lines
            line = s.readline().decode(errors="replace").strip()
            if line and not line.startswith("DATA"):
                return line
        return "<no reply>"

    try:
        for i in args.ids:
            reply = cmd(f"PING {i}")
            print(f"PING {i} -> {reply}" + ("   <-- FOUND" if reply == "OK" else ""))
    finally:
        s.close()


if __name__ == "__main__":
    main()
