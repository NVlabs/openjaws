# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
UMI gripper controller for one right-finger motor (ID 0).

  Stage 1: jog the finger with the joystick axis to set the OPEN position;
           press the button ONCE to lock it in.
  Stage 2: button PRESSED  → right finger CLOSE
           button RELEASED → right finger OPEN (default rest state)

--velocity (rpm, default medium=30) sets travel speed.

The motion logic runs in the openjaws.dynamixel.GripperController thread.

See specs/gripper_controller.md for full details.

Usage:
    uv run --extra serial python3 scripts/gripper_controller.py \\
        --device /dev/cu.usbmodem1101
    uv run --extra serial python3 scripts/gripper_controller.py \\
        --device /dev/cu.usbmodem1101 --no-calibrate --velocity 15
"""

import argparse
import sys
import termios
import tty

from openjaws.dynamixel.openrb import OpenRBBus, rpm_to_profile_velocity
from openjaws.dynamixel.gripper import (
    GripperController, RIGHT_OPEN, RIGHT_CLOSE,
)


def read_keys(controller: GripperController):
    """Block on the keyboard; [q] (or EOF) quits.  Everything else is ignored."""
    if not sys.stdin.isatty():
        while controller.is_alive():
            line = sys.stdin.readline()
            if not line or line.strip().lower()[:1] == "q":
                controller.submit("quit")
                return
        return

    fd = sys.stdin.fileno()
    old_attrs = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        while controller.is_alive():
            ch = sys.stdin.read(1)
            if not ch or ch.lower() == "q":
                controller.submit("quit")
                return
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)


def main():
    parser = argparse.ArgumentParser(
        description="Single-motor button-hold gripper controller for OpenRB-150 "
                    "(right-finger motor ID 0).")
    parser.add_argument("--device", default="/dev/ttyACM0",
                        help="serial device of the OpenRB-150 "
                             "(default: /dev/ttyACM0; use /dev/cu.usbmodem1101 on macOS)")
    parser.add_argument("--baud", type=int, default=115200,
                        help="USB-serial baud rate (default: 115200)")
    parser.add_argument("--id", type=int, default=0,
                        help="Dynamixel ID of the single right-finger motor "
                             "(default: 0)")
    parser.add_argument("--velocity", type=float, default=30.0,
                        help="right-finger speed in rpm; medium default "
                             "(slow~10, medium~30, fast~60) (default: 30)")
    parser.add_argument("--open", dest="right_open", type=int, default=RIGHT_OPEN,
                        help=f"right-finger position when button released "
                             f"(default: {RIGHT_OPEN})")
    parser.add_argument("--close", dest="right_close", type=int, default=RIGHT_CLOSE,
                        help=f"right-finger position when button pressed "
                             f"(default: {RIGHT_CLOSE})")
    parser.add_argument("--grip-pwm", dest="grip_pwm", type=int, default=480,
                        help="clamp-force cap (pwm_limit, 0-885) held on the object "
                             "(default: 480)")
    parser.add_argument("--invert-button", action="store_true",
                        help="flip the pressed/released polarity")
    # Continuous mode: joystick axis position -> finger position
    parser.add_argument("--cont", action="store_true",
                        help="continuous mode: map the joystick axis directly "
                             "onto the finger's open<->close range (no discrete "
                             "button open/close; stage 1 skipped)")
    parser.add_argument("--cont-smooth", type=float, default=0.3, metavar="ALPHA",
                        help="continuous-mode smoothing 0-1 (lower = smoother/"
                             "laggier, higher = snappier) (default: 0.3)")
    # Stage 1: adaptive OPEN-position calibration
    parser.add_argument("--no-calibrate", action="store_true",
                        help="skip stage 1; use --open directly and go straight "
                             "to button-hold control")
    parser.add_argument("--joy-axis", default="y", choices=["x", "y"],
                        help="joystick axis used for jog/continuous control "
                             "(default: y = VRY)")
    parser.add_argument("--joy-invert", action="store_true",
                        help="invert the stage-1 jog axis")
    parser.add_argument("--joy-deadband", type=int, default=60, metavar="ADC",
                        help="±ADC counts around center treated as neutral "
                             "in stage 1 (default: 60)")
    parser.add_argument("--open-min", type=int, default=None,
                        help="most-open tick allowed in stage 1 (default: --open)")
    parser.add_argument("--open-max", type=int, default=None,
                        help="least-open tick allowed in stage 1 "
                             "(default: --close - 100)")
    args = parser.parse_args()

    profile_velocity = rpm_to_profile_velocity(args.velocity)

    bus = OpenRBBus(device=args.device, baud=args.baud)
    print(f"connecting to OpenRB-150 on {args.device} @ {args.baud} baud "
          f"(waiting for Arduino reset)...")
    bus.connect()
    print(f"connected.  right finger = ID {args.id} (single motor), "
          f"profile_velocity={profile_velocity} (~{profile_velocity * 0.229:.1f} rpm)")

    controller = GripperController(
        bus, args.id, profile_velocity,
        right_open=args.right_open,
        right_close=args.right_close,
        grip_pwm=args.grip_pwm,
        invert_button=args.invert_button,
        calibrate=not args.no_calibrate,
        axis=args.joy_axis,
        joy_invert=args.joy_invert,
        deadband=args.joy_deadband,
        open_min=args.open_min,
        open_max=args.open_max,
        cont=args.cont,
        cont_smooth=args.cont_smooth,
    )
    controller.start()

    print(f"right finger:  open = {args.right_open}   close = {args.right_close}   "
          f"(grip pwm_limit={args.grip_pwm})")
    if args.cont:
        print("CONTINUOUS mode: joystick position drives the finger "
              "(sweep to calibrate, then move freely).")
    elif args.no_calibrate:
        print(f"stage 1 skipped; OPEN = {args.right_open}")
        print("stage 2: hold the joystick button to CLOSE; release to OPEN.")
    else:
        print("stage 1: jog the joystick to set OPEN, then click the button once.")
        print("stage 2: hold the joystick button to CLOSE; release to OPEN.")
    print("press [q] to quit.")
    try:
        read_keys(controller)
    except KeyboardInterrupt:
        controller.submit("quit")
    finally:
        controller.submit("quit")
        controller.join(timeout=3.0)
        bus.disconnect()
        print("\ntorque disabled, disconnected.")


if __name__ == "__main__":
    main()
