# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI and hardware startup for the handheld PNG collector."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from umi_datacollect import term
from umi_datacollect.stereo_grabber import LatestStereoFrame
from umi_datacollect.keyboard_session import KeyboardSession
from umi_datacollect.demo_gripper import DemoGripper
from umi_datacollect.preflight import hardware_check

REPO_ROOT = Path(__file__).resolve().parents[2]

# How close to the OPEN tick the finger must sit before a button tap may start a
# take. The travel is ~1100 ticks, so this is ~4% of it -- tight enough to
# mean "parked", loose enough to tolerate the motor settling short of its goal.
OPEN_TICK_TOL = 50


def parse_size(text: str) -> tuple[int, int]:
    w, h = text.lower().split("x")
    return int(w), int(h)


# ---------------------------------------------------------------------------
# Argument groups
# ---------------------------------------------------------------------------

def add_session_args(p: argparse.ArgumentParser, *, default_task: str,
                     default_fps: int = 30,
                     default_calibration: str | None = None) -> None:
    p.add_argument("save_path", metavar="SAVE_PATH",
                   help="absolute parent directory for the dataset")
    p.add_argument("dataset_name", metavar="DATASET_NAME",
                   help="dataset name; each take lands in "
                        "SAVE_PATH/DATASET_NAME/NAME_YYYYmmdd_HHMMSS/")
    p.add_argument("--task", default=default_task,
                   help="natural-language task description")
    p.add_argument("--fps", type=int, default=default_fps, help="recording rate")
    p.add_argument("--calibration", default=default_calibration,
                   help="stereo intrinsics/baseline JSON from "
                        "scripts/calibrate_intrinsics.py")
    p.add_argument("--no-color", action="store_true", help="disable ANSI colour")
    p.add_argument("--skip-preflight", action="store_true",
                   help="skip the startup hardware check")
    p.add_argument("--check-button-press", action="store_true",
                   help="preflight also waits for a real button press+release")


def add_camera_args(p: argparse.ArgumentParser, *,
                    default_usb_size: str = "2560x720",
                    default_camera_fps: int = 60) -> None:
    """USB stereo capture settings; resolution must match calibration."""
    cam = p.add_argument_group("camera")
    cam.add_argument("--camera", default="usb1", choices=["usb1", "usb2"])
    cam.add_argument("--usb-device", default=None,
                     help="V4L2 index (Linux) or AVFoundation index (macOS)")
    cam.add_argument("--usb-size", default=default_usb_size,
                     help="full side-by-side frame WxH; each eye is half-width")
    # A faster sensor can reduce motion blur while the recorder samples at --fps.
    cam.add_argument("--camera-fps", type=int, default=default_camera_fps,
                     help="rate the CAMERA runs at, independent of --fps (the "
                          "recording rate). Higher caps the exposure time and "
                          "so reduces motion blur; it does not write more "
                          "frames")


def add_gripper_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("gripper (mirrors scripts/gripper_controller.py)")
    g.add_argument("--device", default="/dev/ttyACM0",
                   help="OpenRB-150 serial device")
    g.add_argument("--baud", type=int, default=115200)
    g.add_argument("--id", type=int, default=0,
                   help="Dynamixel ID of the single right-finger motor")
    g.add_argument("--velocity", type=float, default=30.0,
                   help="right-finger speed in rpm")
    g.add_argument("--open", dest="right_open", type=int, default=1000)
    g.add_argument("--close", dest="right_close", type=int, default=2100)
    g.add_argument("--grip-pwm", dest="grip_pwm", type=int, default=480,
                   help="pwm_limit (0-885) bounding clamp force")
    g.add_argument("--invert-button", action="store_true")
    g.add_argument("--no-calibrate", action="store_true",
                   help="skip stage 1; use --open directly")
    # Continuous is the default *for data collection*: the recorded motor state
    # is the action label, and a continuous label carries the operator's whole
    # intent, where button-hold collapses it to two values.
    g.add_argument("--cont", dest="cont", action="store_true", default=True,
                   help="continuous actions: the joystick axis drives the "
                        "finger, so the recorded state is an analog label "
                        "(default: on)")
    g.add_argument("--discrete-actions", dest="cont", action="store_false",
                   help="discrete actions instead: button-hold open/close, "
                        "with stage-1 OPEN calibration. Labels collapse to two "
                        "values plus the ramp between them")
    g.add_argument("--cont-smooth", type=float, default=0.3)
    g.add_argument("--joy-axis", default="y", choices=["x", "y"])
    g.add_argument("--joy-invert", action="store_true")
    g.add_argument("--joy-deadband", type=int, default=60)
    g.add_argument("--demo-gripper", action="store_true",
                   help="no gripper hardware; synthetic motor state")


# ---------------------------------------------------------------------------
# Startup helpers
# ---------------------------------------------------------------------------


def resolve_root(args) -> Path:
    save_path = Path(args.save_path).expanduser()
    if not save_path.is_absolute():
        sys.exit(f"SAVE_PATH must be absolute, got {args.save_path!r}")
    root_parent = save_path.resolve() / args.dataset_name
    root_parent.mkdir(parents=True, exist_ok=True)
    return root_parent


def build_gripper(args, bus):
    """Construct the controller (or the demo stand-in). Not started."""
    if args.demo_gripper:
        return DemoGripper(args.id, args.right_open, args.right_close)
    from openjaws.dynamixel.openrb import rpm_to_profile_velocity
    from openjaws.dynamixel.gripper import GripperController
    return GripperController(
        bus, args.id, rpm_to_profile_velocity(args.velocity),
        right_open=args.right_open, right_close=args.right_close,
        grip_pwm=args.grip_pwm, invert_button=args.invert_button,
        calibrate=not args.no_calibrate, axis=args.joy_axis,
        joy_invert=args.joy_invert, deadband=args.joy_deadband,
        cont=args.cont, cont_smooth=args.cont_smooth,
    )


# ---------------------------------------------------------------------------
# The session
# ---------------------------------------------------------------------------

def run_collector(args, *, build_recorder,
                  banner: tuple[str, ...] = ()) -> None:
    """Open the rig, run the a/s/c/q session, then close devices."""
    term.set_enabled(not args.no_color and term.supported())

    root_parent = resolve_root(args)
    uw, uh = parse_size(args.usb_size)

    # --- camera -----------------------------------------------------------
    # Sensor rate, not the recording rate — see --camera-fps.
    cam_fps = int(getattr(args, "camera_fps", None) or args.fps)
    grabber = LatestStereoFrame(args.camera, args.usb_device, uw, uh, cam_fps)
    eye_w, eye_h = grabber.open()
    grabber.start()
    print(f"camera {args.camera} ready — per-eye {eye_w}x{eye_h} "
          f"@ {cam_fps} fps sensor, recording at {args.fps} fps")

    bus = None
    gripper = None
    recorder = None
    try:
        # --- bus ----------------------------------------------------------
        if not args.demo_gripper:
            # Imported lazily so demo mode never needs the serial/motor stack.
            from openjaws.dynamixel.openrb import OpenRBBus
            bus = OpenRBBus(device=args.device, baud=args.baud)
            print(f"connecting to OpenRB-150 on {args.device} @ {args.baud} "
                  f"(waiting for Arduino reset)...")
            bus.connect()

        # --- hardware check (before the control thread owns the bus) -------
        if not args.skip_preflight:
            # Checked against the SENSOR rate: the grabber runs at cam_fps, so
            # comparing its output to the (lower) recording rate would pass a
            # camera delivering half what it was asked for.
            res = hardware_check(
                grabber, args.camera, cam_fps, bus=bus, motor_id=args.id,
                require_button_press=args.check_button_press,
                demo=args.demo_gripper)
            if not res:
                sys.exit(1)

        gripper = build_gripper(args, bus)
        gripper.start()

        # --- recorder -----------------------------------------------------
        ctx = {"root_parent": root_parent,
               "grabber": grabber, "gripper": gripper, "bus": bus,
               "eye_w": eye_w, "eye_h": eye_h}
        recorder = build_recorder(args, ctx)
        recorder.start()

        print(f"\ndataset : {root_parent}/<name>_<timestamp>")
        print(f"fps     : {args.fps}   task: {args.task!r}")
        print(f"actions : {'continuous (analog joystick)' if args.cont else 'DISCRETE (button-hold open/close)'}")
        print(f"mode    : {'DEMO (synthetic motor)' if args.demo_gripper else 'live gripper'}")
        print(f"calib   : {args.calibration or '(none — intrinsics will be null)'}")
        for line in banner:
            print(line)

        # only publishes state once stage-1 calibration is done and the
        # control loop is running, so this wait doubles as the calibration
        # handshake — and guarantees no frame is recorded without a motor sample.
        if gripper.get_state() is None:
            print("\nwaiting for gripper calibration to finish...", flush=True)
            while gripper.get_state() is None:
                time.sleep(0.05)

        # Optional: let the gripper button stand in for a/s. Reuses the
        # controller's own _pressed() rather than re-deriving polarity here --
        # --invert-button has been set wrong twice on this rig, and one source
        # of truth for "is it pressed" keeps the button meaning the same thing
        # to the recorder and to the finger.
        button_fn = can_start_fn = None
        if getattr(args, "joystick_start_stop", False):
            pressed = getattr(gripper, "_pressed", None)
            if pressed is None or bus is None:
                print(term.yellow("--joystick-start-stop ignored: no gripper "
                                  "button available (demo mode?)"))
            else:
                def button_fn():                       # noqa: F811
                    return bool(pressed(bus.get_sensor()))

                def can_start_fn():                    # noqa: F811
                    """True only with the finger parked at OPEN.

                    Starting mid-travel would put the gripper's motion into the
                    first frames of the take, and on this rig the same switch
                    that starts a take also drives the finger -- so without this
                    the tap that begins a recording is also the tap that closes
                    it on the first frame.

                    Reads gripper.right_open, not the CLI --open: stage 1
                    rewrites it once the operator locks in a position.
                    """
                    st = gripper.get_state()
                    if st is None:
                        return False
                    return abs(float(st["pos"])
                               - float(gripper.right_open)) <= OPEN_TICK_TOL

        keys = ("[double-tap button] start/save   [c] cancel   [q] quit"
                if button_fn else "[a] record  [s] save  [c] cancel  [q] quit")
        print(term.green(f"\nready — {keys}\n"))
        KeyboardSession(recorder, args.dataset_name,
                        button=button_fn, can_start=can_start_fn).run()
    except KeyboardInterrupt:
        print("\ninterrupted")
    finally:
        print("shutting down (finishing any in-flight encode)...", flush=True)
        if recorder is not None:
            recorder.submit("quit")
            recorder.join(timeout=600.0)
        if gripper is not None:
            gripper.submit("quit")
            gripper.join(timeout=5.0)
        grabber.close()
        if bus is not None:
            bus.disconnect()
        print(f"done. takes are in {root_parent}")
