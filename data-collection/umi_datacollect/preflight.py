# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Startup hardware check: camera, motor, joystick button.

Run once before the gripper control thread starts, so a dead camera or an
unpowered motor is caught in a couple of seconds rather than after the operator
has already sat through the hand's stage-1 calibration and recorded a take of garbage.

Ordering matters: this runs while the bus is connected but **before**
``GripperController.start()``. ``OpenRBBus`` is documented as single-owner —
once the control thread is running, nothing else may issue commands on it — so
the direct ``ping``/``read`` calls here are only safe in this window.

Each check reports PASS (green) / FAIL (red) / SKIP (grey), and
:func:`hardware_check` returns True only if nothing failed.
"""
from __future__ import annotations

import time

from umi_datacollect import term

# Plausibility bounds. XC430 position is a 12-bit encoder; present_load is
# signed 0.1% PWM; the KY-023 axes are 10-bit ADC.
TICK_MIN, TICK_MAX = 0, 4095
LOAD_MIN, LOAD_MAX = -1000, 1000
ADC_MIN, ADC_MAX = 0, 1023

CAMERA_SAMPLE_S = 1.0     # how long to watch the grabber for fresh frames
SENSOR_WAIT_S = 3.0       # how long to wait for the first DATA line
PRESS_WAIT_S = 10.0       # --check-button-press timeout


class _Report:
    """Collects one PASS/FAIL/SKIP line per subsystem."""

    def __init__(self) -> None:
        self.ok = True
        self.n_passed = 0
        self.n_skipped = 0
        self.n_warned = 0
        self._lines: list[str] = []

    def passed(self, name: str, detail: str) -> None:
        self.n_passed += 1
        self._lines.append(f"  {name:<18s} {term.green('PASS')}  {detail}")

    def failed(self, name: str, detail: str) -> None:
        self.ok = False
        self._lines.append(f"  {name:<18s} {term.red('FAIL')}  {term.red(detail)}")

    def warned_line(self, name: str, detail: str) -> None:
        """A degraded-but-usable subsystem: reported loudly, does not fail."""
        self.n_warned += 1
        self._lines.append(f"  {name:<18s} {term.yellow('WARN')}  {term.yellow(detail)}")

    def skipped(self, name: str, detail: str) -> None:
        self.n_skipped += 1
        self._lines.append(f"  {name:<18s} {term.grey('SKIP')}  {term.grey(detail)}")

    def render(self) -> None:
        for line in self._lines:
            print(line)


def _check_camera(rep: _Report, grabber, camera: str, expect_fps: int) -> None:
    """Watch the running grabber and confirm frames are arriving and changing.

    A camera that opened but is not streaming looks identical to a healthy one
    until you check that the timestamp advances — which is exactly the failure
    that otherwise shows up as a take full of one repeated frame.
    """
    name = f"camera {camera}"
    deadline = time.monotonic() + CAMERA_SAMPLE_S
    seen: set[int] = set()
    shape = None
    while time.monotonic() < deadline:
        f = grabber.latest()
        if f is not None:
            seen.add(int(f["timestamp_ns"]))
            shape = f["left"].shape
        time.sleep(0.005)

    if not seen or shape is None:
        rep.failed(name, "no frames from the grabber — camera not streaming "
                         "(check --camera / --usb-device and the USB cable)")
        return

    fps = len(seen) / CAMERA_SAMPLE_S
    h, w = shape[0], shape[1]
    detail = f"{w}x{h} per eye, {fps:.1f} fps ({len(seen)} fresh frames in {CAMERA_SAMPLE_S:.0f}s)"
    if len(seen) < 2:
        rep.failed(name, f"frame timestamp never advanced — camera is frozen ({detail})")
    elif fps < expect_fps * 0.5:
        rep.failed(name, f"only {fps:.1f} fps, less than half of --fps {expect_fps} ({detail})")
    else:
        rep.passed(name, detail)


def _scan_ids(bus, hi: int = 8) -> list[int]:
    """IDs that answer PING, so a wrong --id reports what to use instead."""
    found = []
    for i in range(hi):
        try:
            if bus.ping(i):
                found.append(i)
        except Exception:  # noqa: BLE001
            pass
    return found


def _check_motor(rep: _Report, bus, motor_id: int) -> None:
    """Ping the motor, then read position and load once each."""
    name = f"motor id {motor_id}"
    try:
        if not bus.ping(motor_id):
            # Say which IDs *do* answer: "wrong --id" and "motor unplugged" are
            # the same message otherwise, and they need opposite fixes.
            found = _scan_ids(bus)
            if found:
                rep.failed(name, f"PING returned ERR — but motors answered at "
                                 f"{found}; rerun with --id {found[0]}")
            else:
                rep.failed(name, "PING returned ERR and no motor answered on "
                                 "IDs 0-7 — check power and the daisy-chain cable")
            return
    except Exception as e:  # noqa: BLE001
        rep.failed(name, f"PING failed: {type(e).__name__}: {e}")
        return

    try:
        pos = bus.read(motor_id, "present_position")
        load = bus.read(motor_id, "present_load")
    except Exception as e:  # noqa: BLE001
        rep.failed(name, f"read failed after a successful PING: {type(e).__name__}: {e}")
        return

    if not TICK_MIN <= pos <= TICK_MAX:
        rep.failed(name, f"present_position {pos} outside 0-4095 — implausible encoder read")
    elif not LOAD_MIN <= load <= LOAD_MAX:
        rep.failed(name, f"present_load {load} outside ±1000 — implausible load read")
    elif pos == 0 and load == 0:
        # The firmware answers a failed read with 0, so 0/0 is indistinguishable
        # from "no data". Genuinely possible, but worth naming rather than
        # reporting a clean PASS over a channel that may be dead.
        rep.passed(name, f"ping OK, pos=0 ticks, load=0 — note: 0/0 is also what "
                         f"a failed read returns; jog the finger and re-run if "
                         f"this looks wrong")
    else:
        rep.passed(name, f"ping OK, pos={pos} ticks, load={load} (0.1% PWM)")


def _check_button(rep: _Report, bus, require_press: bool) -> None:
    """Confirm DATA sensor lines are arriving and the button reads sanely.

    Passive by default: it proves the KY-023 is wired and reporting, which is
    what silently breaks. ``require_press`` additionally waits for a real
    press→release, the only way to prove the switch itself works.
    """
    name = "button/joystick"
    deadline = time.monotonic() + SENSOR_WAIT_S
    s = None
    while time.monotonic() < deadline:
        s = bus.get_sensor()
        if s is not None:
            break
        time.sleep(0.02)

    if s is None:
        rep.failed(name, f"no DATA sensor lines in {SENSOR_WAIT_S:.0f}s — the "
                         "OpenRB-150 is connected but not reporting the KY-023")
        return

    # Measure the DATA rate: firmware nominally reports at ~50 Hz.
    t0 = time.monotonic()
    last_ts = s.ts
    ticks = 0
    while time.monotonic() - t0 < 0.5:
        cur = bus.get_sensor()
        if cur is not None and cur.ts != last_ts:
            last_ts = cur.ts
            ticks += 1
        time.sleep(0.002)
    rate = ticks / 0.5

    s = bus.get_sensor() or s
    if not (ADC_MIN <= s.joy_x <= ADC_MAX and ADC_MIN <= s.joy_y <= ADC_MAX):
        rep.failed(name, f"joystick axes out of ADC range: x={s.joy_x} y={s.joy_y}")
        return

    btn = "pressed" if s.joy_btn else "released"
    detail = f"DATA {rate:.0f} Hz, joy=({s.joy_x},{s.joy_y}), btn={btn}"

    if not require_press:
        rep.passed(name, detail)
        return

    # Active check: watch for a full press -> release cycle.
    print(f"  {'button press':<18s} {term.yellow('....')}  "
          f"press and release the joystick button ({PRESS_WAIT_S:.0f}s)...")
    deadline = time.monotonic() + PRESS_WAIT_S
    saw_press = False
    while time.monotonic() < deadline:
        cur = bus.get_sensor()
        if cur is not None:
            if cur.joy_btn:
                saw_press = True
            elif saw_press:
                rep.passed(name, f"{detail}, press+release observed")
                return
        time.sleep(0.01)
    rep.failed(name, f"no press+release in {PRESS_WAIT_S:.0f}s — button may be "
                     f"dead or wired to the wrong pin ({detail})")


def hardware_check(grabber, camera: str, expect_fps: int, *, bus=None,
                   motor_id: int = 0, require_button_press: bool = False,
                   demo: bool = False) -> bool:
    """Check the stereo camera, motor and joystick before control starts."""
    print("\n--- hardware check ---")
    rep = _Report()
    _check_camera(rep, grabber, camera, expect_fps)
    if demo or bus is None:
        rep.skipped(f"motor id {motor_id}", "demo mode")
        rep.skipped("button/joystick", "demo mode")
    else:
        _check_motor(rep, bus, motor_id)
        _check_button(rep, bus, require_button_press)
    rep.render()
    if not rep.ok:
        print(term.red("HARDWARE CHECK FAILED — fix the reported problem."))
    return rep.ok
