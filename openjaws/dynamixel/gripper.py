# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Single-motor button-hold gripper control loop for the OpenRB-150.

The hand drives a single motor — the right finger (ID 0):

* Stage 1: jog the finger with the joystick axis to set the OPEN position;
  a single button click locks it in.
* Stage 2: button **pressed** → right finger to ``RIGHT_CLOSE``; button
  **released** (default) → right finger to the calibrated OPEN position.
* A single ``velocity`` (profile_velocity) sets travel speed.

Uses :class:`openjaws.dynamixel.openrb.OpenRBBus` for the board protocol.

See ``specs/gripper_controller.md`` for the full spec.
"""

import queue
import threading
import time

from openjaws.dynamixel.openrb import OpenRBBus

# Right-finger geometry (ticks).  Overridable from the CLI.
RIGHT_OPEN  = 1000   # right finger — button released (default)
RIGHT_CLOSE = 2100   # right finger — button pressed
# KY-023 SW polarity as observed on this unit: joy_btn == 1 when the button is
# pressed, 0 when released.  (Flip with --invert-button for a board that reads
# the opposite way.)
BTN_PRESSED = 1

POLL_HZ = 50.0


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


class GripperController(threading.Thread):
    """Owns the OpenRB bus; drives the single right-finger motor from the
    joystick.  Start it and submit ``'quit'`` (or rely on cleanup).  Torque is
    disabled on exit."""

    MAX_DEFLECTION = 511    # ADC range 0-1023, nominal center ~512
    CALIBRATE_N    = 40     # samples to average for joystick center

    CONT_WRITE_DEADBAND = 3   # ticks; skip goal writes smaller than this

    def __init__(self, bus: OpenRBBus, motor_id, profile_velocity,
                 right_open=RIGHT_OPEN, right_close=RIGHT_CLOSE,
                 grip_pwm=480, invert_button=False,
                 calibrate=True, axis="y", joy_invert=False, deadband=60,
                 open_min=None, open_max=None,
                 cont=False, cont_smooth=0.3):
        super().__init__(daemon=True)
        self.bus = bus
        self.id  = int(motor_id)                    # single right-finger motor
        self.profile_velocity = profile_velocity
        self.right_open  = int(right_open)
        self.right_close = int(right_close)
        self.grip_pwm    = clamp(int(grip_pwm), 0, 885)
        self.invert_button = bool(invert_button)
        # Right finger travel bounds for clamping goal writes.
        self.right_limits = (min(self.right_open, self.right_close),
                             max(self.right_open, self.right_close))
        # Stage 1 (open-position calibration) config.
        self.calibrate   = bool(calibrate)
        self._axis       = axis
        self._joy_invert = bool(joy_invert)
        self._deadband   = deadband
        self.cal_lo = int(open_min) if open_min is not None else min(self.right_open, self.right_close)
        self.cal_hi = int(open_max) if open_max is not None else max(self.right_open, self.right_close) - 100
        # Continuous mode: map joystick axis position -> finger position.
        self.cont        = bool(cont)
        self._cont_alpha = clamp(float(cont_smooth), 0.0, 1.0)
        self._cmds = queue.Queue()
        self._state: dict | None = None
        self._lock = threading.Lock()
        # Last goal_position actually WRITTEN to the servo -- the commanded
        # half of the control loop, which present_position alone cannot
        # reconstruct (the finger lags the goal, and stalls against an object
        # short of it). Written only by the control thread; published through
        # _state, so it inherits that dict's lock.
        self._goal: int | None = None

    # ---- owning-thread API -----------------------------------------------

    def submit(self, command: str):
        self._cmds.put(command)

    def get_state(self) -> dict | None:
        """Latest measured snapshot for a single motor.

        Shape::

            {"pos": m0_pos, "load": m0_load,   # measured
             "goal": m0_goal,                  # commanded (None before setup)
             "joy": (joy_x, joy_y, joy_btn), "ts": <time.time_ns()>}
        """
        with self._lock:
            return dict(self._state) if self._state is not None else None

    # ---- bus helpers (control thread only) --------------------------------

    def _setup(self):
        dxl = self.id
        self.bus.write(dxl, "torque_enable", 0)
        # Reboot clears any latched hardware error flags from previous runs.
        self.bus.reboot(dxl)
        time.sleep(1.2)
        self.bus.write(dxl, "operating_mode", 3)          # position control
        self.bus.write(dxl, "pwm_limit", self.grip_pwm)   # EEPROM (torque off)
        self.bus.write(dxl, "profile_velocity", self.profile_velocity)
        # Goal = current position so the motor doesn't jump on torque enable.
        cur = self.bus.read(dxl, "present_position")
        self._write_goal(dxl, int(cur))
        self.bus.write(dxl, "torque_enable", 1)

    def _write_goal(self, dxl: int, goal: int) -> None:
        """Write goal_position and remember it. Every goal write goes through
        here so the recorded command can never drift from the servo's."""
        self.bus.write(dxl, "goal_position", goal)
        self._goal = int(goal)

    def _pressed(self, sensor) -> bool:
        if sensor is None:
            return False
        down = (sensor.joy_btn == BTN_PRESSED)
        return (not down) if self.invert_button else down

    def _disable(self):
        try:
            self.bus.write(self.id, "torque_enable", 0)
        except Exception:
            pass

    def _axis_value(self, sensor):
        if sensor is None:
            return None
        return sensor.joy_x if self._axis == "x" else sensor.joy_y

    def _calibrate_center(self) -> int:
        """Average the resting joystick axis to find its neutral value."""
        samples = []
        while len(samples) < self.CALIBRATE_N:
            v = self._axis_value(self.bus.get_sensor())
            if v is not None:
                samples.append(v)
            time.sleep(0.02)
        return int(sum(samples) / len(samples))

    # ---- STAGE 1: adaptively set the right-finger OPEN position -----------

    def _calibrate_open(self):
        """Jog the finger with the joystick axis; a button click locks in the
        OPEN position.  Returns the chosen tick, or None if quit."""
        period = 1.0 / POLL_HZ
        print("\n--- STAGE 1: set the right-finger OPEN position ---")
        print(f"  deflect the joystick ({self._axis}-axis) to jog the finger "
              f"(range {self.cal_lo}-{self.cal_hi} ticks);")
        print("  press the button ONCE to lock it in.")

        center = self._calibrate_center()
        print(f"  joystick center: {center}  (deadband ±{self._deadband})")

        # Start fully open, then let the user tighten to the desired width.
        candidate = float(self.cal_lo)
        self._write_goal(self.id, int(candidate))
        last_written = int(candidate)
        # Ticks/sec at full deflection == motor's own top speed for this
        # profile_velocity, so the finger tracks the candidate smoothly.
        cal_tps = self.profile_velocity * 0.229 * 4096 / 60

        was_pressed = False
        while True:
            try:
                while True:
                    if self._cmds.get_nowait() == "quit":
                        return None
            except queue.Empty:
                pass

            s = self.bus.get_sensor()
            pressed = self._pressed(s)
            if pressed and not was_pressed:      # rising edge = confirm
                break
            was_pressed = pressed

            v = self._axis_value(s)
            if v is not None:
                defl = v - center
                if self._joy_invert:
                    defl = -defl
                if abs(defl) >= self._deadband:
                    mag = min(1.0, (abs(defl) - self._deadband) /
                              max(1, self.MAX_DEFLECTION - self._deadband))
                    sign = 1 if defl > 0 else -1
                    candidate = clamp(candidate + sign * mag * cal_tps * period,
                                      self.cal_lo, self.cal_hi)
                    if int(candidate) != last_written:
                        self._write_goal(self.id, int(candidate))
                        last_written = int(candidate)
                        print(f"\r  open candidate: {int(candidate):4d} ticks   ",
                              end="", flush=True)
            time.sleep(period)

        # Wait for release so the confirm click doesn't leak into stage 2.
        while self._pressed(self.bus.get_sensor()):
            time.sleep(period)
        print(f"\n  locked OPEN = {int(candidate)} ticks.  Starting stage 2.\n")
        return int(candidate)

    # ---- CONTINUOUS mode: map joystick axis -> finger position ------------

    def _calibrate_axis_range(self, secs: float = 3.0):
        """Learn the joystick axis min/max by asking the user to sweep it.

        Returns (amin, amax); falls back to the full ADC range if the observed
        span is too small (user didn't move it)."""
        print(f"\n  sweep the joystick ({self._axis}-axis) through its FULL range "
              f"({secs:.0f}s)...")
        amin, amax = 1023, 0
        t0 = time.monotonic()
        while time.monotonic() - t0 < secs:
            v = self._axis_value(self.bus.get_sensor())
            if v is not None:
                amin, amax = min(amin, v), max(amax, v)
            time.sleep(0.01)
        if amax - amin < 50:                     # barely moved → use full range
            amin, amax = 0, 1023
        print(f"  axis range: {amin}-{amax}")
        return amin, amax

    def _run_continuous(self):
        """Continuously map the joystick axis onto [right_open, right_close]."""
        period = 1.0 / POLL_HZ
        print("\n--- CONTINUOUS mode: joystick position drives the finger ---")
        print(f"  open={self.right_open}  close={self.right_close}  "
              f"(invert with --joy-invert)")
        amin, amax = self._calibrate_axis_range()
        span = max(1, amax - amin)
        travel = self.right_close - self.right_open

        ema = None
        last_goal = None
        while True:
            cmd = None
            try:
                while True:
                    cmd = self._cmds.get_nowait()
            except queue.Empty:
                pass
            if cmd == "quit":
                break

            s = self.bus.get_sensor()
            v = self._axis_value(s)
            if v is not None:
                norm = clamp((v - amin) / span, 0.0, 1.0)
                if self._joy_invert:
                    norm = 1.0 - norm
                # Exponential smoothing to suppress ADC jitter.
                ema = norm if ema is None else ema + self._cont_alpha * (norm - ema)
                goal = int(clamp(self.right_open + ema * travel, *self.right_limits))
                if last_goal is None or abs(goal - last_goal) >= self.CONT_WRITE_DEADBAND:
                    self._write_goal(self.id, goal)
                    last_goal = goal
                    print(f"\r  axis={v:4d}  → finger goal={goal:4d}   ",
                          end="", flush=True)

            # Sample measured state (single motor).
            p0 = self.bus.read(self.id, "present_position")
            l0 = self.bus.read(self.id, "present_load")
            joy = (s.joy_x, s.joy_y, int(bool(s.joy_btn))) if s is not None else (0, 0, 0)
            with self._lock:
                self._state = {"pos": p0, "load": l0, "goal": self._goal,
                               "joy": joy, "ts": time.time_ns()}

            time.sleep(period)

    # ---- STAGE 2: button-hold control loop --------------------------------

    def run(self):
        self._setup()

        if self.cont:
            self._run_continuous()
            self._disable()
            return

        if self.calibrate:
            chosen = self._calibrate_open()
            if chosen is None:                   # quit during stage 1
                self._disable()
                return
            self.right_open = chosen
            self.right_limits = (min(self.right_open, self.right_close),
                                 max(self.right_open, self.right_close))

        period = 1.0 / POLL_HZ
        last_target = None
        last_pressed = None

        while True:
            cmd = None
            try:
                while True:
                    cmd = self._cmds.get_nowait()
            except queue.Empty:
                pass
            if cmd == "quit":
                break

            s = self.bus.get_sensor()
            pressed = self._pressed(s)
            target = self.right_close if pressed else self.right_open

            # Only write the goal on a press<->release edge.
            if target != last_target:
                self._write_goal(self.id, clamp(target, *self.right_limits))
                last_target = target

            # Sample measured state every tick (single motor).
            p0 = self.bus.read(self.id, "present_position")
            l0 = self.bus.read(self.id, "present_load")
            joy = (s.joy_x, s.joy_y, int(bool(s.joy_btn))) if s is not None else (0, 0, 0)
            with self._lock:
                self._state = {"pos": p0, "load": l0, "goal": self._goal,
                               "joy": joy, "ts": time.time_ns()}

            if pressed != last_pressed:
                verb = "CLOSE" if pressed else "OPEN"
                print(f"\r  button {'pressed ' if pressed else 'released'} "
                      f"→ right finger → {verb} ({target})        ",
                      end="", flush=True)
                last_pressed = pressed

            time.sleep(period)

        self._disable()
