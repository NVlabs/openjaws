# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""OpenRB-150 serial bus for the gripper.

The OpenRB-150 firmware exposes a simple ASCII command protocol over USB
serial (115200 baud, newline-delimited).  All Dynamixel operations are
executed on the Arduino using the Dynamixel2Arduino library; Python just
sends text commands and reads text responses.

Unsolicited sensor lines arrive at ~50 Hz:
    DATA,<joy_x>,<joy_y>,<btn>,<ax>,<ay>,<az>\\n

Commands and their responses:
    MOVE id pos      → (no response)
    TORQ id 0/1      → OK / ERR
    MODE id mode     → OK / ERR
    VELO id val      → OK / ERR
    PWML id val      → OK / ERR
    RPOS id          → <int>
    RLOAD id         → <int>
    RALL id0 id1     → <pos0> <load0> <pos1> <load1>
    PING id          → OK / ERR

``OpenRBBus.read()`` / ``write()`` expose named Dynamixel fields to the
controller.
"""

import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import serial


# ---------------------------------------------------------------------------
# Sensor state
# ---------------------------------------------------------------------------

@dataclass
class SensorState:
    joy_x:   int    # 0-1023, KY-023 VRX
    joy_y:   int    # 0-1023, KY-023 VRY
    joy_btn: bool   # True = pressed (active-LOW on KY-023)
    ts:      float = field(default_factory=time.monotonic)


# ---------------------------------------------------------------------------
# Public helper
# ---------------------------------------------------------------------------

def rpm_to_profile_velocity(rpm: float) -> int:
    """Convert rpm to XC430 profile_velocity register units (0.229 rpm/unit)."""
    return max(1, round(rpm / 0.229))


# ---------------------------------------------------------------------------
# OpenRBBus
# ---------------------------------------------------------------------------

# Fields that use RPOS / RLOAD for reads
_READ_CMD = {
    "present_position": "RPOS",
    "present_load":     "RLOAD",
}

# Fields that map to write commands
_WRITE_CMD = {
    "torque_enable":    "TORQ",
    "operating_mode":   "MODE",
    "pwm_limit":        "PWML",
    "profile_velocity": "VELO",
    "goal_position":    "MOVE",
}

# Write commands that produce no response (fire-and-forget)
_NO_ACK = {"MOVE"}

# Fields whose read value is signed
_SIGNED = {"present_load"}


class OpenRBBus:
    """Serial connection to OpenRB-150 running the ASCII command firmware.

    A background reader thread drains incoming lines, routes DATA sensor
    lines to a cached snapshot, and puts all other lines onto a response
    queue for commands that expect a reply.

    NOT thread-safe for concurrent command callers — single owner thread only
    (the gripper control thread).  The reader thread only touches the sensor
    cache and the response queue.
    """

    _RESP_TIMEOUT  = 0.5    # seconds to wait for a command response
    # Bound serial writes so an unresponsive board cannot block the control loop.
    _WRITE_TIMEOUT = 1.0
    _CONNECT_DELAY = 2.0    # seconds after open for DTR-triggered Arduino reset

    def __init__(self, device: str, baud: int = 115200):
        self._device = device
        self._baud   = baud
        self._ser: serial.Serial | None = None
        self._write_lock = threading.Lock()
        self._resp_q: queue.Queue[str] = queue.Queue()
        self._sensor: SensorState | None = None
        self._sensor_lock = threading.Lock()
        self._running = False
        self._reader: threading.Thread | None = None

    # ------------------------------------------------------------------ API

    def connect(self):
        self._ser = serial.Serial(self._device, self._baud, timeout=0.1,
                                  write_timeout=self._WRITE_TIMEOUT)
        time.sleep(self._CONNECT_DELAY)
        self._ser.reset_input_buffer()
        self._running = True
        self._reader = threading.Thread(target=self._read_loop, daemon=True,
                                        name="openrb-rx")
        self._reader.start()
        # The board can still emit a line *after* the input flush above (it is
        # only just finishing its reset). The reader thread would file that line
        # as a command response, and since this is a strict request/response
        # protocol, every later command would then read the previous command's
        # reply -- a permanent off-by-one that silently returns the wrong motor's
        # data. Give the board a moment to go quiet, then discard whatever it
        # said: no command has been sent yet, so nothing here can be a response.
        time.sleep(0.2)
        self.flush_responses()

    def flush_responses(self) -> int:
        """Discard any queued response lines. Returns how many were dropped.

        Safe to call before a command: by protocol nothing may be pending unless
        the previous exchange desynced.
        """
        dropped = 0
        while True:
            try:
                self._resp_q.get_nowait()
                dropped += 1
            except queue.Empty:
                return dropped

    def connect_retry(self):
        self.connect()

    def disconnect(self):
        self._running = False
        if self._reader:
            self._reader.join(timeout=1.0)
        if self._ser:
            self._ser.close()

    def get_sensor(self) -> Optional[SensorState]:
        """Return the latest joystick snapshot, or None before first report."""
        with self._sensor_lock:
            return self._sensor


    def read(self, motor_id: int, field: str) -> int:
        """Read a named XC430 control-table field. Returns signed int for present_load."""
        cmd_name = _READ_CMD[field]
        self._send(f"{cmd_name} {motor_id}")
        for _ in range(8):
            resp = self._recv()
            if resp in ("OK", "ERR"):
                continue
            try:
                return int(resp)
            except ValueError:
                # Not a number: a desynced/garbled line. Skip it rather than
                # raising, and keep looking for this command's real reply.
                continue
        raise RuntimeError(f"{cmd_name} {motor_id}: no numeric response")

    def write(self, motor_id: int, field: str, value: int):
        """Write a named XC430 control-table field."""
        cmd_name = _WRITE_CMD[field]
        if cmd_name == "MOVE":
            self._send(f"MOVE {motor_id} {value}", expect_reply=False)
            # fire-and-forget: no response expected
        else:
            self._send(f"{cmd_name} {motor_id} {value}")
            resp = self._recv()
            if resp == "ERR":
                raise RuntimeError(f"{cmd_name} {motor_id} {value} → ERR from firmware")

    def read_all(self, id0: int, id1: int) -> tuple[int, int, int, int]:
        """Read pos+load for both motors in one round-trip.

        Returns (pos0, load0, pos1, load1).  More efficient than four
        individual read() calls during the 50 Hz control loop.
        """
        self._send(f"RALL {id0} {id1}")
        for _ in range(8):
            resp = self._recv()
            if resp not in ("OK", "ERR"):
                break
        parts = resp.split()
        if len(parts) != 4:
            raise ValueError(f"unexpected RALL response: {resp!r}")
        pos0, load0, pos1, load1 = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
        return pos0, load0, pos1, load1

    def ping(self, motor_id: int) -> bool:
        self._send(f"PING {motor_id}")
        return self._recv() == "OK"

    def reboot(self, motor_id: int) -> bool:
        """Reboot a motor to clear latched hardware error flags."""
        self._send(f"REBOOT {motor_id}")
        return self._recv() == "OK"

    def set_id(self, old_id: int, new_id: int) -> bool:
        """Renumber a motor's Dynamixel ID (EEPROM write, torque auto-off).

        Only one motor may answer to ``old_id`` on the bus or the write collides.
        """
        self._send(f"SETID {old_id} {new_id}")
        return self._recv() == "OK"

    # ---------------------------------------------------------------- internals

    def _flush_resp(self):
        """Drop any stale replies still queued from an earlier exchange.

        A delayed reply can otherwise be consumed by the next command, returning
        a value for the wrong register.
        """
        while True:
            try:
                self._resp_q.get_nowait()
            except queue.Empty:
                return

    def _send(self, line: str, expect_reply: bool = True):
        # Flush before sending, so _recv() can only ever see THIS command's reply.
        if expect_reply:
            self._flush_resp()
        with self._write_lock:
            try:
                self._ser.write((line + "\n").encode())
            except serial.SerialTimeoutException as e:
                # Surface as TimeoutError so every caller can treat a wedged board
                # the same way it treats a missing reply.
                raise TimeoutError(
                    f"OpenRB-150 write blocked >{self._WRITE_TIMEOUT}s on "
                    f"{self._device!r} ({line!r}) — board wedged or wrong sketch"
                ) from e

    def _recv(self) -> str:
        try:
            return self._resp_q.get(timeout=self._RESP_TIMEOUT)
        except queue.Empty:
            raise TimeoutError(f"no response from OpenRB-150 within {self._RESP_TIMEOUT}s")

    def _read_loop(self):
        while self._running:
            try:
                raw = self._ser.readline()
            except Exception:
                # A transient serial hiccup (e.g. buffer overrun under CPU load)
                # must NOT permanently kill the stream — resync and continue.
                # Only stop when we're actually disconnecting.
                if not self._running:
                    break
                try:
                    self._ser.reset_input_buffer()
                except Exception:
                    pass
                time.sleep(0.005)
                continue
            if not raw:
                continue
            line = raw.decode("ascii", errors="replace").strip()
            if not line:
                continue
            if line.startswith("DATA,"):
                self._parse_sensor(line)
            elif line.startswith("IMU,"):
                continue  # Ignore unsolicited inertial telemetry.
            else:
                self._resp_q.put(line)

    def _parse_sensor(self, line: str):
        parts = line.split(",")
        if len(parts) not in (4, 7):
            return
        try:
            s = SensorState(
                joy_x=int(parts[1]),
                joy_y=int(parts[2]),
                joy_btn=(int(parts[3]) == 0),
            )
        except ValueError:
            return
        with self._sensor_lock:
            self._sensor = s
