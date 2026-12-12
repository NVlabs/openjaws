# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hardware-free single-motor stand-in for ``--demo-gripper``.

Exposes the one method the recorder consumes — ``get_state()`` — plus the
``id`` / ``right_open`` / ``right_close`` attributes the metadata writer reads,
so the whole pipeline (schema, directory layout, a/s/c/q, save + cancel) can be
exercised on a laptop with only the camera plugged in. No serial port is opened.

The synthetic motor sweeps open↔close on a slow sine and reports a load that
rises near the closed end, so a recorded demo take has the same *shape* as real
data. The commanded goal leads the measured position by one servo lag, as it
does on hardware -- if the two were identical, a recorder that mixed them up
would still look correct here. Images are real even in demo mode; only this
channel is fake, and every dataset it produces is stamped ``demo_mode: true``.
"""
from __future__ import annotations

import math
import queue
import threading
import time

PERIOD_S = 4.0        # one full open->close->open sweep
POLL_HZ = 50.0        # matches GripperController.POLL_HZ
LAG_S = 0.06          # measured position trails the commanded goal


class DemoGripper(threading.Thread):
    def __init__(self, motor_id: int = 0, right_open: int = 1000,
                 right_close: int = 2100):
        super().__init__(daemon=True)
        self.id = int(motor_id)
        self.right_open = int(right_open)
        self.right_close = int(right_close)
        self._cmds: queue.Queue[str] = queue.Queue()
        self._lock = threading.Lock()
        self._state: dict | None = None

    def submit(self, command: str) -> None:
        self._cmds.put(command)

    def get_state(self) -> dict | None:
        with self._lock:
            return dict(self._state) if self._state is not None else None

    def run(self) -> None:
        period = 1.0 / POLL_HZ
        t0 = time.monotonic()
        while True:
            try:
                if self._cmds.get_nowait() == "quit":
                    return
            except queue.Empty:
                pass

            w = 2 * math.pi / PERIOD_S
            phase = (time.monotonic() - t0) * w
            travel = self.right_close - self.right_open
            frac = 0.5 - 0.5 * math.cos(phase)           # 0 = open, 1 = closed
            goal = int(self.right_open + frac * travel)
            # The finger is where the goal was LAG_S ago.
            frac_m = 0.5 - 0.5 * math.cos(phase - w * LAG_S)
            pos = int(self.right_open + frac_m * travel)
            # load only builds up near the closed end, as it would on contact
            load = int(max(0.0, frac_m - 0.7) / 0.3 * 400)
            with self._lock:
                self._state = {"pos": pos, "load": load, "goal": goal,
                               "joy": (512, 512, 0), "ts": time.time_ns()}
            time.sleep(period)
