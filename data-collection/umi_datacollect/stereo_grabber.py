# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Background grabber that keeps only the freshest stereo frame.

Wraps :func:`openjaws.camera.usb_capture.make_usb_capture` and reads frames on
its own thread, storing just the *latest* ``(left, right, timestamp_ns)`` under a
lock. The recording loop pulls the latest value on its own clock — we want the
freshest frame, not a queued backlog.
"""
from __future__ import annotations

import threading
import time

import numpy as np

from openjaws.camera.usb_capture import make_usb_capture


class LatestStereoFrame(threading.Thread):
    """Latest-value stereo frame grabber.

    Usage::

        g = LatestStereoFrame("usb1", None, 2560, 720, 30)
        w, h = g.open()        # per-eye size; opens the camera
        g.start()              # begin the grab loop
        frame = g.latest()     # {"left", "right", "timestamp_ns"} or None
        g.close()
    """

    def __init__(self, camera: str, usb_device, width: int, height: int, fps: int):
        super().__init__(daemon=True)
        self._cap = make_usb_capture(camera, usb_device, width, height, fps)
        self._lock = threading.Lock()
        self._latest: dict | None = None
        self._running = False
        self._eye_size: tuple[int, int] | None = None

    def open(self) -> tuple[int, int]:
        """Open the camera and return the **per-eye** ``(width, height)``."""
        full_w, full_h = self._cap.open()
        self._eye_size = (full_w // 2, full_h)
        return self._eye_size

    @property
    def eye_size(self) -> tuple[int, int] | None:
        return self._eye_size

    def run(self) -> None:
        if self._eye_size is None:
            raise RuntimeError("call open() before start()")
        self._running = True
        while self._running:
            frame = self._cap.read()  # full side-by-side RGB, or None
            if frame is None:
                time.sleep(0.002)  # transient grab failure; don't spin hot
                continue
            half = frame.shape[1] // 2
            rec = {
                "left": np.ascontiguousarray(frame[:, :half]),
                "right": np.ascontiguousarray(frame[:, half:]),
                "timestamp_ns": time.time_ns(),
            }
            with self._lock:
                self._latest = rec

    def latest(self) -> dict | None:
        """Return the freshest ``{"left", "right", "timestamp_ns"}`` or ``None``."""
        with self._lock:
            return self._latest

    def close(self) -> None:
        self._running = False
        try:
            self._cap.close()
        except Exception:
            pass
