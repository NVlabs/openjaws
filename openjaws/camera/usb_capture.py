# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""USB stereo capture via OpenCV V4L2 on Linux and AVFoundation on macOS."""
from __future__ import annotations

import sys
import time

from openjaws.camera.controls import apply_v4l2_controls

# Default V4L2 device index per USB camera slot (override with usb_device).
USB_DEVICE_INDEX = {"usb1": 0, "usb2": 2}


def detect_v4l2_size(device):
    """Largest MJPG frame size (w, h) the V4L2 ``device`` advertises, or
    ``None`` if enumeration is unavailable. For a side-by-side stereo UVC cam
    the max resolution is the full dual-eye frame -- exactly what we want."""
    from openjaws.camera.v4l2 import capture_sizes
    try:
        formats = capture_sizes(device)
        sizes = formats.get("MJPG") or [s for values in formats.values() for s in values]
        return max(sizes, key=lambda size: size[0] * size[1]) if sizes else None
    except OSError:
        return None

# Slot -> ordinal of the matching USB camera to pick during macOS auto-detection.
USB_SLOT_ORDINAL = {"usb1": 0, "usb2": 1}


class V4L2Capture:
    """Linux UVC capture and MJPG decoding through OpenCV's V4L2 backend."""

    name = "v4l2-opencv"

    def __init__(self, device, width, height, fps):
        self._device = self._index = int(device)
        self._width, self._height, self._fps = width, height, fps
        self._cap = None

    def open(self):
        """Open the device and return the negotiated full frame size (w, h)."""
        from openjaws.camera.runtime import require_opencv
        cv2 = require_opencv()
        if self._width is None or self._height is None:
            size = detect_v4l2_size(self._device)
            if size is None:
                raise RuntimeError(
                    f"could not auto-detect a frame size for /dev/video{self._device}; "
                    "run scripts/list_cameras.py or pass --usb-size WxH")
            self._width, self._height = size
        apply_v4l2_controls(self._device)
        cap = cv2.VideoCapture(self._device, cv2.CAP_V4L2)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"could not open /dev/video{self._device}")
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
            cap.set(cv2.CAP_PROP_FPS, self._fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            probe = None
            for _ in range(6):
                ok, frame = cap.read()
                if ok:
                    probe = frame
            if probe is None:
                raise RuntimeError(f"no frames from /dev/video{self._device}")
            h, w = probe.shape[:2]
            if (w, h) != (self._width, self._height):
                raise RuntimeError(
                    f"camera negotiated {w}x{h}, requested {self._width}x{self._height}; "
                    "choose a supported --usb-size")
        except Exception:
            cap.release()
            raise
        self._cap = cap
        return w, h

    def read(self):
        """Return the next full RGB frame (H, W, 3), or None."""
        ok, frame = self._cap.read()
        return frame[:, :, ::-1] if ok else None

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class AVFoundationCapture:
    """macOS USB capture through the native AVFoundation backend."""

    name = "avfoundation-opencv"

    def __init__(self, device, width, height, fps, ordinal):
        from openjaws.camera.runtime import require_opencv
        cv2 = require_opencv()
        self._cv2 = cv2
        self._device = device      # explicit index, or None to auto-detect
        self._width = width
        self._height = height
        self._fps = fps
        self._ordinal = ordinal    # which matching camera to pick when auto
        self._cap = None
        self._index = None         # the index actually opened

    def _try_index(self, idx):
        """Open ``idx`` at the requested mode; return ``(cap, w, h)`` on a
        successful read, else ``None`` (releasing the capture)."""
        cv2 = self._cv2
        cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        cap.set(cv2.CAP_PROP_FPS, self._fps)
        ok = False
        for _ in range(15):  # first reads after open are often not ready yet
            ok, _frame = cap.read()
            if ok:
                break
            time.sleep(0.02)
        if not ok:
            cap.release()
            return None
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return cap, w, h

    def open(self):
        """Open the camera and return the full frame size ``(w, h)``."""
        if self._device is not None:
            res = self._try_index(int(self._device))
            if res is None:
                raise RuntimeError(
                    f"failed to open AVFoundation camera index {self._device} "
                    f"at {self._width}x{self._height} (check the index and the "
                    "Camera permission in System Settings > Privacy & Security "
                    "> Camera)")
            self._cap, w, h = res
            self._index = int(self._device)
            return w, h
        # Auto-detect: pick the ordinal-th camera that delivers the full width.
        matches = 0
        for idx in range(8):
            res = self._try_index(idx)
            if res is None:
                continue
            cap, w, h = res
            if w == self._width:
                if matches == self._ordinal:
                    self._cap, self._index = cap, idx
                    return w, h
                matches += 1
            cap.release()
        raise RuntimeError(
            f"no AVFoundation camera delivering {self._width}x{self._height} "
            "found (is the stereo USB camera plugged in, and has the terminal "
            "been granted Camera permission in System Settings > Privacy & "
            "Security > Camera?). Pass --usb-device to select an index directly.")

    def read(self):
        """Return the next full RGB frame ``(H, W, 3)`` uint8, or ``None``."""
        ok, frame = self._cap.read()
        if not ok:
            return None
        return frame[:, :, ::-1]  # cv2 delivers BGR; view as RGB (caller copies)

    def close(self):
        if self._cap is not None:
            self._cap.release()


def make_usb_capture(camera, usb_device, width, height, fps):
    """Build the platform-appropriate side-by-side stereo capture for ``camera``
    (``"usb1"`` / ``"usb2"``). ``usb_device`` overrides device selection (V4L2
    index on Linux; AVFoundation index on macOS, else auto-detect)."""
    if sys.platform == "darwin":
        if width is None or height is None:
            raise RuntimeError(
                "auto size detection is Linux/V4L2 only; on macOS pass an "
                "explicit --usb-size (e.g. 2560x720)")
        # AVFoundation indices are unstable, so by default we auto-detect the
        # stereo cam by capability (it's the one delivering the full width).
        device = int(usb_device) if usb_device is not None else None
        return AVFoundationCapture(
            device, width, height, fps, ordinal=USB_SLOT_ORDINAL[camera])
    if sys.platform.startswith("linux"):
        # V4L2 device index (int): explicit override or the slot default.
        device = (int(usb_device) if usb_device is not None
                  else USB_DEVICE_INDEX[camera])
        return V4L2Capture(device, width, height, fps)
    raise RuntimeError(
        f"USB stereo capture is not supported on platform {sys.platform!r} "
        "(Linux/macOS only)")
