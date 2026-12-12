# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Known-good V4L2 control profile for the UVC stereo cameras.

Single source of truth for the UVC control values every capture path applies
before streaming, so calibration / SLAM / recording runs all start from a
reproducible exposure instead of whatever the camera happens to be holding.

Why this exists: UVC controls live in the camera, not in the app that set them.
A device left in manual exposure (``auto_exposure=1``) with a too-short
``exposure_time_absolute`` stays that way across process restarts -- and across
*application* restarts -- until it is power-cycled by unplugging it. That
produces a dark, washed-out image that looks like a camera fault but is just a
stale control value.

We deliberately lock exposure and white balance rather than leaving them on
auto: auto exposure drifts frame to frame and can settle differently for the
left and right eyes of a side-by-side stereo pair, which hurts feature matching
and makes calibration captures inconsistent.

Applied automatically by :class:`openjaws.camera.usb_capture.V4L2Capture`, and
manually via ``scripts/set_camera_controls.py``. Set ``OPENJAWS_CAMERA_CONTROLS=0``
in the environment to skip it and use whatever the device already has.

Order matters: the ``*_automatic`` switches must be turned off before the manual
value they gate is writable, so this dict is applied in insertion order.
"""
from __future__ import annotations

import os

# Device-specific V4L2 defaults, applied in order. Override exposure and gain
# for your lighting and frame rate; exposure longer than the frame interval can
# reduce capture rate and increase motion blur.
CAMERA_CONTROLS: dict[str, int] = {
    "auto_exposure": 1,               # manual exposure
    "exposure_time_absolute": 3668,   # 36.7 ms
    "brightness": 0,
    "gain": 179,
    "white_balance_automatic": 0,     # lock WB before setting the temperature
    "white_balance_temperature": 4600,
}

# Deliberately NOT set here: power_line_frequency. The device default is 1
# (50 Hz); on 60 Hz mains (North America) you may see horizontal banding roll
# through the image, in which case set it to 2. It is left alone because the
# right value depends on where the rig is plugged in, not on the camera.

_ENV_VAR = "OPENJAWS_CAMERA_CONTROLS"

# Per-control environment overrides, so a room that is darker/brighter than the
# one this profile was tuned in can be corrected WITHOUT editing code:
#
#   OPENJAWS_CAMERA_GAIN=200 scripts/camera_preview_viser.py
#
# For SLAM prefer raising GAIN over EXPOSURE: sensor noise costs a few features,
# but motion blur destroys them outright, so tune exposure for the intended motion.
# Ranges on the current UVC stereo cam: gain 0-255, exposure_time_absolute
# 1-10000 (100us units), gamma 100-300, brightness -64..64.
_ENV_OVERRIDES = {
    "auto_exposure": "OPENJAWS_CAMERA_AUTO_EXPOSURE",
    "exposure_time_absolute": "OPENJAWS_CAMERA_EXPOSURE",
    "brightness": "OPENJAWS_CAMERA_BRIGHTNESS",
    "gain": "OPENJAWS_CAMERA_GAIN",
    "white_balance_temperature": "OPENJAWS_CAMERA_WB_TEMP",
    "gamma": "OPENJAWS_CAMERA_GAMMA",
}


def resolved_controls() -> dict[str, int]:
    """CAMERA_CONTROLS with any OPENJAWS_CAMERA_* environment overrides applied."""
    out = dict(CAMERA_CONTROLS)
    for name, env in _ENV_OVERRIDES.items():
        raw = os.environ.get(env)
        if raw is None or not raw.strip():
            continue
        try:
            out[name] = int(raw)
        except ValueError:
            print(f"[camera] ignoring {env}={raw!r} (not an integer)")
    return out


def controls_enabled() -> bool:
    """False when ``OPENJAWS_CAMERA_CONTROLS`` is set to a falsey value."""
    return os.environ.get(_ENV_VAR, "1").strip().lower() not in ("0", "false", "no")


def apply_v4l2_controls(device, controls=None, verbose=True):
    """Apply the control profile to ``/dev/video{device}``.

    ``device`` is the V4L2 index. Returns a ``{name: value}`` dict of what was
    actually set (read back from the device), or ``{}`` if the profile was
    skipped or V4L2 is unavailable.

    Individual controls that the camera does not expose are skipped rather than
    raising -- not every UVC device implements the whole set, and a missing
    white-balance control should not stop a capture from starting.
    """
    if controls is None:
        controls = resolved_controls()      # profile + OPENJAWS_CAMERA_* overrides
    if not controls_enabled():
        if verbose:
            print(f"[camera] {_ENV_VAR}=0 -- leaving V4L2 controls untouched")
        return {}
    from openjaws.camera.v4l2 import device_fd, set_control
    applied, missing = {}, []
    try:
        with device_fd(device) as fd:
            for name, value in controls.items():
                try:
                    applied[name] = set_control(fd, name, value)
                except (OSError, KeyError):
                    missing.append(name)
    except OSError as e:
        if verbose:
            print(f"[camera] could not apply V4L2 controls to /dev/video{device}: {e}")
        return {}

    if verbose and applied:
        summary = " ".join(f"{k}={v}" for k, v in applied.items())
        print(f"[camera] V4L2 controls on /dev/video{device}: {summary}")
        if missing:
            print(f"[camera] not exposed by this device, skipped: "
                  f"{', '.join(missing)}")
    return applied


class LiveControls:
    """Read/write camera controls using short-lived, non-streaming handles."""

    def __init__(self, device):
        self._device = int(device)

    def set(self, name, value):
        from openjaws.camera.v4l2 import device_fd, set_control
        try:
            with device_fd(self._device) as fd:
                return set_control(fd, name, value)
        except (OSError, KeyError) as e:
            print(f"[controls] could not set {name}={value}: {e}")
            return None

    def get_all(self):
        """Current values under both config names and human-readable labels."""
        from openjaws.camera.v4l2 import control_info
        try:
            out = {}
            for name, info in control_info(self._device).items():
                out[name] = out[info["label"]] = info["value"]
            return out
        except OSError:
            return {}
