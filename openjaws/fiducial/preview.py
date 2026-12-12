# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared pieces for the live fiducial preview tools.

Used by ``scripts/fiducial_preview_viser.py`` (left eye only) and
``scripts/fiducial_stereo_preview_viser.py`` (both eyes, fused). Kept here so
the two scripts differ only in the part that is actually different — the
single-vs-stereo estimation policy.

The rectification built here is **the production one**: the same
``cv2.fisheye.stereoRectify`` path as ``scripts/rectify_slam_recording.py``, so
what a preview shows is what ``scripts/fiducial_gt.py`` will later consume.
"""
from __future__ import annotations

import glob
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

DEFAULT_INTRINSICS_GLOB = "calibration/**/calibration_intrinsics_*fisheye*.json"


# --------------------------------------------------------------------------- #
# Calibration + rectification
# --------------------------------------------------------------------------- #

@dataclass
class Rectifier:
    """Rectification maps + the pinhole intrinsics they produce."""
    map_left: tuple
    map_right: tuple
    K_left: np.ndarray
    K_right: np.ndarray
    baseline_m: float
    size: tuple[int, int]          # (w, h) per eye
    source: str
    model: str
    # OpenCV rectification rotations.  Coordinate convention used throughout
    # policy_debug: rect_T_raw = R1/R2, so raw_T_rect = inverse(R1/R2).
    R_left: np.ndarray
    R_right: np.ndarray

    def left(self, rgb):
        return cv2.remap(rgb, self.map_left[0], self.map_left[1], cv2.INTER_LINEAR)

    def right(self, rgb):
        return cv2.remap(rgb, self.map_right[0], self.map_right[1], cv2.INTER_LINEAR)

    @property
    def T_left_right(self) -> np.ndarray:
        """``cam_L_T_cam_R`` after rectification.

        Rectification makes the two optical frames parallel and separated purely
        along +x by the physical baseline, so this is exact by construction —
        which is what lets the right eye's pose be moved into the left frame with
        no extra calibration.
        """
        T = np.eye(4)
        T[0, 3] = self.baseline_m
        return T


def find_intrinsics(explicit: Path | None) -> Path:
    if explicit is not None:
        return Path(explicit)
    hits = sorted(glob.glob(DEFAULT_INTRINSICS_GLOB, recursive=True))
    if not hits:
        raise SystemExit("no fisheye intrinsics found; pass --intrinsics")
    return Path(hits[-1])          # newest by timestamped name


def build_rectifier(intr_path: Path, balance: float = 0.0, fov_scale: float = 1.0,
                    dy_bias: float = 4.8) -> Rectifier:
    intr = json.loads(Path(intr_path).read_text())
    L, R_, S = intr["left"], intr["right"], intr["stereo"]
    K1 = np.asarray(L["K"], np.float64)
    D1 = np.asarray(L["dist"], np.float64).reshape(-1, 1)
    K2 = np.asarray(R_["K"], np.float64)
    D2 = np.asarray(R_["dist"], np.float64).reshape(-1, 1)
    R = np.asarray(S["R"], np.float64)
    T = np.asarray(S["T"], np.float64).reshape(3, 1)
    w, h = (int(v) for v in L["image_size"])
    model = L.get("model", intr.get("model", "fisheye"))
    size = (w, h)
    if model != "fisheye":
        raise SystemExit(f"intrinsics model is '{model}'; these previews assume fisheye")

    R1, R2, P1, P2, _Q = cv2.fisheye.stereoRectify(
        K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY,
        balance=balance, fov_scale=fov_scale)
    # Constant vertical-offset correction, as the offline rectifier applies. It
    # estimates dy from scene features; here it is a flag (this rig measured 4.8).
    P2 = P2.copy()
    P2[1, 2] += dy_bias

    return Rectifier(
        map_left=cv2.fisheye.initUndistortRectifyMap(K1, D1, R1, P1, size, cv2.CV_32FC1),
        map_right=cv2.fisheye.initUndistortRectifyMap(K2, D2, R2, P2, size, cv2.CV_32FC1),
        K_left=np.array([[P1[0, 0], 0, P1[0, 2]], [0, P1[1, 1], P1[1, 2]], [0, 0, 1]]),
        K_right=np.array([[P2[0, 0], 0, P2[0, 2]], [0, P2[1, 1], P2[1, 2]], [0, 0, 1]]),
        # The stereo T is in MILLIMETRES in these calibration files.
        baseline_m=float(np.linalg.norm(T)) / 1000.0,
        size=size, source=str(intr_path), model=model,
        R_left=R1, R_right=R2)


# --------------------------------------------------------------------------- #
# Pose helpers
# --------------------------------------------------------------------------- #

def chordal_mean_rotation(rots: np.ndarray) -> np.ndarray:
    """Chordal-L2 mean of a stack of (N,3,3) rotations, via SVD projection."""
    u, _, vt = np.linalg.svd(np.mean(rots, axis=0))
    d = np.eye(3)
    d[2, 2] = np.sign(np.linalg.det(u @ vt))
    return u @ d @ vt


def average_poses(poses: list[np.ndarray]) -> np.ndarray:
    """Mean of 4x4 rigid transforms: arithmetic on translation, chordal on rotation."""
    P = np.stack(poses)
    T = np.eye(4)
    T[:3, :3] = chordal_mean_rotation(P[:, :3, :3])
    T[:3, 3] = P[:, :3, 3].mean(axis=0)
    return T


def matrix_to_wxyz(R: np.ndarray) -> tuple[float, float, float, float]:
    """3x3 rotation -> viser quaternion (w, x, y, z)."""
    rv = cv2.Rodrigues(np.ascontiguousarray(R))[0].reshape(3)
    ang = float(np.linalg.norm(rv))
    axis = rv / ang if ang > 1e-9 else np.array([0.0, 0.0, 1.0])
    s = np.sin(ang / 2.0)
    return (float(np.cos(ang / 2.0)), float(axis[0] * s),
            float(axis[1] * s), float(axis[2] * s))


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #

def draw_detections(img_rgb, det, sol, K, axis_len: float = 0.05):
    """Detected points + hull + pose axes, on a copy of the image."""
    out = np.ascontiguousarray(img_rgb.copy())
    if det is not None:
        for (x, y) in det.img.astype(int):
            cv2.circle(out, (int(x), int(y)), 4, (0, 255, 0), -1)
        cv2.polylines(out, [det.hull.astype(np.int32).reshape(-1, 1, 2)],
                      True, (0, 200, 255), 2)
    if sol is not None:
        cv2.drawFrameAxes(out, K, np.zeros((5, 1)), cv2.Rodrigues(sol.R)[0],
                          sol.t.reshape(3, 1), axis_len, 3)
    return out


def fit_width(img, width: int):
    h, w = img.shape[:2]
    if w <= width:
        return img
    return cv2.resize(img, (width, max(1, int(h * width / w))))


def gate_icon(ok: bool) -> str:
    return "🟢" if ok else "🔴"


# --------------------------------------------------------------------------- #
# Shared viser GUI: live V4L2 tuning
# --------------------------------------------------------------------------- #

def add_camera_gui(server, device: int, tag: str = "preview",
                   auto_exposure: bool | None = None):
    """Add the exposure/gain/brightness/gamma folder. Returns the LiveControls.

    ``auto_exposure``: ``True`` turns UVC auto-exposure on at startup, ``False``
    forces manual (the profile default), ``None`` leaves whatever the device
    currently holds and just reflects it in the checkbox.

    NOTE: UVC controls live **in the camera**, not in this process, so whatever
    this leaves set persists after the script exits — across other applications,
    until the device is power-cycled. That is the documented failure mode behind
    ``openjaws/camera/controls.py``. If you enable auto exposure here, hit "Reset
    to profile" (or run ``scripts/set_camera_controls.py``) before collecting,
    because auto exposure drifts frame to frame and can settle *differently for
    the left and right eyes* of a side-by-side stereo pair — which biases stereo
    matching and, for these previews, the left/right pose agreement.
    """
    from openjaws.camera.controls import (_ENV_OVERRIDES, LiveControls,
                                        apply_v4l2_controls, resolved_controls)

    ctl = LiveControls(device)
    if auto_exposure is not None:
        ctl.set("auto_exposure", 3 if auto_exposure else 1)
        print(f"[{tag}] auto_exposure -> {'3 (auto)' if auto_exposure else '1 (manual)'}"
              f"  (persists in the camera after exit)")
    current = ctl.get_all()
    profile = resolved_controls()

    with server.gui.add_folder("Camera"):
        auto_cb = server.gui.add_checkbox(
            "auto exposure", bool(current.get("auto_exposure", 1) == 3))
        exp_sl = server.gui.add_slider("exposure (10us)", min=1, max=10000, step=1,
                                       initial_value=int(current.get("exposure_time_absolute", 3668)))
        gain_sl = server.gui.add_slider("gain", min=0, max=255, step=1,
                                        initial_value=int(current.get("gain", 179)))
        bright_sl = server.gui.add_slider("brightness", min=-64, max=64, step=1,
                                          initial_value=int(current.get("brightness", 0)))
        gamma_sl = server.gui.add_slider("gamma", min=100, max=300, step=1,
                                         initial_value=int(current.get("gamma", 115)))
        reset_btn = server.gui.add_button("Reset to profile")
        env_btn = server.gui.add_button("Print env line")

    @auto_cb.on_update
    def _(_):
        ctl.set("auto_exposure", 3 if auto_cb.value else 1)   # 3 = auto, 1 = manual
        if not auto_cb.value:
            ctl.set("exposure_time_absolute", exp_sl.value)

    @exp_sl.on_update
    def _(_):
        if not auto_cb.value:          # ignored while AE is driving
            ctl.set("exposure_time_absolute", exp_sl.value)

    @gain_sl.on_update
    def _(_):
        ctl.set("gain", gain_sl.value)

    @bright_sl.on_update
    def _(_):
        ctl.set("brightness", bright_sl.value)

    @gamma_sl.on_update
    def _(_):
        ctl.set("gamma", gamma_sl.value)

    @reset_btn.on_click
    def _(_):
        apply_v4l2_controls(device)
        vals = ctl.get_all()
        auto_cb.value = vals.get("auto_exposure", 1) == 3
        exp_sl.value = int(vals.get("exposure_time_absolute", 3668))
        gain_sl.value = int(vals.get("gain", 179))
        bright_sl.value = int(vals.get("brightness", 0))
        gamma_sl.value = int(vals.get("gamma", 115))
        print(f"[{tag}] reset to the profile in openjaws/camera/controls.py")

    @env_btn.on_click
    def _(_):
        live = {"auto_exposure": 3 if auto_cb.value else 1,
                "exposure_time_absolute": exp_sl.value, "gain": gain_sl.value,
                "brightness": bright_sl.value, "gamma": gamma_sl.value}
        parts = [f"{_ENV_OVERRIDES[k]}={v}" for k, v in live.items()
                 if k in _ENV_OVERRIDES and profile.get(k) != v]
        print(f"[{tag}] " + (" ".join(parts) + " <your-script>" if parts else
                             "settings match the profile -- no env overrides needed"))
    return ctl
