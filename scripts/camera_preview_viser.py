# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live viser preview of the USB stereo camera and rollout policy inputs.

Shows both raw eyes and the two 224x224 RGB observations that ``eval_real.py``
passes to the policy. The policy panels use the rollout's exact preprocessing:
split the side-by-side frame, discard the top 20%, take the horizontal centre
crop, and resize with OpenCV ``INTER_AREA``.

The exposure HUD lets you drag exposure / gain / brightness / gamma while
watching the effect. The capture opens through ``make_usb_capture()``, so the
shared profile in ``openjaws/camera/controls.py`` is applied first.

    .venv/bin/python scripts/camera_preview_viser.py
    .venv/bin/python scripts/camera_preview_viser.py --usb-device 0

Then open http://localhost:8099.

Sliders write straight to the camera, so they also affect any other process
reading it. When a setting looks right, hit "Print env line" and the console
gives you the OPENJAWS_CAMERA_* command that reproduces it -- paste that in front
of a capture script, or fold the values into CAMERA_CONTROLS to make them the
new default.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))

from openjaws.camera.controls import (_ENV_OVERRIDES, LiveControls,  # noqa: E402
                                    apply_v4l2_controls, resolved_controls)
from openjaws.camera.usb_capture import (detect_v4l2_size,  # noqa: E402
                                       make_usb_capture)


def _parse_size(s):
    if s is None:
        return None, None
    w, h = s.lower().split("x")
    return int(w), int(h)


def _fit(img, width):
    """Cheap nearest-neighbour downscale to ``width`` px for the preview."""
    h, w = img.shape[:2]
    if w <= width:
        return img
    scale = width / w
    ys = (np.arange(int(h * scale)) / scale).astype(np.int32).clip(0, h - 1)
    xs = (np.arange(width) / scale).astype(np.int32).clip(0, w - 1)
    return img[ys][:, xs]


def _policy_input_eye(rgb_eye, output_size=224, top_crop_fraction=0.2):
    """Match ``BimanualUmiEnv._get_stereo_obs_transform`` for one RGB eye."""
    import cv2

    input_height, input_width = rgb_eye.shape[:2]
    crop_y = int(round(input_height * top_crop_fraction))
    crop_height = input_height - crop_y
    crop_width = int(round(crop_height))
    if crop_width > input_width:
        crop_width = input_width
        crop_height = crop_width
        crop_y += (input_height - crop_y - crop_height) // 2
    crop_x = (input_width - crop_width) // 2
    crop = rgb_eye[
        crop_y:crop_y + crop_height,
        crop_x:crop_x + crop_width,
    ]
    return np.ascontiguousarray(cv2.resize(
        crop,
        (output_size, output_size),
        interpolation=cv2.INTER_AREA,
    ))


def _find_linux_stereo_device(preferred, expected_size):
    """Find the camera again if USB re-enumeration changed its video index."""
    if not sys.platform.startswith("linux"):
        return preferred
    candidates = []
    if preferred is not None:
        candidates.append(int(preferred))
    candidates.extend(
        int(path.name.removeprefix("video"))
        for path in sorted(Path("/dev").glob("video*"))
        if path.name.removeprefix("video").isdigit()
    )
    for index in dict.fromkeys(candidates):
        if detect_v4l2_size(index) == expected_size:
            return index
    return preferred


_Controls = LiveControls   # moved to openjaws/camera/controls.py


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="usb1", choices=("usb1", "usb2"))
    ap.add_argument("--usb-device", type=int, default=None,
                    help="V4L2 index override (see scripts/list_cameras.py)")
    ap.add_argument("--usb-size", default=None, help="WxH side-by-side (default auto)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--preview-width", type=int, default=640,
                    help="per-eye preview width in px")
    args = ap.parse_args()

    import viser

    w, h = _parse_size(args.usb_size)
    cap = make_usb_capture(args.camera, args.usb_device, w, h, args.fps)
    full_w, full_h = cap.open()
    device = cap._index
    print(f"[preview] stereo {full_w}x{full_h} -> per-eye "
          f"{full_w // 2}x{full_h} on /dev/video{device}")

    ctl = _Controls(device)
    current = ctl.get_all()
    profile = resolved_controls()

    server = viser.ViserServer(port=args.port)
    print(f"[preview] open http://localhost:{args.port}", flush=True)

    with server.gui.add_folder("Stream"):
        hud = server.gui.add_markdown("*(warming up…)*")
    with server.gui.add_folder("Policy observations (network input)"):
        policy_hud = server.gui.add_markdown(
            "`RGB float32 [0,1]` · shown as uint8 for display")
        policy_left_img = server.gui.add_image(
            np.zeros((224, 224, 3), np.uint8),
            label="camera0_rgb · left · 3x224x224",
            format="jpeg")
        policy_right_img = server.gui.add_image(
            np.zeros((224, 224, 3), np.uint8),
            label="camera1_rgb · right · 3x224x224",
            format="jpeg")
    with server.gui.add_folder("Raw eyes"):
        left_img = server.gui.add_image(
            np.zeros((8, 8, 3), np.uint8), label="left eye",
            format="jpeg")
        right_img = server.gui.add_image(
            np.zeros((8, 8, 3), np.uint8), label="right eye",
            format="jpeg")

    # Sliders mirror the tunable half of the profile. Ranges are the V4L2
    # advertised min/max for the current stereo cam.
    with server.gui.add_folder("Exposure"):
        auto_cb = server.gui.add_checkbox(
            "auto exposure", bool(current.get("auto_exposure", 1) == 3))
        exp_sl = server.gui.add_slider(
            "exposure (100us)", min=1, max=10000, step=1,
            initial_value=int(current.get("exposure_time_absolute", 2500)))
        gain_sl = server.gui.add_slider(
            "gain", min=0, max=255, step=1,
            initial_value=int(current.get("gain", 120)))
        bright_sl = server.gui.add_slider(
            "brightness", min=-64, max=64, step=1,
            initial_value=int(current.get("brightness", 0)))
        gamma_sl = server.gui.add_slider(
            "gamma", min=100, max=300, step=1,
            initial_value=int(current.get("gamma", 115)))
        reset_btn = server.gui.add_button("Reset to profile")
        env_btn = server.gui.add_button("Print env line")

    @auto_cb.on_update
    def _(_):
        # 3 = aperture priority (auto), 1 = manual. Manual is the profile default.
        ctl.set("auto_exposure", 3 if auto_cb.value else 1)
        if not auto_cb.value:
            ctl.set("exposure_time_absolute", exp_sl.value)

    @exp_sl.on_update
    def _(_):
        if auto_cb.value:      # exposure time is ignored while AE is driving
            return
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
        exp_sl.value = int(vals.get("exposure_time_absolute", 2500))
        gain_sl.value = int(vals.get("gain", 120))
        bright_sl.value = int(vals.get("brightness", 0))
        gamma_sl.value = int(vals.get("gamma", 115))
        print("[preview] reset to the profile in openjaws/camera/controls.py")

    @env_btn.on_click
    def _(_):
        live = {
            "auto_exposure": 3 if auto_cb.value else 1,
            "exposure_time_absolute": exp_sl.value,
            "gain": gain_sl.value,
            "brightness": bright_sl.value,
            "gamma": gamma_sl.value,
        }
        parts = [f"{_ENV_OVERRIDES[k]}={v}" for k, v in live.items()
                 if k in _ENV_OVERRIDES and profile.get(k) != v]
        if not parts:
            print("[preview] settings match the profile -- no env overrides needed")
        else:
            print("[preview] " + " ".join(parts) + " <your-script>")

    half = full_w // 2
    n = 0
    t0 = time.time()
    last_hud = 0.0

    def reconnect():
        nonlocal cap, ctl, device, full_w, full_h, half
        try:
            cap.close()
        except OSError:
            pass
        hud.content = "**Camera disconnected. Reconnecting…**"
        print("[preview] camera disconnected; waiting for /dev/video"
              f"{args.usb_device} to return", flush=True)
        while True:
            time.sleep(1.0)
            reconnect_device = _find_linux_stereo_device(
                args.usb_device, (full_w, full_h))
            candidate = make_usb_capture(
                args.camera, reconnect_device, w, h, args.fps)
            try:
                new_w, new_h = candidate.open()
            except (OSError, RuntimeError) as exc:
                try:
                    candidate.close()
                except OSError:
                    pass
                print(f"[preview] reconnect pending: {exc}", flush=True)
                continue
            cap = candidate
            full_w, full_h = new_w, new_h
            half = full_w // 2
            device = cap._index
            ctl = _Controls(device)
            print(f"[preview] reconnected: {full_w}x{full_h} on "
                  f"/dev/video{device}", flush=True)
            return

    try:
        while True:
            try:
                frame = cap.read()
            except OSError:
                reconnect()
                continue
            if frame is None:
                continue
            n += 1
            now = time.time()
            if now - last_hud < 0.2:      # ~5 Hz UI update; keep the grab loop fast
                continue
            last_hud = now
            left, right = frame[:, :half], frame[:, half:]
            left_img.image = _fit(left, args.preview_width)
            right_img.image = _fit(right, args.preview_width)
            policy_left = _policy_input_eye(left)
            policy_right = _policy_input_eye(right)
            policy_left_img.image = policy_left
            policy_right_img.image = policy_right
            crop_y = int(round(full_h * 0.2))
            crop_size = min(full_h - crop_y, half)
            crop_x = (half - crop_size) // 2
            policy_hud.content = (
                f"`{half}×{full_h}` per eye → "
                f"rows `{crop_y}:{crop_y + crop_size}`, "
                f"cols `{crop_x}:{crop_x + crop_size}` → `224×224`\n\n"
                "These are the policy observation pixels before the encoder's "
                "stochastic RandomCrop/ColorJitter.")
            g = left.mean(axis=2)
            clipped = 100.0 * (g >= 254).mean()
            dark = 100.0 * (g <= 1).mean()
            hud.content = (
                f"**{full_w}x{full_h}**  ({half}x{full_h} per eye) · "
                f"{n / max(1e-6, now - t0):.1f} fps\n\n"
                f"mean **{g.mean():.1f}**  ·  p5 {np.percentile(g, 5):.0f}  ·  "
                f"p95 {np.percentile(g, 95):.0f}\n\n"
                f"clipped {clipped:.1f}%  ·  black {dark:.1f}%\n\n"
                f"`auto_exposure={'3 (auto)' if auto_cb.value else '1 (manual)'}` "
                f"`exposure={exp_sl.value}` `gain={gain_sl.value}`")
    except KeyboardInterrupt:
        print("\n[preview] stopping")
    finally:
        try:
            cap.close()
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
