#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live fiducial detector preview in viser — a setup tool for planar targets.

Opens the USB stereo camera, **rectifies with the production rectification**
(same ``cv2.fisheye.stereoRectify`` path as ``scripts/rectify_slam_recording.py``),
runs the fiducial detector + PnP on the LEFT eye, and shows in viser:

  * the rectified left image with detections and pose axes drawn on it,
  * a live HUD of the acceptance gates from ``specs/slam_fiducial.md``,
    each coloured PASS/FAIL,
  * a 3D scene: the camera frustum at the origin and the recovered target pose,
    so a nonsensical pose is obvious at a glance, and
  * live V4L2 exposure/gain/brightness/gamma sliders.

Run this **while physically positioning the board**, so the framing is right
before any data is collected. What it displays is what ``scripts/fiducial_gt.py``
will consume, because the rectification is identical.

The stereo baseline readout is the important one: it is the self-check from the stereo consistency check,
and it is what catches an ``aruco.detectMarkers`` / ``build_tag_corner_map``
corner-order mismatch — a fault that leaves the reprojection residual looking
perfect while the pose is wrong.

For a stricter both-eyes-required policy with fused output, see
``scripts/fiducial_stereo_preview_viser.py``.

ENV: the OpenJaws environment::

    PYTHONPATH=$PWD .venv/bin/python scripts/fiducial_preview_viser.py \
        --target charuco --squares 9x14 --square-mm 20 --marker-mm 15

    PYTHONPATH=$PWD .venv/bin/python scripts/fiducial_preview_viser.py \
        --target checkerboard --squares 10x7 --square-mm 20

Then open http://localhost:8093.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openjaws.camera.usb_capture import make_usb_capture          # noqa: E402
from openjaws.fiducial import make_target, solve_pose             # noqa: E402
from openjaws.fiducial.pnp import rotation_distance_deg           # noqa: E402
from openjaws.fiducial.preview import (add_camera_gui,            # noqa: E402
                                     build_rectifier, draw_detections,
                                     find_intrinsics, fit_width, gate_icon,
                                     matrix_to_wxyz)


def _parse_squares(s: str) -> tuple[int, int]:
    a, b = s.lower().split("x")
    return int(a), int(b)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", choices=["checkerboard", "charuco"], default="checkerboard")
    ap.add_argument("--squares", type=_parse_squares, default=(10, 7))
    ap.add_argument("--square-mm", type=float, default=20.0)
    ap.add_argument("--marker-mm", type=float, default=15.0)
    ap.add_argument("--charuco-dict", default="5x5_100")
    ap.add_argument("--intrinsics", type=Path, default=None,
                    help="stereo intrinsics JSON (default: newest fisheye calibration)")
    ap.add_argument("--balance", type=float, default=0.0)
    ap.add_argument("--fov-scale", type=float, default=1.0)
    ap.add_argument("--dy-bias", type=float, default=4.8,
                    help="rectified right-cy nudge, px (this rig measured 4.8)")
    ap.add_argument("--auto-exposure", dest="auto_exposure", action="store_true",
                    default=None,
                    help="enable UVC auto exposure at startup (persists in the "
                         "camera after exit; use --manual-exposure or the GUI "
                         "'Reset to profile' to restore the tuned manual profile)")
    ap.add_argument("--manual-exposure", dest="auto_exposure", action="store_false",
                    help="force manual exposure (the tuned profile) at startup")
    ap.add_argument("--camera", default="usb1", choices=("usb1", "usb2"))
    ap.add_argument("--usb-device", type=int, default=None)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--no-stereo", action="store_true",
                    help="skip the right eye (faster, but loses the baseline gate)")
    ap.add_argument("--preview-width", type=int, default=720)
    ap.add_argument("--port", type=int, default=8093)
    args = ap.parse_args()

    import viser

    rec = build_rectifier(find_intrinsics(args.intrinsics), args.balance,
                          args.fov_scale, args.dy_bias)
    print(f"[fidprev] intrinsics: {rec.source}  [{rec.model}]")
    print(f"[fidprev] rectified pinhole fx={rec.K_left[0,0]:.3f} "
          f"cx={rec.K_left[0,2]:.3f} cy={rec.K_left[1,2]:.3f} | "
          f"right cy={rec.K_right[1,2]:.3f} | baseline={rec.baseline_m*1000:.2f} mm")

    target = make_target(args.target, squares=args.squares,
                         square_m=args.square_mm / 1000.0,
                         marker_m=args.marker_mm / 1000.0,
                         charuco_dict=args.charuco_dict)
    print(f"[fidprev] target: {target.describe()}")

    # Let the capture auto-negotiate (as camera_preview_viser.py does), then
    # HARD-FAIL if the per-eye size differs from the calibrated one: the
    # rectification maps are only valid at that size, and silently remapping a
    # different resolution yields a wrong pose with a clean-looking residual.
    cap = make_usb_capture(args.camera, args.usb_device, None, None, args.fps)
    full_w, full_h = cap.open()
    half = full_w // 2
    print(f"[fidprev] stereo {full_w}x{full_h} -> {half}x{full_h} per eye")
    if (half, full_h) != rec.size:
        cap.close()
        raise SystemExit(
            f"[fidprev] per-eye {half}x{full_h} != calibration "
            f"{rec.size[0]}x{rec.size[1]}; the rectification maps are only valid "
            f"at the calibrated size. Pass --intrinsics for this resolution.")

    server = viser.ViserServer(port=args.port)
    print(f"[fidprev] open http://localhost:{args.port}", flush=True)

    with server.gui.add_folder("Gates"):
        hud = server.gui.add_markdown("*(warming up…)*")
    add_camera_gui(server, cap._index, tag="fidprev",
                   auto_exposure=args.auto_exposure)
    with server.gui.add_folder("View"):
        left_img = server.gui.add_image(np.zeros((8, 8, 3), np.uint8),
                                        label="left (rectified) + detections",
                                        format="jpeg")
        right_img = server.gui.add_image(np.zeros((8, 8, 3), np.uint8),
                                         label="right (rectified)", format="jpeg")

    server.scene.add_frame("/cam", axes_length=0.05, axes_radius=0.002)
    server.scene.add_camera_frustum("/cam/frustum", fov=1.4,
                                    aspect=rec.size[0] / rec.size[1],
                                    scale=0.06, color=(120, 120, 120))
    tgt = server.scene.add_frame("/target", axes_length=0.06, axes_radius=0.003)
    n, t0, last = 0, time.time(), 0.0
    try:
        while True:
            frame = cap.read()
            if frame is None:
                continue
            n += 1
            now = time.time()
            if now - last < 0.15:            # ~7 Hz UI; keep the grab loop fast
                continue
            last = now

            L = rec.left(frame[:, :half])
            det = target.detect(cv2.cvtColor(L, cv2.COLOR_RGB2GRAY))
            sol = solve_pose(det, rec.K_left, np.zeros((5, 1))) if det is not None else None

            base_txt, base_ok = "—", False
            if not args.no_stereo:
                R_ = rec.right(frame[:, half:])
                right_img.image = fit_width(R_, args.preview_width)
                if sol is not None:
                    dr = target.detect(cv2.cvtColor(R_, cv2.COLOR_RGB2GRAY))
                    if dr is not None:
                        # Seed from the left rotation: solved independently the two
                        # eyes can settle on OPPOSITE ambiguity branches (a 180 deg
                        # flip). See specs/slam_fiducial.md.
                        sr = solve_pose(dr, rec.K_right, np.zeros((5, 1)), prev_R=sol.R)
                        if sr is not None:
                            LR = sol.matrix() @ np.linalg.inv(sr.matrix())
                            b = float(np.linalg.norm(LR[:3, 3]))
                            rot = rotation_distance_deg(LR[:3, :3], np.eye(3))
                            base_ok = abs(b - rec.baseline_m) < 0.001 and rot < 0.3
                            base_txt = (f"{b*1000:.2f} mm "
                                        f"({(b-rec.baseline_m)*1000:+.2f}) · rot {rot:.2f}°")

            left_img.image = fit_width(draw_detections(L, det, sol, rec.K_left),
                                       args.preview_width)

            if sol is None:
                tgt.visible = False
                hud.content = (f"### 🔴 NO DETECTION\n\n"
                               f"target: `{args.target}` · {n/(now-t0):.1f} fps\n\n"
                               "Move the target into view / closer / better lit.")
                continue

            T_ct = sol.matrix()
            tgt.visible = True
            tgt.position = tuple(float(x) for x in T_ct[:3, 3])
            tgt.wxyz = matrix_to_wxyz(sol.R)

            dist = float(np.linalg.norm(sol.t))
            amb = sol.ambiguity_rms_ratio
            rms_ok, amb_ok = sol.rms_px < 0.5, amb > 1.5
            dist_ok = 0.25 <= dist <= 0.45
            hud.content = (
                f"### {args.target} · {n/(now-t0):.1f} fps\n\n"
                f"{gate_icon(rms_ok)} **reproj rms** {sol.rms_px:.3f} px  *(want <0.5)*\n\n"
                f"{gate_icon(amb_ok)} **ambiguity ratio** "
                f"{'∞' if not np.isfinite(amb) else f'{amb:.2f}'}  *(want >1.5)*\n\n"
                f"{gate_icon(base_ok)} **stereo baseline** {base_txt}  "
                f"*(want {rec.baseline_m*1000:.2f} ±1 mm, rot <0.3°)*\n\n"
                f"{gate_icon(dist_ok)} **distance** {dist*100:.1f} cm  *(want 25–45)*\n\n"
                f"---\n\npoints {sol.n_points}/{sol.n_detected} · "
                f"planar `{det.planar}`")
    except KeyboardInterrupt:
        print("\n[fidprev] stopping")
    finally:
        cap.close()


if __name__ == "__main__":
    main()
