#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live STEREO fiducial detection — both eyes solved, then fused, in viser.

Companion to ``scripts/fiducial_preview_viser.py`` (which uses the left eye
only). Here both rectified eyes are detected and solved independently, and the
per-frame observation policy is strict:

    left ok  AND right ok   ->  VALID   (the two poses are fused)
    left ok  XOR right ok   ->  no valid observation this time step
    neither                 ->  no valid observation

Requiring *both* is deliberate: a pose from one eye cannot be checked against
anything, whereas two independent solves give a **disagreement** that is a real
per-frame quality signal. It is the same self-check as
``specs/slam_fiducial.md``, evaluated live.

Fusion (rectified geometry makes this exact):

    A_L  = cam_L_T_target                     from the left  image
    A_R  = cam_R_T_target                     from the right image
    A_R' = cam_L_T_cam_R · A_R                right pose moved into the LEFT frame
    fused = mean(A_L, A_R')                   translation: arithmetic mean
                                              rotation:    chordal (SVD) mean

``cam_L_T_cam_R`` is exact after rectification — a pure +x translation by the
physical baseline, zero rotation — so no extra extrinsic calibration is needed.
The result is expressed in the **left** optical frame, matching the convention of
every SLAM backend and of ``gt_fiducial.npz``.

The right eye's ambiguity resolution is seeded from the left rotation: solved
independently the two eyes can settle on OPPOSITE mirror/ordering branches,
which shows up as a 180 deg disagreement (see specs/slam_fiducial.md).

ENV: the OpenJaws environment::

    PYTHONPATH=$PWD .venv/bin/python \
        scripts/fiducial_stereo_preview_viser.py \
        --target charuco --squares 9x14 --square-mm 20 --marker-mm 15

Then open http://localhost:8094.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openjaws.camera.usb_capture import make_usb_capture            # noqa: E402
from openjaws.fiducial import make_target, solve_pose               # noqa: E402
from openjaws.fiducial.pnp import rotation_distance_deg             # noqa: E402
from openjaws.fiducial.preview import (add_camera_gui, average_poses,  # noqa: E402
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
    ap.add_argument("--intrinsics", type=Path, default=None)
    ap.add_argument("--balance", type=float, default=0.0)
    ap.add_argument("--fov-scale", type=float, default=1.0)
    ap.add_argument("--dy-bias", type=float, default=4.8)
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
    ap.add_argument("--no-seed", action="store_true",
                    help="do NOT seed the right eye from the left rotation "
                         "(diagnostic: shows how often the eyes disagree by 180 deg)")
    ap.add_argument("--preview-width", type=int, default=640)
    ap.add_argument("--port", type=int, default=8094)
    args = ap.parse_args()

    import viser

    rec = build_rectifier(find_intrinsics(args.intrinsics), args.balance,
                          args.fov_scale, args.dy_bias)
    print(f"[fidstereo] intrinsics: {rec.source}  [{rec.model}]")
    print(f"[fidstereo] rectified pinhole fx={rec.K_left[0,0]:.3f} "
          f"cx={rec.K_left[0,2]:.3f} cy={rec.K_left[1,2]:.3f} | "
          f"right cy={rec.K_right[1,2]:.3f} | baseline={rec.baseline_m*1000:.2f} mm")

    target = make_target(args.target, squares=args.squares,
                         square_m=args.square_mm / 1000.0,
                         marker_m=args.marker_mm / 1000.0,
                         charuco_dict=args.charuco_dict)
    print(f"[fidstereo] target: {target.describe()}")

    cap = make_usb_capture(args.camera, args.usb_device, None, None, args.fps)
    full_w, full_h = cap.open()
    half = full_w // 2
    print(f"[fidstereo] stereo {full_w}x{full_h} -> {half}x{full_h} per eye")
    if (half, full_h) != rec.size:
        cap.close()
        raise SystemExit(
            f"[fidstereo] per-eye {half}x{full_h} != calibration "
            f"{rec.size[0]}x{rec.size[1]}; the rectification maps are only valid "
            f"at the calibrated size. Pass --intrinsics for this resolution.")

    server = viser.ViserServer(port=args.port)
    print(f"[fidstereo] open http://localhost:{args.port}", flush=True)

    with server.gui.add_folder("Observation"):
        hud = server.gui.add_markdown("*(warming up…)*")
    add_camera_gui(server, cap._index, tag="fidstereo",
                   auto_exposure=args.auto_exposure)
    with server.gui.add_folder("View"):
        left_img = server.gui.add_image(np.zeros((8, 8, 3), np.uint8),
                                        label="left (rectified) + detection",
                                        format="jpeg")
        right_img = server.gui.add_image(np.zeros((8, 8, 3), np.uint8),
                                         label="right (rectified) + detection",
                                         format="jpeg")

    # 3D scene, all in the LEFT optical frame.
    server.scene.add_frame("/camL", axes_length=0.05, axes_radius=0.002)
    server.scene.add_camera_frustum("/camL/f", fov=1.4, aspect=rec.size[0] / rec.size[1],
                                    scale=0.06, color=(90, 90, 90))
    server.scene.add_frame("/camR", axes_length=0.03, axes_radius=0.0015,
                           position=(rec.baseline_m, 0.0, 0.0))
    server.scene.add_camera_frustum("/camR/f", fov=1.4, aspect=rec.size[0] / rec.size[1],
                                    scale=0.06, color=(90, 90, 90),
                                    position=(rec.baseline_m, 0.0, 0.0))
    # Per-eye estimates (thin) + the fused one (thick), so divergence is visible.
    est_l = server.scene.add_frame("/est_left", axes_length=0.05, axes_radius=0.0015)
    est_r = server.scene.add_frame("/est_right", axes_length=0.05, axes_radius=0.0015)
    fused_f = server.scene.add_frame("/fused", axes_length=0.08, axes_radius=0.004)
    n_frames = n_valid = 0
    t0, last = time.time(), 0.0
    try:
        while True:
            frame = cap.read()
            if frame is None:
                continue
            now = time.time()
            if now - last < 0.15:              # ~7 Hz UI; keep the grab loop fast
                continue
            last = now
            n_frames += 1

            L = rec.left(frame[:, :half])
            R = rec.right(frame[:, half:])
            dl = target.detect(cv2.cvtColor(L, cv2.COLOR_RGB2GRAY))
            dr = target.detect(cv2.cvtColor(R, cv2.COLOR_RGB2GRAY))

            sl = solve_pose(dl, rec.K_left, np.zeros((5, 1))) if dl is not None else None
            sr = None
            if dr is not None:
                seed = None if (args.no_seed or sl is None) else sl.R
                sr = solve_pose(dr, rec.K_right, np.zeros((5, 1)), prev_R=seed)

            left_img.image = fit_width(draw_detections(L, dl, sl, rec.K_left),
                                       args.preview_width)
            right_img.image = fit_width(draw_detections(R, dr, sr, rec.K_right),
                                        args.preview_width)

            # ---- observation policy: BOTH eyes required -------------------- #
            if sl is None or sr is None:
                for h in (est_l, est_r, fused_f):
                    h.visible = False
                which = ("neither eye" if (sl is None and sr is None)
                         else ("right eye" if sl is None else "left eye"))
                hud.content = (
                    f"## 🔴 NO VALID OBSERVATION\n\n"
                    f"**{which}** has no detection.\n\n"
                    f"An observation requires **both** eyes: a single-eye pose "
                    f"cannot be cross-checked.\n\n---\n\n"
                    f"left `{'ok' if sl else 'none'}` · right `{'ok' if sr else 'none'}`"
                    f" · valid {n_valid}/{n_frames} ({100*n_valid/max(1,n_frames):.0f}%)"
                    f" · {n_frames/(now-t0):.1f} fps")
                continue

            # ---- fuse ------------------------------------------------------ #
            A_L = sl.matrix()                                   # cam_L_T_target
            A_R_in_L = rec.T_left_right @ sr.matrix()           # -> left frame
            fused = average_poses([A_L, A_R_in_L])

            d_t = float(np.linalg.norm(A_L[:3, 3] - A_R_in_L[:3, 3]))
            d_r = rotation_distance_deg(A_L[:3, :3], A_R_in_L[:3, :3])
            n_valid += 1

            for h, T in ((est_l, A_L), (est_r, A_R_in_L), (fused_f, fused)):
                h.visible = True
                h.position = tuple(float(x) for x in T[:3, 3])
                h.wxyz = matrix_to_wxyz(T[:3, :3])

            dist = float(np.linalg.norm(fused[:3, 3]))
            rms = max(sl.rms_px, sr.rms_px)
            agree_ok, rms_ok, dist_ok = d_t < 0.005 and d_r < 1.0, rms < 0.5, 0.25 <= dist <= 0.45
            amb = min(sl.ambiguity_rms_ratio, sr.ambiguity_rms_ratio)
            amb_ok = amb > 1.5
            hud.content = (
                f"## 🟢 VALID OBSERVATION\n\n"
                f"**fused position** "
                f"[{fused[0,3]*100:+.2f}, {fused[1,3]*100:+.2f}, {fused[2,3]*100:+.2f}] cm "
                f"· **{dist*100:.1f} cm** away\n\n"
                f"{gate_icon(agree_ok)} **L/R agreement** {d_t*1000:.2f} mm · "
                f"{d_r:.2f}°  *(want <5 mm, <1°)*\n\n"
                f"{gate_icon(rms_ok)} **reproj rms (worst eye)** {rms:.3f} px  *(want <0.5)*\n\n"
                f"{gate_icon(amb_ok)} **ambiguity ratio (worst eye)** "
                f"{'∞' if not np.isfinite(amb) else f'{amb:.2f}'}  *(want >1.5)*\n\n"
                f"{gate_icon(dist_ok)} **distance** {dist*100:.1f} cm  *(want 25–45)*\n\n"
                f"---\n\n"
                f"left {sl.n_points}pts rms {sl.rms_px:.3f} · "
                f"right {sr.n_points}pts rms {sr.rms_px:.3f}\n\n"
                f"planar `{dl.planar}`\n\n"
                f"valid {n_valid}/{n_frames} ({100*n_valid/max(1,n_frames):.0f}%)"
                f" · {n_frames/(now-t0):.1f} fps")
    except KeyboardInterrupt:
        print(f"\n[fidstereo] stopping — valid {n_valid}/{n_frames} "
              f"({100*n_valid/max(1,n_frames):.1f}%)")
    finally:
        cap.close()


if __name__ == "__main__":
    main()
