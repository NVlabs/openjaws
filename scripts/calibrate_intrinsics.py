# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Intrinsic (+ stereo) calibration for the usb1/usb2 stereo USB camera.

The usb1 camera delivers one side-by-side frame; the left and right halves are
each their own pinhole camera, so we calibrate them **independently** and then
recover the left<->right transform as a separate step.

Two modes:

  capture    Live preview from the camera. Aim a printed checkerboard around the
             frame and press SPACE to accept a view (only when the board is found
             in BOTH eyes). Saves raw left/right PNG pairs, then calibrates.

  calibrate  Run calibration over already-saved pairs: a directory with
             left/*.png + right/*.png (the layout produced by `capture` and by
             scripts/camera_record.py's PNG save).

Examples:
    # live capture + calibrate (10x7-square board, 20mm squares)
    uv run python scripts/calibrate_intrinsics.py capture \
        --board-squares 10x7 --square-mm 20 --out-dir calibration/usb1_session1

    # calibrate from frames already on disk
    uv run python scripts/calibrate_intrinsics.py calibrate \
        --board-squares 10x7 --square-mm 20 \
        --frames-dir recordings/usb1_rec_XXXX --out calibration/usb1_intrinsics.json

Board note: --board-squares is the count of SQUARES (e.g. 10x7); OpenCV works in
inner corners, so that becomes a (9, 6) pattern. Print at 100% scale, mount flat,
measure one square, and pass the measured --square-mm.
"""
from __future__ import annotations

import argparse
import datetime
import sys
import time
from pathlib import Path

import numpy as np

# Make `openjaws` importable when run as `python scripts/calibrate_intrinsics.py`
# (running a script by path puts scripts/ on sys.path, not the repo root).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from openjaws.camera.calibration import (
    detect_corners, calibrate_one_eye, calibrate_stereo, build_output,
    charuco_target, detect_charuco, charuco_object_points,
    uniform_charuco_subset, view_flatness,
    save_calibration, make_object_points, reproject, per_corner_error,
    undistort_image,
)
from openjaws.camera.usb_capture import make_usb_capture

GOOD_RMS_PX = 0.5    # "good calibration" guideline
WARN_RMS_PX = 1.0    # warn above this
# Above this, cv2 has not calibrated anything -- it has converged to a
# degenerate solution. Used to reject silent nonsense, not to judge quality.
_MAX_PLAUSIBLE_RMS_PX = 5.0

# Camera types = (capture backend, distortion model). The backend selects how
# frames are grabbed; the model selects the OpenCV calibration math.
CAMERA_TYPES = {
    "usb-standard-stereo":     {"backend": "usb", "model": "pinhole"},
    "usb-fisheye-stereo":      {"backend": "usb", "model": "fisheye"},
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_board(args):
    """Return a CharucoBoardTarget for --board charuco, else None (checkerboard).

    Kept as a single place so every entry point (calibrate, capture) picks the
    board the same way, and so --board checkerboard stays a literal no-op."""
    if getattr(args, "board", "checkerboard") != "charuco":
        return None
    if getattr(args, "marker", None):
        b = charuco_target(args.marker)
    else:
        b = charuco_target(squares=parse_board_squares(args.board_squares),
                           square_mm=args.square_mm,
                           marker_mm=args.marker_mm,
                           dict_name=args.charuco_dict)
    print(f"charuco board: {b.squares[0]}x{b.squares[1]} squares, "
          f"square={1000*b.square_m:.1f}mm marker={1000*b.marker_m:.1f}mm "
          f"dict={b.dict_name}  ({len(b._obj_all)} inner corners)")
    return b


def parse_board_squares(text: str):
    """'14x9' -> (14, 9) SQUARES (charuco convention: squaresX, squaresY)."""
    a, b = text.lower().split("x")
    return (int(a), int(b))


def parse_squares(text: str):
    """'10x7' squares -> (9, 6) inner-corner pattern_size."""
    sx, sy = (int(v) for v in text.lower().split("x"))
    if sx < 3 or sy < 3:
        raise ValueError("board must be at least 3x3 squares")
    return (sx - 1, sy - 1)


def split_lr(frame: np.ndarray):
    """Split a side-by-side frame into (left, right) halves."""
    half = frame.shape[1] // 2
    return frame[:, :half], frame[:, half:]


def calibrate_pairs(pairs, pattern_size, square_mm, legacy=False,
                    model="pinhole", board=None, min_corners=6):
    """Detect corners in (left_rgb, right_rgb) pairs and calibrate both eyes
    independently, plus stereo over the dual-eye views. ``model`` is
    ``"pinhole"`` or ``"fisheye"``.

    ``board`` is None for the CHECKERBOARD target (the default), or
    a ``CharucoBoardTarget``. The difference is not cosmetic: a checkerboard view
    is all-or-nothing, whereas charuco returns whatever subset of corners it can
    identify, so object points vary per view and the stereo pairing is by corner
    ID rather than by "both eyes saw the whole board".

    Returns (left_result, right_result, stereo_result_or_None, stats).
    """
    left_pts, right_pts = [], []        # per-eye, independent
    left_idx, right_idx = [], []        # source pair index per detected view
    left_obj, right_obj = [], []        # charuco only: per-view object points
    both_left, both_right = [], []      # aligned, dual-eye only (for stereo)
    both_obj, both_ids = [], []
    both_detect = []                    # (pair_idx, cl, il, cr, ir) per dual-eye view
    image_size = None
    n_left_only = n_right_only = n_neither = 0

    for i, (li, ri) in enumerate(pairs):
        if image_size is None:
            h, w = li.shape[:2]
            image_size = (w, h)
        if board is None:
            cl = detect_corners(li, pattern_size, legacy=legacy)
            cr = detect_corners(ri, pattern_size, legacy=legacy)
            ol = or_ = None
        else:
            # A view carrying only a handful of corners is a poorly-conditioned
            # observation: it constrains the pose weakly, and its corners are
            # usually the ones that were hardest to localise in the first place.
            # Dropping those below --min-corners is what min_corners does here.
            dl = detect_charuco(li, board, min_corners=min_corners)
            dr = detect_charuco(ri, board, min_corners=min_corners)
            cl, il = dl if dl is not None else (None, None)
            cr, ir = dr if dr is not None else (None, None)
            ol = charuco_object_points(board, il) if cl is not None else None
            or_ = charuco_object_points(board, ir) if cr is not None else None
        if cl is not None:
            left_pts.append(cl); left_idx.append(i)
            if ol is not None:
                left_obj.append(ol)
        if cr is not None:
            right_pts.append(cr); right_idx.append(i)
            if or_ is not None:
                right_obj.append(or_)
        if cl is not None and cr is not None:
            if board is None:
                both_left.append(cl); both_right.append(cr)
            else:
                # Pair by CORNER ID, not by position in the list: the two eyes
                # generally identify different, partly-overlapping subsets, and
                # zipping them positionally would silently match corner k of the
                # left view to a DIFFERENT board corner in the right one.
                common, li_idx, ri_idx = np.intersect1d(
                    il, ir, assume_unique=True, return_indices=True)
                if len(common) >= 6:
                    both_left.append(cl[li_idx])
                    both_right.append(cr[ri_idx])
                    both_obj.append(charuco_object_points(board, common))
                    both_ids.append(common)
                    # Kept so write_stereo_views() can show WHICH pairs the
                    # stereo solve used and which of their corners survived the
                    # uniform-count reduction. Detections only, no images.
                    both_detect.append((i, cl, il, cr, ir))
        elif cl is not None:
            n_left_only += 1
        elif cr is not None:
            n_right_only += 1
        else:
            n_neither += 1

    if image_size is None:
        raise RuntimeError("no image pairs to calibrate")

    # cv2.fisheye.stereoCalibrate needs the SAME point count in every view, which
    # charuco's partial views violate. Reduce to views sharing a common corner
    # set. Pinhole has no such restriction and is left at full coverage.
    stereo_kept, stereo_common = [], []
    if board is not None and model == "fisheye" and both_ids:
        keep, common = uniform_charuco_subset(both_ids)
        if len(common) >= 6 and len(keep) >= 3:
            stereo_kept = [both_detect[v] for v in keep]
            stereo_common = [int(x) for x in common]
            sel_l, sel_r, sel_o = [], [], []
            for v in keep:
                pos = np.searchsorted(both_ids[v], common)
                sel_l.append(both_left[v][pos])
                sel_r.append(both_right[v][pos])
                sel_o.append(charuco_object_points(board, common))
            print(f"… fisheye stereo: {len(keep)}/{len(both_ids)} views x "
                  f"{len(common)} common corners = {len(keep)*len(common)} point "
                  f"observations (cv2.fisheye.stereoCalibrate needs a uniform "
                  f"point count; subset chosen to maximise this product)")
            both_left, both_right, both_obj = sel_l, sel_r, sel_o
        else:
            print(f"… fisheye stereo: only {len(common)} corners common to "
                  f"{len(keep)} views — too few; skipping stereo. Recapture with "
                  f"more views where the SAME part of the board is visible to "
                  f"both eyes.")
            both_left, both_right, both_obj = [], [], []

    def _solve_eye(pts, objs, vidx, eye):
        """Calibrate one eye, retrying without the flattest views if the fisheye
        initialiser refuses them. Dropping is reported, never silent: a view that
        was captured and then discarded should be visible to whoever reads the
        coverage numbers."""
        if not objs or model != "fisheye":
            return calibrate_one_eye(pts, pattern_size, square_mm, image_size,
                                     view_indices=vidx, model=model,
                                     object_points=objs or None)
        flat = np.array([view_flatness(o, p) for o, p in zip(objs, pts)])
        order = np.argsort(flat)              # flattest (most degenerate) first
        for n_drop in range(0, max(1, len(pts) // 3)):
            keep = sorted(order[n_drop:])
            if len(keep) < 5:
                break
            try:
                res = calibrate_one_eye([pts[k] for k in keep], pattern_size,
                                        square_mm, image_size,
                                        view_indices=[vidx[k] for k in keep],
                                        model=model,
                                        object_points=[objs[k] for k in keep])
                # cv2.fisheye.calibrate does not always RAISE on a degenerate
                # setup -- it can also "converge" to nonsense. Observed on a real
                # capture: rms 883 px and 426 px returned without error. Treat an
                # implausible residual as a failure, or the retry loop happily
                # reports the first garbage solution as success.
                if res.rms_px > _MAX_PLAUSIBLE_RMS_PX:
                    raise RuntimeError(
                        f"converged to rms={res.rms_px:.1f}px, which is not a "
                        f"calibration")
                if n_drop:
                    dropped = [vidx[k] for k in sorted(order[:n_drop])]
                    print(f"… {eye}: dropped {n_drop} near-fronto-parallel view(s) "
                          f"{dropped} that the fisheye initialiser could not use "
                          f"(a flat board makes the homography rotation singular)")
                return res
            except Exception:
                continue
        raise RuntimeError(
            f"{eye}: fisheye calibration failed even after dropping the flattest "
            f"views — recapture with more out-of-plane TILT (aim 20-45 deg on "
            f"every view; a board held flat to the sensor is unusable)")

    left = _solve_eye(left_pts, left_obj, left_idx, "left")
    right = _solve_eye(right_pts, right_obj, right_idx, "right")

    stereo = None
    if len(both_left) >= 3:
        stereo = calibrate_stereo(both_left, both_right, pattern_size,
                                  square_mm, image_size, left, right,
                                  model=model, object_points=both_obj or None)
    else:
        print(f"… skipping stereo: only {len(both_left)} dual-eye view(s) "
              "(need >= 3)")

    # Say what the threshold removed. A filter that quietly shrinks the input
    # reads as "these were the views I had" when it is really "these are the
    # ones that survived", and the difference matters when the discarded views
    # were the peripheral ones holding the distortion terms down.
    if board is not None and min_corners > 6:
        dropped = len(pairs) - len(left_pts)
        if dropped:
            print(f"… --min-corners {min_corners}: {dropped}/{len(pairs)} view(s) "
                  f"dropped for too few corners (left eye)")

    stats = {
        "pairs": len(pairs), "left_detected": len(left_pts),
        "right_detected": len(right_pts), "both_detected": len(both_left),
        "left_only": n_left_only, "right_only": n_right_only,
        "neither": n_neither, "image_size": image_size,
        "min_corners": min_corners,
        "corners_per_view": (
            [int(len(o)) for o in left_obj] if left_obj else None),
        "stereo_kept": stereo_kept,          # [(pair_idx, cl, il, cr, ir)]
        "stereo_common_ids": stereo_common,
    }
    return left, right, stereo, stats


def report(camera, pattern_size, square_mm, left, right, stereo, stats,
           model="pinhole", board=None):
    """Print a human-readable summary and return the output document."""
    print(f"\n=== calibration summary  [{camera} · {model}] "
          f"({stats['both_detected']}/{stats['pairs']} pairs detected in both "
          "eyes) ===")
    for name, res in (("left", left), ("right", right)):
        flag = ("  ✓" if res.rms_px <= GOOD_RMS_PX
                else "  ⚠ high" if res.rms_px > WARN_RMS_PX else "")
        print(f"{name:>6}: {res.n_views} views  rms={res.rms_px:.3f}px{flag}  "
              f"fx={res.fx:.1f} fy={res.fy:.1f} cx={res.cx:.1f} cy={res.cy:.1f}")
    if stereo is not None:
        flag = "  ⚠ high" if stereo.rms_px > WARN_RMS_PX else ""
        print(f"stereo: {stereo.n_views} views  rms={stereo.rms_px:.3f}px{flag}  "
              f"baseline={stereo.baseline_mm:.1f}mm")
    cpv = stats.get("corners_per_view")
    if cpv:
        print(f"charuco corners/view (left): median {int(np.median(cpv))}, "
              f"min {min(cpv)}, max {max(cpv)} of {len(board._obj_all)} on the board")
    # Plausibility hints.
    w, h = stats["image_size"]
    for name, res in (("left", left), ("right", right)):
        if abs(res.cx - w / 2) > 0.25 * w or abs(res.cy - h / 2) > 0.25 * h:
            print(f"  note: {name} principal point is far from image center — "
                  "check capture diversity.")
    extra = None
    if board is not None:
        extra = {"type": "charuco", "squares": list(board.squares),
                 "marker_mm": 1000.0 * board.marker_m,
                 "dict": board.dict_name,
                 "n_board_corners": int(len(board._obj_all))}
    return build_output(camera, pattern_size, square_mm,
                        left=left, right=right, stereo=stereo, model=model,
                        board_extra=extra)


# ---------------------------------------------------------------------------
# Reprojection QA images
# ---------------------------------------------------------------------------

# Drawn in RGB (imageio writes RGB).
_GREEN = (0, 220, 0)      # detected corners
_RED = (255, 40, 40)      # reprojected corners
_CYAN = (0, 200, 255)     # magnified residual vectors
_RESIDUAL_GAIN = 20.0     # residuals are sub-pixel; magnify so they're visible


def _draw_reproj_eye(img_rgb, objp, res, idx, eye_name, pattern_size,
                     model="pinhole"):
    """Return a copy of ``img_rgb`` with detected (green) vs reprojected (red)
    corners and magnified residuals drawn for source view ``idx`` (or just the
    raw image + a 'not detected' note if this eye missed that view)."""
    import cv2
    out = np.ascontiguousarray(img_rgb[..., :3]).copy()
    pos = {v: k for k, v in enumerate(res.view_indices)}.get(idx)
    if pos is None:
        cv2.putText(out, f"{eye_name}: board not detected", (12, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, _RED, 2)
        return out, None
    detected = np.asarray(res.image_points[pos]).reshape(-1, 2)
    proj = reproject(objp, res.rvecs[pos], res.tvecs[pos], res.K, res.dist,
                     model=model)
    errs = per_corner_error(detected, proj)
    for (dx, dy), (px, py) in zip(detected, proj):
        # Magnified residual so sub-pixel error direction is visible.
        ex = px + (px - dx) * _RESIDUAL_GAIN
        ey = py + (py - dy) * _RESIDUAL_GAIN
        cv2.line(out, (round(px), round(py)), (round(ex), round(ey)), _CYAN, 1,
                 cv2.LINE_AA)
        cv2.circle(out, (round(dx), round(dy)), 5, _GREEN, 1, cv2.LINE_AA)
        cv2.drawMarker(out, (round(px), round(py)), _RED,
                       cv2.MARKER_TILTED_CROSS, 9, 1, cv2.LINE_AA)
    rms = float(np.sqrt(np.mean(errs ** 2)))
    cv2.putText(out, f"{eye_name}  rms={rms:.3f}px  max={errs.max():.3f}px",
                (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, _GREEN, 2, cv2.LINE_AA)
    return out, rms


def render_reprojection_images(pairs, pattern_size, square_mm, left, right,
                              out_path, model="pinhole"):
    """Save annotated reprojection and undistortion PNGs for each view."""
    import imageio.v2 as imageio
    import cv2
    objp = make_object_points(pattern_size, square_mm)
    out_path = Path(out_path)
    out_path.mkdir(parents=True, exist_ok=True)
    n = len(pairs)
    for i, (li, ri) in enumerate(pairs):
        fl, _ = _draw_reproj_eye(li, objp, left, i, "LEFT", pattern_size, model)
        fr, _ = _draw_reproj_eye(ri, objp, right, i, "RIGHT", pattern_size, model)
        top = np.concatenate([fl, fr], axis=1)
        cv2.putText(top, f"view {i + 1}/{n}   green=detected  red=reprojected"
                    f"  cyan=residual x{int(_RESIDUAL_GAIN)}",
                    (12, top.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)
        # Bottom row: undistorted eyes (the visual payoff — board edges should
        # straighten). balance=1 keeps all pixels so nothing is cropped away.
        ul = undistort_image(li[..., :3], left.K, left.dist, model=model,
                             balance=1.0)
        ur = undistort_image(ri[..., :3], right.K, right.dist, model=model,
                             balance=1.0)
        bottom = np.ascontiguousarray(np.concatenate([ul, ur], axis=1))
        cv2.putText(bottom, f"undistorted ({model})", (12, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, _GREEN, 2, cv2.LINE_AA)
        imageio.imwrite(out_path / f"{i:04d}.png", np.concatenate([top, bottom], axis=0))
    print(f"✓ wrote {n} reprojection PNGs → {out_path}")


def write_stereo_views(pairs, stats, out_dir) -> int:
    """Annotate the pairs the fisheye stereo solve actually used.

    ``cv2.fisheye.stereoCalibrate`` needs the same point count in every view, so
    only corners in the id set common to EVERY kept view are used -- typically a
    minority of what was detected. Nothing in the summary shows which pairs those
    were, or how much evidence the constraint discarded, and that is precisely
    what you need to see to improve the next capture. Green = used, yellow =
    detected but outside the common set (it still fed the per-eye fit).
    """
    kept = stats.get("stereo_kept") or []
    common = set(stats.get("stereo_common_ids") or [])
    if not kept or not common:
        return 0
    try:
        import cv2
    except ImportError:
        return 0

    out = Path(out_dir) / "stereo-views"
    out.mkdir(parents=True, exist_ok=True)
    n_avail = 0
    for pair_idx, cl, il, cr, ir in kept:
        left_rgb, right_rgb = pairs[pair_idx]
        lb = np.ascontiguousarray(left_rgb[:, :, ::-1])
        rb = np.ascontiguousarray(right_rgb[:, :, ::-1])
        for img, pts, ids in ((lb, cl, il), (rb, cr, ir)):
            for (x, y), cid in zip(np.asarray(pts).reshape(-1, 2),
                                   np.asarray(ids).ravel()):
                used = int(cid) in common
                cv2.circle(img, (int(x), int(y)), 9 if used else 6,
                           (0, 255, 0) if used else (0, 220, 255),
                           -1 if used else 2, cv2.LINE_AA)
        n_avail += len(np.intersect1d(np.asarray(il).ravel(),
                                      np.asarray(ir).ravel()))
        canvas = np.hstack([lb, np.full((lb.shape[0], 8, 3), 255, np.uint8), rb])
        cv2.putText(canvas, f"pair {pair_idx:02d}   green = {len(common)} corners "
                            f"USED by the stereo fit   yellow = detected but unused",
                    (20, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3,
                    cv2.LINE_AA)
        cv2.imwrite(str(out / f"pair_{pair_idx:02d}.jpg"), canvas,
                    [cv2.IMWRITE_JPEG_QUALITY, 90])

    used = len(kept) * len(common)
    (out / "README.txt").write_text(
        f"{len(kept)} views x {len(common)} common corners = {used} point "
        f"observations fed cv2.fisheye.stereoCalibrate.\n"
        f"kept pairs: {[k[0] for k in kept]}\n\n"
        f"shared corners available across these pairs : {n_avail}\n"
        f"actually used                               : {used}\n"
        f"discarded by the uniform-count constraint   : {n_avail - used}"
        f" ({100.0 * (n_avail - used) / max(1, n_avail):.0f}%)\n\n"
        "green  = corner in the common id set, USED by the stereo solve\n"
        "yellow = detected but outside the common set, ignored by the stereo\n"
        "         solve (it still contributed to the per-eye calibration)\n\n"
        "A corner is only used if it appears in EVERY kept view, in both eyes.\n"
        "To raise the count, keep the whole board visible in both eyes across\n"
        "more views -- that grows the intersection, which is the scarce resource.\n")
    print(f"… wrote {len(kept)} annotated stereo pair(s) -> {out}")
    return len(kept)


def _run_one_model(args, pairs, pattern_size, model, out_path, board=None):
    """Calibrate + report + save (+ QA images) for a single distortion model.
    Returns the output doc, or raises on failure."""
    print(f"\n--- {model} model ---")
    left, right, stereo, stats = calibrate_pairs(
        pairs, pattern_size, args.square_mm, legacy=args.legacy_detector,
        model=model, board=board,
        min_corners=getattr(args, "min_corners", 6))
    doc = report(args.camera_type, pattern_size, args.square_mm,
                 left, right, stereo, stats, model=model, board=board)
    save_calibration(out_path, doc)
    print(f"✓ wrote {out_path}")
    if board is not None and not getattr(args, "no_stereo_views", False):
        try:
            write_stereo_views(pairs, stats, Path(out_path).parent)
        except Exception as e:  # noqa: BLE001
            # Diagnostics must never cost you a calibration that already solved.
            print(f"… stereo-views skipped: {type(e).__name__}: {e}")
    if not args.no_reproj_images and board is not None:
        # The reprojection images assume ONE fixed object-point grid per view,
        # which charuco does not have. Skipping loudly beats drawing an overlay that
        # silently pairs the wrong corners.
        print("… skipping reprojection images (not supported for charuco yet)")
    elif not args.no_reproj_images:
        image_dir = (Path(args.reproj_images) if args.reproj_images and not args.both_models
               else Path(out_path).with_suffix("").with_name(
                   Path(out_path).stem + "_reproj"))
        render_reprojection_images(pairs, pattern_size, args.square_mm,
                                  left, right, image_dir, model=model)
    return doc


def finalize(args, pairs):
    """Shared tail for both modes: calibrate, report, save, optional QA images.

    With ``--both-models`` runs pinhole AND fisheye, each isolated so one
    failing (e.g. fisheye ill-conditioning on a low-distortion lens) can't abort
    the other; writes a per-model JSON and prints a comparison.
    """
    board = make_board(args)
    if board is None:
        pattern_size = parse_squares(args.board_squares)
        what = f"{pattern_size} inner-corner checkerboard"
    else:
        # Charuco: pattern_size is only carried through so the output JSON keeps
        # its board metadata. Detection uses the board object.
        pattern_size = (board.squares[0] - 1, board.squares[1] - 1)
        what = f"{board.squares[0]}x{board.squares[1]} charuco board"
    if args.both_models:
        models = ["pinhole", "fisheye"]
    else:
        models = [CAMERA_TYPES[args.camera_type]["model"]]
    print(f"detecting {what} in {len(pairs)} pairs "
          f"({args.camera_type}; models: {', '.join(models)}) …")

    results = {}
    for model in models:
        if len(models) == 1:
            out_path = args.out
        else:
            out_path = str(Path(args.out).with_suffix("").with_name(
                Path(args.out).stem + f"_{model}.json"))
        try:
            results[model] = (_run_one_model(args, pairs, pattern_size, model,
                                             out_path, board=board), out_path)
        except Exception as e:                      # noqa: BLE001
            results[model] = None
            print(f"✗ {model} calibration FAILED: {e}")

    if len(models) > 1:
        print("\n=== both-models summary ===")
        for model in models:
            r = results.get(model)
            if r is None:
                print(f"  {model:8s}: FAILED (see message above)")
                continue
            doc, path = r
            le, ri = doc["left"], doc["right"]
            st = doc.get("stereo", {})
            print(f"  {model:8s}: left rms={le['rms_px']:.3f}px "
                  f"right rms={ri['rms_px']:.3f}px  "
                  f"baseline={st.get('baseline_mm', float('nan')):.2f}mm  -> {path}")
        ok = [m for m in models if results.get(m)]
        if not ok:
            raise RuntimeError("both models failed to calibrate")
        print("  (lower per-eye RMS + a physically-plausible baseline = the "
              "model that fits this lens)")


# ---------------------------------------------------------------------------
# calibrate mode (from saved frames)
# ---------------------------------------------------------------------------

def load_pairs_from_dir(frames_dir: Path):
    """Load (left_rgb, right_rgb) pairs from a dir.

    Supports two layouts:
      * left/*.png + right/*.png  (camera_record.py PNG save; this script's capture)
      * *.png that are themselves side-by-side frames (split here).
    """
    import imageio.v2 as imageio
    ldir, rdir = frames_dir / "left", frames_dir / "right"
    if ldir.is_dir() and rdir.is_dir():
        lfiles = sorted(ldir.glob("*.png"))
        rfiles = sorted(rdir.glob("*.png"))
        n = min(len(lfiles), len(rfiles))
        if n == 0:
            raise RuntimeError(f"no PNGs under {ldir} / {rdir}")
        if len(lfiles) != len(rfiles):
            print(f"warning: left has {len(lfiles)} frames, right has "
                  f"{len(rfiles)}; using first {n}")
        return [(np.asarray(imageio.imread(lf)), np.asarray(imageio.imread(rf)))
                for lf, rf in zip(lfiles[:n], rfiles[:n])]
    # Fall back to side-by-side frames in the directory root.
    files = sorted(frames_dir.glob("*.png"))
    if not files:
        raise RuntimeError(
            f"no left/ + right/ subdirs and no *.png in {frames_dir}")
    return [split_lr(np.asarray(imageio.imread(f))) for f in files]


def cmd_calibrate(args):
    frames_dir = Path(args.frames_dir)
    print(f"loading frames from {frames_dir}/ …")
    pairs = load_pairs_from_dir(frames_dir)
    finalize(args, pairs)


# ---------------------------------------------------------------------------
# capture mode (live)
# ---------------------------------------------------------------------------

#: Full side-by-side frame width the HUD sizes were originally tuned at.
_HUD_REF_W = 1600.0


def hud_scale(frame_w: int) -> float:
    """HUD font/marker scale for a full side-by-side frame ``frame_w`` wide.

    The preview window is ``WINDOW_NORMAL``, so the frame is shrunk to fit the
    screen — at 3200x1200 that is roughly a third on a laptop panel, which took
    text drawn at a fixed 0.8 down to an unreadable ~0.27. Scaling with the
    frame keeps the HUD the same *apparent* size at every capture resolution
    instead of shrinking as the camera gets better.
    """
    return max(1.0, frame_w / _HUD_REF_W)


class CoverageTracker:
    """Per-eye frame-coverage grid over accepted views.

    Fisheye distortion is only constrained where the board actually went, so a
    calibration that misses the edges/corners extrapolates garbage there. This
    tracks which grid cells of each eye the accepted boards have touched and
    draws a live heatmap (red = never reached, green = covered) plus the current
    board's cells (yellow), so the operator can deliberately fill every zone —
    especially the periphery.
    """

    def __init__(self, eye_size, grid):
        self.w, self.h = int(eye_size[0]), int(eye_size[1])
        self.cols, self.rows = int(grid[0]), int(grid[1])
        self.count_l = np.zeros((self.rows, self.cols), int)
        self.count_r = np.zeros((self.rows, self.cols), int)
        self._history = []          # (mask_l, mask_r) per accepted view, for undo

    def _mask(self, corners):
        m = np.zeros((self.rows, self.cols), bool)
        if corners is None:
            return m
        pts = np.asarray(corners).reshape(-1, 2)
        cx = np.clip((pts[:, 0] / self.w * self.cols).astype(int), 0, self.cols - 1)
        cy = np.clip((pts[:, 1] / self.h * self.rows).astype(int), 0, self.rows - 1)
        m[cy, cx] = True
        return m

    def add(self, cl, cr):
        ml, mr = self._mask(cl), self._mask(cr)
        self.count_l += ml
        self.count_r += mr
        self._history.append((ml, mr))

    def pop(self):
        if self._history:
            ml, mr = self._history.pop()
            self.count_l -= ml
            self.count_r -= mr

    def stats(self):
        total = self.rows * self.cols
        return int((self.count_l > 0).sum()), int((self.count_r > 0).sum()), total

    def draw(self, cv2, preview_bgr, cur_cl, cur_cr, alpha=0.30):
        """Tint each eye half by coverage, then outline the live board's cells."""
        cw, ch = self.w / self.cols, self.h / self.rows
        overlay = preview_bgr.copy()
        for count, xoff in ((self.count_l, 0), (self.count_r, self.w)):
            for r in range(self.rows):
                for c in range(self.cols):
                    x0, y0 = int(xoff + c * cw), int(r * ch)
                    x1, y1 = int(xoff + (c + 1) * cw), int((r + 1) * ch)
                    col = (0, 150, 0) if count[r, c] > 0 else (0, 0, 200)  # BGR
                    cv2.rectangle(overlay, (x0, y0), (x1, y1), col, -1)
        cv2.addWeighted(overlay, alpha, preview_bgr, 1 - alpha, 0, preview_bgr)
        # Grid lines + current-board cells (yellow) on top, opaque.
        for cur, xoff in ((self._mask(cur_cl), 0), (self._mask(cur_cr), self.w)):
            for r in range(self.rows):
                for c in range(self.cols):
                    x0, y0 = int(xoff + c * cw), int(r * ch)
                    x1, y1 = int(xoff + (c + 1) * cw), int((r + 1) * ch)
                    cv2.rectangle(preview_bgr, (x0, y0), (x1, y1), (70, 70, 70), 1)
                    if cur[r, c]:
                        cv2.rectangle(preview_bgr, (x0 + 1, y0 + 1),
                                      (x1 - 1, y1 - 1), (0, 255, 255), 2)
        cl_n, cr_n, tot = self.stats()
        done = cl_n >= tot and cr_n >= tot
        col = (0, 220, 0) if done else (0, 200, 255)
        # ASCII only: cv2's Hershey fonts have no glyph for non-ASCII and draw
        # "???" instead, which the scaled-up HUD makes impossible to miss.
        msg = (f"coverage  L {cl_n}/{tot}  R {cr_n}/{tot}"
               + ("  FULL" if done else "  -- fill RED cells (reach edges/corners)"))
        s = hud_scale(preview_bgr.shape[1])
        cv2.putText(preview_bgr, msg, (int(12 * s), int(54 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65 * s, col,
                    max(2, round(2 * s)), cv2.LINE_AA)


def _detect_eye(img, pattern_size, args, board):
    """Detect on one eye. Checkerboard -> all-or-nothing corners; charuco ->
    whatever subset carries an ID. Returns (N,1,2) corners or None, so the
    preview/coverage code below is identical for both."""
    if board is None:
        return detect_corners(img, pattern_size, legacy=args.legacy_detector)
    d = detect_charuco(img, board)
    return None if d is None else d[0]


def _draw_overlay(cv2, frame_bgr, pattern_size, cl, cr, n_accepted, target,
                  board=None):
    """Draw detected corners + a HUD on a BGR preview frame (in place)."""
    half = frame_bgr.shape[1] // 2
    # Sized off the FULL frame, not the per-eye half, so both HUDs match: the
    # window scales the whole side-by-side frame as one image.
    s = hud_scale(frame_bgr.shape[1])
    thick = max(2, round(2 * s))
    for corners, sub in ((cl, frame_bgr[:, :half]), (cr, frame_bgr[:, half:])):
        if corners is None:
            continue
        if board is None:
            cv2.drawChessboardCorners(sub, pattern_size, corners, True)
        else:
            # drawChessboardCorners needs a FULL pattern_size grid, which a
            # partial charuco view does not have; draw the points instead.
            for x, y in np.asarray(corners).reshape(-1, 2):
                cv2.circle(sub, (int(x), int(y)), max(4, round(4 * s)),
                           (0, 255, 0), -1)
            cv2.putText(sub, f"{len(np.asarray(corners).reshape(-1, 2))} corners",
                        (int(12 * s), int(84 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6 * s, (0, 255, 0), thick, cv2.LINE_AA)
    both = cl is not None and cr is not None
    color = (0, 255, 0) if both else (0, 165, 255)
    status = ("BOTH - SPACE to accept" if both
              else f"L={'ok' if cl is not None else '--'} "
                   f"R={'ok' if cr is not None else '--'}")
    cv2.putText(frame_bgr, f"accepted {n_accepted}/{target}   {status}",
                (int(12 * s), int(28 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                0.8 * s, color, thick, cv2.LINE_AA)
    cv2.putText(frame_bgr, "SPACE accept   u undo   c calibrate   q quit",
                (int(12 * s), frame_bgr.shape[0] - int(16 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (255, 255, 255),
                max(1, round(s)), cv2.LINE_AA)
    cv2.line(frame_bgr, (half, 0), (half, frame_bgr.shape[0]), (80, 80, 80), 1)


def _save_pair(out_dir: Path, idx, left_rgb, right_rgb):
    import imageio.v2 as imageio
    for sub, img in (("left", left_rgb), ("right", right_rgb)):
        d = out_dir / sub
        d.mkdir(parents=True, exist_ok=True)
        imageio.imwrite(d / f"{idx:04d}.png", img)


def cmd_capture(args):
    board = make_board(args)
    if board is None:
        pattern_size = parse_squares(args.board_squares)
    else:
        pattern_size = (board.squares[0] - 1, board.squares[1] - 1)
    out_dir = Path(args.out_dir)

    uw, uh = ((None, None) if not args.usb_size
              else (int(x) for x in args.usb_size.lower().split("x")))
    cap = make_usb_capture(args.camera, args.usb_device, uw, uh, args.fps)
    src = args.camera
    w, h = cap.open()
    print(f"{args.camera_type} [{src}] ready ({w}x{h} = 2x {w // 2}x{h}); "
          f"board={'charuco ' + str(board.squares) if board is not None else str(pattern_size) + ' inner corners'}, "
          f"square={args.square_mm}mm")

    cv2 = None
    if not args.no_preview:
        try:
            import cv2 as _cv2
            _cv2.namedWindow("calibrate", _cv2.WINDOW_NORMAL)
            cv2 = _cv2
        except Exception as e:
            print(f"(no GUI preview: {e}); falling back to headless auto-accept")

    accepted = 0  # number of saved pairs (frame index for filenames)
    calibrate_now = True  # 'q' quits without solving; 'c'/target reached solves
    try:
        if cv2 is not None:
            accepted, calibrate_now = _capture_interactive(
                cv2, cap, pattern_size, out_dir, args, board=board)
        else:
            accepted = _capture_headless(cap, pattern_size, out_dir, args,
                                         board=board)
    finally:
        cap.close()
        if cv2 is not None:
            cv2.destroyAllWindows()

    if not calibrate_now:
        print(f"\nquit — {accepted} view(s) saved in {out_dir}/ (not calibrated). "
              "Re-solve later with `calibrate --frames-dir`.")
        return
    if accepted < 3:
        print(f"\nonly {accepted} view(s) captured — need >= 3 to calibrate. "
              "Run `calibrate --frames-dir` later when you have more.")
        return
    print(f"\ncalibrating from {accepted} captured pair(s) in {out_dir}/ …")
    finalize(args, load_pairs_from_dir(out_dir))


def _capture_interactive(cv2, cap, pattern_size, out_dir, args, board=None):
    """Returns (accepted, calibrate_now). 'q' quits without solving, 'c' and
    reaching --num-views solve."""
    accepted = 0
    cover = None                         # built once we know the eye size
    if not args.no_coverage:
        gcols, grows = (int(x) for x in args.coverage_grid.lower().split("x"))
    while True:
        frame = cap.read()
        if frame is None:
            time.sleep(0.005)
            continue
        left, right = split_lr(frame)
        cl = _detect_eye(left, pattern_size, args, board)
        cr = _detect_eye(right, pattern_size, args, board)
        # .copy(), NOT np.ascontiguousarray: `frame` is itself a reversed view of
        # the capture buffer, so reversing it back yields a C-contiguous array
        # that ascontiguousarray returns AS-IS. The preview then aliased the very
        # pixels _save_pair writes, burning the HUD -- grid lines, corner dots and
        # text -- into every saved pair. Live detection looked perfect (104/104
        # corners) while the re-detection finalize() runs over those PNGs saw a
        # defaced board and collapsed to ~29, taking the stereo fit with it.
        preview = frame[:, :, ::-1].copy()                 # RGB -> BGR
        if not args.no_coverage:
            if cover is None:
                cover = CoverageTracker((left.shape[1], left.shape[0]),
                                        (gcols, grows))
            cover.draw(cv2, preview, cl, cr)   # heatmap under the corners/HUD
        _draw_overlay(cv2, preview, pattern_size, cl, cr, accepted,
                      args.num_views, board=board)
        cv2.imshow("calibrate", preview)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            return accepted, False
        if key == ord("c"):
            return accepted, True
        if key == ord("u") and accepted > 0:
            accepted -= 1
            for sub in ("left", "right"):
                p = out_dir / sub / f"{accepted:04d}.png"
                if p.exists():
                    p.unlink()
            if cover is not None:
                cover.pop()
            print(f"undid view {accepted}")
        if key == ord(" ") and cl is not None and cr is not None:
            _save_pair(out_dir, accepted,
                       np.ascontiguousarray(left), np.ascontiguousarray(right))
            if cover is not None:
                cover.add(cl, cr)
            accepted += 1
            cov_msg = ""
            if cover is not None:
                cl_n, cr_n, tot = cover.stats()
                cov_msg = f"  [coverage L {cl_n}/{tot} R {cr_n}/{tot}]"
            print(f"accepted view {accepted}/{args.num_views}{cov_msg}")
            if accepted >= args.num_views:
                print("reached target view count.")
                return accepted, True


def _capture_headless(cap, pattern_size, out_dir, args, board=None):
    """No-GUI fallback: auto-accept dual-eye detections, spaced by --auto-every
    frames, until --num-views is reached."""
    print(f"headless capture: auto-accepting up to {args.num_views} dual-eye "
          f"views (1 every {args.auto_every} frames). Move the board between "
          "shots. Ctrl-C to stop early.")
    accepted = 0
    seen = 0
    while accepted < args.num_views:
        frame = cap.read()
        if frame is None:
            time.sleep(0.005)
            continue
        seen += 1
        if seen % args.auto_every != 0:
            continue
        left, right = split_lr(frame)
        cl = _detect_eye(left, pattern_size, args, board)
        cr = _detect_eye(right, pattern_size, args, board)
        if cl is not None and cr is not None:
            _save_pair(out_dir, accepted,
                       np.ascontiguousarray(left), np.ascontiguousarray(right))
            accepted += 1
            print(f"  accepted view {accepted}/{args.num_views}")
    return accepted


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Intrinsic + stereo calibration for the usb1/usb2 stereo "
                    "camera.")
    sub = parser.add_subparsers(dest="mode", required=True)

    def add_common(p):
        p.add_argument("--camera-type", choices=tuple(CAMERA_TYPES),
                       default="usb-standard-stereo",
                       help="camera type = capture backend + distortion model "
                            "(default: usb-standard-stereo). Fisheye types use "
                            "the Kannala-Brandt model.")
        p.add_argument("--camera", choices=("usb1", "usb2"), default="usb1",
                       help="which USB stereo slot (usb-* types only; "
                            "default: usb1)")
        p.add_argument("--board", choices=("checkerboard", "charuco"),
                       default="checkerboard",
                       help="calibration target. DEFAULT checkerboard — the "
                            "fixed-grid detector. 'charuco' accepts "
                            "PARTIAL views (each corner is identified by the "
                            "surrounding ArUco markers), which is what lets the "
                            "board reach the frame edges where fisheye "
                            "distortion and the principal point are actually "
                            "constrained, and gives an exact per-corner "
                            "left<->right correspondence for the stereo step.")
        # Require enough corners to constrain each pose. Increasing the threshold
        # can reduce stereo coverage; inspect the saved stereo-view annotations.
        p.add_argument("--no-stereo-views", action="store_true",
                       help="skip writing <out-dir>/stereo-views/, the annotated "
                            "pairs the fisheye stereo solve actually used")
        p.add_argument("--min-corners", type=int, default=60,
                       help="charuco: ignore any view with fewer than this many "
                            "detected corners; lower values accept more partial views")
        p.add_argument("--marker", default=None,
                       help="charuco board from the fiducial registry (D or E). "
                            "Takes its squares/square_mm/marker_mm/dict from "
                            "fiducial_models/<marker>/config.json, whose "
                            "(squaresX, squaresY) orientation and dict are "
                            "must match the printed board — a transposed board can detect zero "
                            "corners silently. Overrides the flags below.")
        p.add_argument("--marker-mm", type=float, default=15.0,
                       help="charuco ArUco marker size (ignored with --marker)")
        p.add_argument("--charuco-dict", default="5x5_100",
                       help="charuco ArUco dictionary (ignored with --marker)")
        p.add_argument("--board-squares", default="10x7",
                       help="board size in SQUARES, COLSxROWS (default: 10x7 -> "
                            "9x6 inner corners)")
        p.add_argument("--square-mm", type=float, default=20.0,
                       help="measured size of one square in mm (default: 20)")
        p.add_argument("--legacy-detector", action="store_true",
                       help="use findChessboardCorners + cornerSubPix instead of "
                            "the robust SB detector")
        p.add_argument("--both-models", action="store_true",
                       help="calibrate with BOTH pinhole and fisheye models "
                            "(each isolated, so a fisheye failure won't abort "
                            "pinhole); writes a per-model JSON + a comparison")
        p.add_argument("--out", default=None,
                       help="output JSON path (default: timestamped "
                            "calibration/calibration_intrinsics_"
                            "<camera-type>_<ts>.json)")
        p.add_argument("--reproj-images", default=None,
                       help="path for the reprojection QA images "
                            "(default: <out>_reproj)")
        p.add_argument("--no-reproj-images", action="store_true",
                       help="skip rendering the reprojection QA images")


    cap_p = sub.add_parser("capture", help="live capture + calibrate")
    add_common(cap_p)
    cap_p.add_argument("--out-dir", default=None,
                       help="dir for the saved left/right PNG pairs (default: a "
                            "fresh timestamped subfolder calibration/"
                            "<camera-type>_<ts>/, which also holds the JSON)")
    cap_p.add_argument("--num-views", type=int, default=15,
                       help="target number of accepted views (default: 15)")
    cap_p.add_argument("--fps", type=int, default=30, help="camera FPS")
    cap_p.add_argument("--usb-device", default=None,
                       help="V4L2 index (Linux) / AVFoundation index (macOS); "
                            "default auto-detects")
    cap_p.add_argument("--usb-size", default=None,
                       help="full side-by-side frame WxH, usb-* types "
                            "(default: auto-detect the largest MJPG size from "
                            "the V4L2 device)")

    cap_p.add_argument("--no-preview", action="store_true",
                       help="force headless auto-accept (no GUI window)")
    cap_p.add_argument("--auto-every", type=int, default=15,
                       help="headless: consider 1 in N frames (default: 15)")
    cap_p.add_argument("--coverage-grid", default="6x4",
                       help="live per-eye coverage heatmap grid COLSxROWS "
                            "(default: 6x4); red cells = never reached")
    cap_p.add_argument("--no-coverage", action="store_true",
                       help="disable the live coverage heatmap overlay")
    cap_p.set_defaults(func=cmd_capture)

    cal_p = sub.add_parser("calibrate", help="calibrate from saved frames")
    add_common(cal_p)
    cal_p.add_argument("--frames-dir", required=True,
                       help="dir with left/*.png + right/*.png, or side-by-side "
                            "*.png")
    cal_p.set_defaults(func=cmd_calibrate)

    args = parser.parse_args()
    ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    # Capture: always drop everything into a fresh subfolder under calibration/
    # (view pairs + JSON + reproj images), so runs never overwrite each other.
    if getattr(args, "out_dir", "skip") is None:
        args.out_dir = f"calibration/{args.camera_type}_{ts}"
    if args.out is None:
        if getattr(args, "out_dir", None):
            args.out = (f"{args.out_dir}/calibration_intrinsics_"
                        f"{args.camera_type}_{ts}.json")
        else:  # calibrate-from-frames mode: no out-dir, land in calibration/
            args.out = (f"calibration/calibration_intrinsics_"
                        f"{args.camera_type}_{ts}.json")
    try:
        args.func(args)
    except (RuntimeError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
