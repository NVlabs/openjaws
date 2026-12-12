#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fiducial ground truth for a OpenJaws stereo recording.

Detects a static fiducial (checkerboard or ChArUco board) in every left frame,
solves PnP, and writes ``gt_fiducial.npz`` -- a drop-in third ``--gt-source`` for
``slam/eval/eval_yam_slam.py`` alongside ``handeye`` and ``urdf``.

See ``specs/slam_fiducial.md``.  The headline assumption is that the target is
**rigidly static**: that is what lets the target frame be called "the world" and
turns per-frame relative measurements into a globally consistent trajectory .
A target that moves corrupts GT *silently* -- PnP still converges with a clean
residual -- so verify staticness  rather than assuming it.

ENV: the OpenJaws environment (has OpenCV)::

    .venv/bin/python scripts/fiducial_gt.py \
        --recording /path/to/take_rect \
        --target checkerboard --squares 10x7 --square-mm 20 --stereo-check

Outputs, in the recording dir:
    gt_fiducial.npz   poses / timestamps_ns / valid / reproj_rms_px / n_points / source
    gt_fiducial.json  provenance + gates + summary statistics
    fiducial_mask/    optional (--write-masks) target masks for SLAM input

"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openjaws.fiducial import (  # noqa: E402
    load_stereo_calib,
    load_registry,
    make_target,
    rotation_distance_deg,
    solve_stream,
)
from openjaws.fiducial.targets import Target  # noqa: E402



def _parse_squares(s: str) -> tuple[int, int]:
    a, b = s.lower().split("x")
    return int(a), int(b)


def _stream(frames, target, K, dist, args, label, seed_R=None):
    return solve_stream(
        frames, target, K, dist, fps=args.fps, label=label,
        min_points=args.min_points, max_rms_px=args.max_rms_px,
        ransac_px=args.ransac_px, max_vel_m_s=args.max_vel_m_s,
        max_vel_deg_s=args.max_vel_deg_s, progress=args.progress, seed_R=seed_R)


def _fill_holds(poses, max_hold):
    """Carry the last known pose forward (and back-fill the leading gap).

    Returns ``(filled, held)`` where ``held[i]`` is how many frames stale
    ``filled[i]`` is (0 = solved on this frame, None entry = too stale to use).
    """
    filled, held = list(poses), [0] * len(poses)
    last, age = None, 0
    for i, P in enumerate(poses):
        if P is not None:
            last, age = P, 0
        elif last is not None and age < max_hold:
            age += 1
            filled[i], held[i] = last, age
    last, age = None, 0                       # back-fill the leading gap
    for i in range(len(poses) - 1, -1, -1):
        if poses[i] is not None:
            last, age = poses[i], 0
        elif filled[i] is None and last is not None and age < max_hold:
            age += 1
            filled[i], held[i] = last, age
    return filled, held


def _write_masks(rec_dir: Path,
                 targets_and_records: list[tuple[Target, list[dict], list]],
                 shape, margin: int, K_left, K_right, baseline_m: float,
                 max_hold: int = 30, hold_growth: float = 0.5):
    """Per-frame fiducial masks for BOTH eyes (specs/slam_fiducial.md).

    The mask is the projection of each target's MODEL hull through ITS OWN
    solved pose, not the convex hull of the detected points, so it covers the
    whole printed board even when only some corners are detected.

    **Held poses.** On frames where PnP produced nothing, the last known pose is
    carried forward (and the first frames are back-filled from the first known
    pose). Without this, a one- or two-frame detection dropout would leave the
    fiducial *unmasked* on exactly those frames, handing the SLAM backends a
    burst of ideal features precisely where the detector struggled -- the worst
    possible place to leak them.

    A held pose is stale, and the camera keeps moving, so the mask is **grown**
    with staleness: ``margin * (1 + hold_growth * n_held)``. That trades masked
    area for the guarantee that the target stays covered. After ``max_hold``
    frames the pose is too stale to trust and the mask is left empty rather than
    placed somewhere arbitrary.

    Each eye uses its independently solved pose for mask projection. When the
    right eye has no detection, the calibrated baseline transforms the left pose
    as a fallback. This avoids propagating left-eye PnP errors into right masks.
    """
    outs = {s_: rec_dir / "fiducial_mask" / s_ for s_ in ("left", "right")}
    for d in outs.values():
        d.mkdir(parents=True, exist_ok=True)
    h, w = shape
    T_lr = np.eye(4)
    T_lr[0, 3] = baseline_m

    n = len(targets_and_records[0][1])
    combined = {"left": [np.zeros((h, w), np.uint8) for _ in range(n)],
                "right": [np.zeros((h, w), np.uint8) for _ in range(n)]}
    solved_any = [False] * n
    held_any = [False] * n

    for target, records, records_r in targets_and_records:
        obj = target.mask_points()
        poses = [(r.get("sol").matrix() if r.get("sol") is not None else None)
                 for r in records]
        poses_r = ([(r.get("sol").matrix() if r.get("sol") is not None else None)
                    for r in records_r] if records_r else [None] * len(poses))
        filled, held = _fill_holds(poses, max_hold)
        filled_r, held_r = _fill_holds(poses_r, max_hold)

        for i in range(len(filled)):
            P, hold = filled[i], held[i]
            # Right eye: its OWN pose when it has one, else fall back to the
            # (rotation-free, therefore approximate) baseline transform.
            if filled_r[i] is not None:
                P_r, hold_rr = filled_r[i], held_r[i]
            elif P is not None:
                P_r, hold_rr = np.linalg.inv(T_lr) @ P, hold
            else:
                P_r, hold_rr = None, 0
            if P is None and P_r is None:
                continue
            m = int(round(margin * (1.0 + hold_growth * hold)))
            m_r = int(round(margin * (1.0 + hold_growth * hold_rr)))
            for eye, T, K in (("left", P, K_left), ("right", P_r, K_right)):
                if T is None:
                    continue
                m = m_r if eye == "right" else int(round(
                    margin * (1.0 + hold_growth * hold)))
                pts, _ = cv2.projectPoints(obj, cv2.Rodrigues(T[:3, :3])[0],
                                           T[:3, 3].reshape(3, 1), K, np.zeros((5, 1)))
                pts = pts.reshape(-1, 2)
                if not np.all(np.isfinite(pts)) or np.abs(pts).max() > 50 * max(h, w):
                    continue
                hull = cv2.convexHull(pts.astype(np.float32).reshape(-1, 1, 2))
                m_i = np.zeros((h, w), np.uint8)
                cv2.fillConvexPoly(m_i, hull.reshape(-1, 2).astype(np.int32), 255)
                if m > 0:
                    k = np.ones((2 * m + 1, 2 * m + 1), np.uint8)
                    m_i = cv2.dilate(m_i, k)
                combined[eye][i] = np.maximum(combined[eye][i], m_i)
            solved_any[i] = solved_any[i] or (hold == 0) or (held_r[i] == 0
                                                             and filled_r[i] is not None)
            held_any[i] = held_any[i] or (hold > 0)

    n_solved = sum(solved_any)
    n_held = sum(h_ and not s_ for h_, s_ in zip(held_any, solved_any))
    areas = [float((combined["left"][i] > 0).mean()) for i in range(n)
             if solved_any[i] or held_any[i]]
    for i in range(n):
        idx = targets_and_records[0][1][i]["i"]
        for eye in ("left", "right"):
            cv2.imwrite(str(outs[eye] / f"{idx:06d}.png"), combined[eye][i])
    return (outs["left"].parent, n_solved, n_held,
            (float(np.median(areas)) if areas else 0.0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recording", type=Path, required=True)
    ap.add_argument("--marker", choices=["A", "B", "C", "D", "E"], default=None,
                    help="shorthand for --target/--squares/--square-mm/"
                         "--marker-mm/--charuco-dict, resolved from "
                         "fiducial_models/registry.json (specs/slam_fiducial.md). "
                         "Any of those flags given explicitly override just that field.")
    ap.add_argument("--target", choices=["checkerboard", "charuco"], default=None)
    ap.add_argument("--squares", type=_parse_squares, default=None,
                    help="checkerboard/charuco size in SQUARES, e.g. 10x7 "
                         "(default 10x7 for checkerboard)")
    ap.add_argument("--square-mm", type=float, default=None,
                    help="MEASURED printed square size in mm (default 20)")
    ap.add_argument("--marker-mm", type=float, default=None,
                    help="charuco only: MEASURED printed ArUco marker size in mm "
                         "(default 15)")
    ap.add_argument("--charuco-dict", default=None,
                    help="charuco only: ArUco dictionary name, e.g. 5x5_100 "
                         "(default 5x5_100)")
    ap.add_argument("--stereo-check", action="store_true",
                    help="also solve the right image and check the recovered "
                         "left->right pose against the known baseline (see specs/slam_fiducial.md).")
    ap.add_argument("--write-masks", action="store_true",
                    help="write fiducial_mask/ so SLAM can exclude the target (see specs/slam_fiducial.md)")
    ap.add_argument("--mask-margin-px", type=int, default=24)
    ap.add_argument("--mask-max-hold", type=int, default=30,
                    help="max consecutive frames to carry a stale pose forward "
                         "when building masks (0 disables holding)")
    ap.add_argument("--min-points", type=int, default=8)
    ap.add_argument("--max-rms-px", type=float, default=1.5)
    ap.add_argument("--ransac-px", type=float, default=3.0)
    ap.add_argument("--max-vel-m-s", type=float, default=2.0)
    ap.add_argument("--max-vel-deg-s", type=float, default=360.0)
    ap.add_argument("--min-valid-frac", type=float, default=0.5)
    # Stereo consistency tolerances are configurable for target conditioning.
    ap.add_argument("--max-baseline-err-mm", type=float, default=5.0,
                    help="--stereo-check gate: max |recovered - true| baseline")
    ap.add_argument("--max-stereo-rot-deg", type=float, default=2.0,
                    help="--stereo-check gate: max L->R rotation")
    ap.add_argument("--stereo-gate-min-frames", type=int, default=50,
                    help="below this many paired frames the self-check is too "
                         "noisy to gate on (a planar target on an 80-frame subset "
                         "reads 10 mm out on known-good data); warn instead of fail")
    ap.add_argument("--limit", type=int, default=0, help="only the first N frames")
    ap.add_argument("--progress", type=int, default=50, help="0 to silence")
    ap.add_argument("--allow-unrectified", action="store_true")
    ap.add_argument("--force", action="store_true",
                    help="write even if the valid fraction is below --min-valid-frac")
    args = ap.parse_args()

    if args.marker:
        entry = load_registry()[args.marker]
        args.target = args.target or entry["kind"]
        if entry["kind"] in {"checkerboard", "charuco"}:
            marker_cfg = json.loads(
                (Path(__file__).resolve().parent.parent / entry["config"]).read_text())
            args.squares = args.squares or tuple(marker_cfg["squares"])
            args.square_mm = args.square_mm if args.square_mm is not None else marker_cfg["square_mm"]
            if entry["kind"] == "charuco":
                args.marker_mm = args.marker_mm if args.marker_mm is not None else marker_cfg["marker_mm"]
                args.charuco_dict = args.charuco_dict or marker_cfg["dict"]
        print(f"[fiducial] --marker {args.marker}: {entry.get('description', entry['kind'])}")

    args.target = args.target or "checkerboard"
    args.squares = args.squares or (10, 7)
    args.square_mm = args.square_mm if args.square_mm is not None else 20.0
    args.marker_mm = args.marker_mm if args.marker_mm is not None else 15.0
    args.charuco_dict = args.charuco_dict or "5x5_100"

    rec = args.recording
    calib, K, K_right, dist = load_stereo_calib(rec, args.allow_unrectified)
    meta = np.load(rec / "meta.npz", allow_pickle=True)
    ts_all = meta["timestamp_ns"].astype(np.int64)
    args.fps = float(calib.get("fps") or meta["fps"])

    target = make_target(args.target, squares=args.squares,
                         square_m=args.square_mm / 1000.0,
                         marker_m=args.marker_mm / 1000.0,
                         charuco_dict=args.charuco_dict)

    left = sorted((rec / "left").glob("*.png"))
    right = sorted((rec / "right").glob("*.png"))

    if args.limit:
        left, right = left[:args.limit], right[:args.limit]
    n = len(left)
    if n == 0:
        raise SystemExit(f"[fiducial] no frames in {rec/'left'}")
    ts = ts_all[:n]

    print(f"[fiducial] {rec.name}: {n} frames, target={args.target} "
          f"{target.describe()}")
    print(f"[fiducial] K: fx={calib['fx']:.2f} cx={calib['cx']:.2f} "
          f"cy={calib['cy']:.2f}  baseline={calib.get('baseline_m')}")

    recs = _stream(left, target, K, dist, args, "target")

    poses = np.tile(np.eye(4), (n, 1, 1))
    valid = np.zeros(n, bool)
    rms = np.full(n, np.nan, np.float32)
    npts = np.zeros(n, np.int32)
    source = np.zeros(n, np.int8)          # 0=none 1=target
    for i in range(n):
        rp = recs[i]
        if rp.get("ok"):
            poses[i], valid[i] = rp["T"], True
            rms[i], npts[i], source[i] = rp["sol"].rms_px, rp["sol"].n_points, 1
    n_ok = int(valid.sum())
    n_target = int((source == 1).sum())
    frac = n_ok / n
    reasons: dict[str, int] = {}
    for i in range(n):
        if source[i] != 0:
            continue
        key = recs[i]["reason"].split("(")[0] or "no-detection"
        reasons[key] = reasons.get(key, 0) + 1

    print(f"\n[fiducial] valid {n_ok}/{n} ({frac:.1%})")
    if reasons:
        print("[fiducial] rejects: " + ", ".join(f"{k}={v}" for k, v in
                                                 sorted(reasons.items(), key=lambda x: -x[1])))
    if n_ok:
        v = rms[valid]
        print(f"[fiducial] reproj rms px: median {np.median(v):.3f}  "
              f"p95 {np.percentile(v, 95):.3f}  max {v.max():.3f}")
        det_ok = [r for r in recs if r.get("ok")]
        amb = np.array([r["sol"].ambiguity_rms_ratio for r in det_ok])
        finite = amb[np.isfinite(amb)]
        if len(finite):
            print(f"[fiducial] ambiguity rms ratio: median {np.median(finite):.2f} "
                  f"(1.0 = fully ambiguous, higher = better separated)")
        nrev = sum(r["sol"].reversed_order for r in det_ok)
        print(f"[fiducial] 180deg-reversed ordering chosen on {nrev}/{max(len(det_ok), 1)} "
              f"target frames")

    # ---------------- stereo self-check (see specs/slam_fiducial.md) ------------------------- #
    _rrecs_primary = None
    stereo = None
    if args.stereo_check and right:
        print("\n[fiducial] stereo self-check: solving right eye independently ...")
        seed = {r["i"]: r["sol"].R for r in recs if r.get("ok")}
        rrecs = _rrecs_primary = _stream(right[:n], target, K_right, dist, args, "right",
                        seed_R=seed)
        b_true = float(calib.get("baseline_m", 0.0))
        errs, vecs = [], []
        for rl, rr in zip(recs, rrecs):
            if not (rl.get("ok") and rr.get("ok")):
                continue
            L_T_t = rl["sol"].matrix()
            R_T_t = rr["sol"].matrix()
            L_T_R = L_T_t @ np.linalg.inv(R_T_t)
            vecs.append(L_T_R[:3, 3])
            errs.append((float(np.linalg.norm(L_T_R[:3, 3])),
                         rotation_distance_deg(L_T_R[:3, :3], np.eye(3))))
        if errs:
            e = np.array(errs)
            v = np.array(vecs)
            stereo = {
                "n_frames": len(errs),
                "baseline_true_m": b_true,
                "baseline_med_m": float(np.median(e[:, 0])),
                "baseline_err_mm": float((np.median(e[:, 0]) - b_true) * 1000),
                "rotation_med_deg": float(np.median(e[:, 1])),
                "translation_med_xyz_m": [float(x) for x in np.median(v, axis=0)],
            }
            print(f"  frames with both eyes: {len(errs)}")
            print(f"  recovered baseline: {stereo['baseline_med_m']*1000:.2f} mm "
                  f"(true {b_true*1000:.2f} mm, err {stereo['baseline_err_mm']:+.2f} mm)")
            print(f"  L->R translation median xyz (m): "
                  f"{np.round(stereo['translation_med_xyz_m'], 5).tolist()}  "
                  f"(expect [{b_true:.5f}, 0, 0])")
            print(f"  L->R rotation median: {stereo['rotation_med_deg']:.3f} deg "
                  f"(expect 0)")

            # Gate stereo disagreement when enough paired observations are available.
            bad = (abs(stereo["baseline_err_mm"]) > args.max_baseline_err_mm
                   or stereo["rotation_med_deg"] > args.max_stereo_rot_deg)
            enough = len(errs) >= args.stereo_gate_min_frames
            stereo["passed"] = not bad
            stereo["gated"] = bool(enough)
            if bad and not enough:
                print(f"  WARNING: self-check is out of tolerance but only "
                      f"{len(errs)} paired frames (< {args.stereo_gate_min_frames}) "
                      "-- too noisy to fail on; re-run on the full recording.")
            elif bad:
                msg = (f"[fiducial] STEREO SELF-CHECK FAILED: baseline err "
                       f"{stereo['baseline_err_mm']:+.2f} mm "
                       f"(limit +-{args.max_baseline_err_mm}), rotation "
                       f"{stereo['rotation_med_deg']:.3f} deg "
                       f"(limit {args.max_stereo_rot_deg}).\n"
                       "  Left and right eyes disagree about a STATIC target, so the\n"
                       "  camera model is wrong -- these poses are not usable as ground\n"
                       "  truth however clean the reprojection residual looks. Most\n"
                       "  likely the frames are not the size the calibration was solved\n"
                       "  at (specs/slam_fiducial.md).")
                if not args.force:
                    raise SystemExit(msg + "\n  Pass --force to write anyway.")
                print(msg + "\n  --force given: writing anyway (poses NOT trustworthy).")
        else:
            print("  no frames where both eyes solved")

    # ---------------- masks ------------------------------------------------ #
    mask_info = None
    if args.write_masks:
        img0 = cv2.imread(str(left[0]), cv2.IMREAD_GRAYSCALE)
        # imread returns None rather than raising, so an unreadable frame here
        # surfaces 20 lines later as "NoneType has no attribute 'shape'" and reads
        # like a logic bug.  The frames were readable during the solve above, so
        # reaching this means they changed underneath us -- deleted mid-run, or a
        # truncated write.  Say so.
        if img0 is None:
            raise SystemExit(
                f"[fiducial] cannot read {left[0]} for mask sizing, although the "
                f"solve just read {len(left)} frames from the same directory.\n"
                "  The images changed underneath this run (deleted mid-run, or a "
                "partial/corrupt write). Nothing was written; re-run on a stable "
                "recording.")
        # Solve right-eye poses directly for accurate right-image mask projection.
        n_r = min(len(right), len(recs)) if right else 0
        if n_r:
            rrecs_mask = (_rrecs_primary
                          if (_rrecs_primary is not None
                              and len(_rrecs_primary) == n_r)
                          else _stream(right[:n_r], target, K_right, dist, args,
                                       "right(mask)"))
        else:
            rrecs_mask = None
            print("[fiducial] no right images -- right-eye masks fall back to "
                  "the baseline transform")
        targets_and_records = [(target, recs, rrecs_mask)]
        mdir, n_solved, n_held, frac_area = _write_masks(
            rec, targets_and_records, img0.shape, args.mask_margin_px, K, K_right,
            float(calib.get("baseline_m", 0.0)), max_hold=args.mask_max_hold)
        mask_info = {"dir": str(mdir), "n_from_pose": n_solved,
                     "n_from_held_pose": n_held,
                     "median_area_frac": frac_area,
                     "margin_px": args.mask_margin_px,
                     "max_hold_frames": args.mask_max_hold,
                     "eyes": ["left", "right"],
                     "targets": [t.name for t, *_ in targets_and_records],
                     "source": "model hull projected through each target's OWN "
                               "solved pose (held/grown across dropouts), "
                               "OR-combined across targets"}
        print(f"\n[fiducial] masks -> {mdir}/{{left,right}}  "
              f"({n_solved} from a solved pose + {n_held} from a HELD pose "
              f"of {n}, median {frac_area:.1%} of frame)")

    # ---------------- write ------------------------------------------------ #
    if frac < args.min_valid_frac and not args.force:
        raise SystemExit(
            f"\n[fiducial] valid fraction {frac:.1%} < --min-valid-frac "
            f"{args.min_valid_frac:.0%}; refusing to write. Use --force to override.")

    np.savez(rec / "gt_fiducial.npz", poses=poses, timestamps_ns=ts,
             valid=valid, reproj_rms_px=rms, n_points=npts, source=source)
    sidecar = {
        "recording": str(rec),
        "target": target.describe(),
        "world_frame": "target frame (assumes the target is rigidly static)",
        "camera_frame": calib.get("gt_frame", "stereo_left_optical_frame"),
        "intrinsics": {k: calib[k] for k in ("fx", "fy", "cx", "cy")},
        "intrinsics_right": {"fx": K_right[0, 0], "fy": K_right[1, 1],
                             "cx": K_right[0, 2], "cy": K_right[1, 2]},
        "rectified": bool(calib.get("rectified", False)),
        "gates": {"min_points": args.min_points, "max_rms_px": args.max_rms_px,
                  "ransac_px": args.ransac_px, "max_vel_m_s": args.max_vel_m_s,
                  "max_vel_deg_s": args.max_vel_deg_s},
        "summary": {"n_frames": n, "n_valid": n_ok, "valid_frac": frac,
                    "n_from_target": n_target,
                    "reject_reasons": reasons,
                    "rms_median_px": float(np.median(rms[valid])) if n_ok else None,
                    "rms_p95_px": float(np.percentile(rms[valid], 95)) if n_ok else None},
        "stereo_check": stereo,
        "mask": mask_info,
    }
    (rec / "gt_fiducial.json").write_text(json.dumps(sidecar, indent=2))
    print(f"\n[fiducial] wrote {rec/'gt_fiducial.npz'} and gt_fiducial.json")


if __name__ == "__main__":
    main()
