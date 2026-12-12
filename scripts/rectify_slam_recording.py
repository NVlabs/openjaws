# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rectify a raw (fisheye, distorted) SLAM recording into a rectified PINHOLE
recording that the stereo/mono SLAM backends can consume directly.

The collector (scripts/collect_slam_data_viser.py) saves RAW fisheye stereo
frames + the fisheye intrinsics. The stereo cuVSLAM backend
assumes rectified pinhole input (like the D455 IR the ROS driver pre-rectified).
This script does that rectification once, non-destructively, into a sibling dir.

Rectification is a pure rotation about each camera centre, so:
  * camera CENTRES are unchanged -> gt_poses.npz translation stays valid,
  * the rectified-left frame differs from the original left optical frame only by
    the constant rotation R1 -> absorbed by the eval's se3/sim3 sensor-offset.
So gt_poses.npz / poses.npz are copied through unchanged (R1 stored for provenance).

Env: any venv with cv2 + numpy + PIL (e.g. ext/core_motion/.venv).

Usage:
  .venv/bin/python scripts/rectify_slam_recording.py \\
      --recording /path/to/take \\
      [--out <dir>] [--balance 0.0] [--fov-scale 1.0]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]


def _load_stereo_intrinsics(rec: Path, override: Path | None = None):
    """Return (K1,D1,K2,D2,R,T,size,model) from the recording's source intrinsics
    file (found via frames_index.json), or from ``override`` if given.

    The override exists so a recording can be RE-rectified against a newer
    calibration without editing the recording: the file named in
    frames_index.json is a record of what was used at capture time, not
    necessarily what is correct now."""
    if override is not None:
        intr_path = Path(override)
        if not intr_path.exists():
            raise SystemExit(f"--intrinsics not found: {intr_path}")
        intr = json.loads(intr_path.read_text())
        L, Rr, S = intr["left"], intr["right"], intr["stereo"]
        return (np.asarray(L["K"], np.float64),
                np.asarray(L["dist"], np.float64).reshape(-1, 1),
                np.asarray(Rr["K"], np.float64),
                np.asarray(Rr["dist"], np.float64).reshape(-1, 1),
                np.asarray(S["R"], np.float64),
                np.asarray(S["T"], np.float64).reshape(3, 1),
                tuple(int(v) for v in L["image_size"]),
                L.get("model", intr.get("model", "fisheye")), str(intr_path))
    fi = json.loads((rec / "frames_index.json").read_text())
    intr_path = Path(fi["intrinsics_file"])
    if not intr_path.exists():
        # A recording captured on another machine (the handheld gripper rig
        # records on a laptop) carries its calibration INSIDE the recording and
        # names it relatively, because an absolute path from that machine means
        # nothing here. Fall back to resolving against the recording itself.
        local = rec / intr_path.name
        if local.exists():
            intr_path = local
        else:
            raise SystemExit(f"intrinsics file not found: {intr_path}")
    intr = json.loads(intr_path.read_text())
    L, Rr, S = intr["left"], intr["right"], intr["stereo"]
    K1 = np.asarray(L["K"], np.float64)
    K2 = np.asarray(Rr["K"], np.float64)
    D1 = np.asarray(L["dist"], np.float64).reshape(-1, 1)
    D2 = np.asarray(Rr["dist"], np.float64).reshape(-1, 1)
    R = np.asarray(S["R"], np.float64)
    T = np.asarray(S["T"], np.float64).reshape(3, 1)
    w, h = (int(v) for v in L["image_size"])
    model = L.get("model", intr.get("model", "fisheye"))
    return K1, D1, K2, D2, R, T, (w, h), model, str(intr_path)


def _estimate_dy_bias(cv2, rec, lefts, m1x, m1y, K2, D2, R2, P2, size, n=16):
    """Signed median vertical disparity (y_left - y_right) on rectified scene
    features across ~n frames. Adding this to the right cy makes rows align."""
    import numpy as np
    m2x, m2y = cv2.fisheye.initUndistortRectifyMap(K2, D2, R2, P2, size, cv2.CV_32FC1)
    idx = np.linspace(0, len(lefts) - 1, min(n, len(lefts))).astype(int)
    orb = cv2.ORB_create(4000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    all_dy = []
    for k in idx:
        lp = lefts[k]; rp = lp.parent.parent / "right" / lp.name
        Lr = cv2.remap(cv2.imread(str(lp), 0), m1x, m1y, cv2.INTER_LINEAR)
        Rr = cv2.remap(cv2.imread(str(rp), 0), m2x, m2y, cv2.INTER_LINEAR)
        k1, da = orb.detectAndCompute(Lr, None)
        k2, db = orb.detectAndCompute(Rr, None)
        if da is None or db is None:
            continue
        good = [a for a, b in bf.knnMatch(da, db, k=2) if a.distance < 0.75 * b.distance]
        if len(good) < 20:
            continue
        p1 = np.float32([k1[m.queryIdx].pt for m in good])
        p2 = np.float32([k2[m.trainIdx].pt for m in good])
        F, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 0.5, 0.99)
        if mask is None:
            continue
        inl = mask.ravel().astype(bool)
        all_dy.append(p1[inl, 1] - p2[inl, 1])
    if not all_dy:
        print("[rectify] WARNING: could not estimate dy offset (no matches); skipping")
        return 0.0
    return float(np.median(np.concatenate(all_dy)))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recording", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None,
                    help="output dir (default: <recording>_rect)")
    ap.add_argument("--intrinsics", type=Path, default=None,
                    help="calibration JSON to rectify against, instead of the one "
                         "named in the recording's frames_index.json. Use this to "
                         "RE-rectify against a newer calibration; the recording is "
                         "not modified and the path used is recorded in calib.json.")
    ap.add_argument("--balance", type=float, default=0.0,
                    help="fisheye rectify balance 0..1 (0 = crop to valid pixels / "
                         "tighter FOV, no black borders; 1 = keep all pixels)")
    ap.add_argument("--fov-scale", type=float, default=1.0,
                    help="fisheye rectify fov scale (>1 zooms out / more FOV)")
    ap.add_argument("--dy-correct", dest="dy_correct", action="store_true", default=True,
                    help="auto-correct a residual CONSTANT vertical stereo offset by "
                         "nudging the rectified right cy (default: on)")
    ap.add_argument("--no-dy-correct", dest="dy_correct", action="store_false")
    ap.add_argument("--dy-frames", type=int, default=16,
                    help="frames sampled to estimate the vertical offset (default 16)")
    ap.add_argument("--allow-size-mismatch", action="store_true",
                    help="proceed even if the frames are not the size the "
                         "calibration was solved at. For diagnostics only: output "
                         "geometry is invalid when the sizes differ.")
    args = ap.parse_args()

    import cv2

    rec = args.recording.resolve()
    out = (args.out or rec.parent / f"{rec.name}_rect").resolve()
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing {out} (pass a fresh --out)")

    K1, D1, K2, D2, R, T, (w, h), model, intr_path = _load_stereo_intrinsics(
        rec, getattr(args, "intrinsics", None))
    if model != "fisheye":
        print(f"WARNING: model is '{model}', this script assumes fisheye")
    size = (w, h)

    # Fisheye stereo rectification -> R1,R2 (per-cam rotations), P1,P2 (new pinhole
    # projection matrices), Q (disparity->depth).
    R1, R2, P1, P2, Q = cv2.fisheye.stereoRectify(
        K1, D1, K2, D2, size, R, T,
        flags=cv2.CALIB_ZERO_DISPARITY, balance=args.balance, fov_scale=args.fov_scale)
    m1x, m1y = cv2.fisheye.initUndistortRectifyMap(K1, D1, R1, P1, size, cv2.CV_32FC1)
    m2x, m2y = cv2.fisheye.initUndistortRectifyMap(K2, D2, R2, P2, size, cv2.CV_32FC1)

    src = rec
    if not (src / "left").is_dir() or not (src / "right").is_dir():
        raise SystemExit("Expected stereo PNG directories left/ and right/.")
    lefts = sorted((src / "left").glob("*.png"))
    rights = sorted((src / "right").glob("*.png"))
    if len(lefts) != len(rights):
        raise SystemExit(f"left/right count mismatch: {len(lefts)} vs {len(rights)}")

    # Calibration intrinsics are valid only at the calibrated image resolution.
    if lefts:
        got = cv2.imread(str(lefts[0])).shape[:2][::-1]      # (w, h)
        if tuple(got) != (w, h) and not args.allow_size_mismatch:
            raise SystemExit(
                f"[rectify] frame size {got[0]}x{got[1]} != calibration image_size "
                f"{w}x{h} ({intr_path}).\n"
                "  The intrinsics do not describe these images, so the rectified\n"
                "  output -- and every pose derived from it -- would be wrong with\n"
                "  no visible error. Re-capture at the calibrated resolution, or\n"
                "  re-calibrate at the capture resolution. Use --allow-size-mismatch\n"
                "  only to inspect diagnostic output with invalid geometry.")

    # Auto-correct a residual CONSTANT vertical stereo offset (a small stereo-calib
    # pitch bias leaves rows misaligned by a few px uniformly across the image).
    # Estimate the signed median dy on scene features and fold it into the rectified
    # right principal point cy so epipolar rows line up (|dy| -> ~0).
    dy_bias = 0.0
    if args.dy_correct and len(lefts) > 4:
        dy_bias = _estimate_dy_bias(cv2, rec, lefts, m1x, m1y, K2, D2, R2, P2, size,
                                    n=args.dy_frames)
        P2 = P2.copy(); P2[1, 2] += dy_bias
        m2x, m2y = cv2.fisheye.initUndistortRectifyMap(K2, D2, R2, P2, size, cv2.CV_32FC1)
        print(f"[rectify] vertical-offset correction dy_bias={dy_bias:+.2f}px "
              f"(rectified right cy nudged)")

    # New pinhole intrinsics (from P1). Rectified baseline == physical baseline
    # (rectification preserves it); the stereo T is in mm, so use baseline_mm/1000.
    fx, fy = float(P1[0, 0]), float(P1[1, 1])
    cx, cy = float(P1[0, 2]), float(P1[1, 2])
    baseline_m = float(np.linalg.norm(T)) / 1000.0
    print(f"[rectify] {rec.name} [{model}] {w}x{h}")
    print(f"[rectify] new pinhole fx={fx:.2f} fy={fy:.2f} cx={cx:.2f} cy={cy:.2f} | "
          f"baseline={baseline_m*1000:.2f} mm (balance={args.balance})")

    (out / "left").mkdir(parents=True)
    (out / "right").mkdir(parents=True)
    try:
        from tqdm import tqdm
        _iter = tqdm(list(zip(lefts, rights)), desc="[rectify] remap", unit="pair")
    except ImportError:                      # tqdm optional; fall back to silent
        _iter = zip(lefts, rights)
    for lp, rp in _iter:
        li = cv2.imread(str(lp), cv2.IMREAD_COLOR)
        ri = cv2.imread(str(rp), cv2.IMREAD_COLOR)
        lr = cv2.remap(li, m1x, m1y, cv2.INTER_LINEAR)
        rr = cv2.remap(ri, m2x, m2y, cv2.INTER_LINEAR)
        cv2.imwrite(str(out / "left" / lp.name), lr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        cv2.imwrite(str(out / "right" / rp.name), rr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    n = len(lefts)
    print(f"[rectify] remapped {n} stereo pairs")

    # meta.npz: same timestamps, new pinhole intrinsics.
    src_meta = np.load(rec / "meta.npz")
    ts = src_meta["timestamp_ns"]
    np.savez(out / "meta.npz", timestamp_ns=ts,
             fx=np.full(n, fx, np.float32), fy=np.full(n, fy, np.float32),
             cx=np.full(n, cx, np.float32), cy=np.full(n, cy, np.float32),
             fps=src_meta["fps"])

    # GT + provenance poses copied through unchanged (centres invariant; the constant
    # R1 rotation is handled by the eval's sensor-offset alignment). Handheld
    # recordings have neither -- they use fiducial GT instead (slam_on_gripper.md).
    for fname in ("gt_poses.npz", "poses.npz", "gripper.npz", "intrinsics.json"):
        if (rec / fname).exists():
            shutil.copy2(rec / fname, out / fname)

    # calib.json: now PINHOLE, zero distortion.
    src_calib = json.loads((rec / "calib.json").read_text())
    calib = {**src_calib, "fx": fx, "fy": fy, "cx": cx, "cy": cy,
             "width": w, "height": h, "baseline_m": baseline_m,
             "distortion": [0.0] * 5, "model": "pinhole", "stereo_order": "left",
             "n_frames": n, "rectified": True,
             "rectified_from": str(rec), "source_intrinsics": intr_path,
             "R1": R1.tolist(), "R2": R2.tolist(),
             "P1": P1.tolist(), "P2": P2.tolist(), "Q": Q.tolist(),
             "rectify_balance": args.balance, "rectify_fov_scale": args.fov_scale,
             "dy_bias_px": dy_bias}
    (out / "calib.json").write_text(json.dumps(calib, indent=2))

    fi = json.loads((rec / "frames_index.json").read_text())
    fi.update({"rectified": True, "rectified_from": str(rec), "model": "pinhole"})
    (out / "frames_index.json").write_text(json.dumps(fi, indent=2))

    print(f"[rectify] wrote {out}")


if __name__ == "__main__":
    main()
