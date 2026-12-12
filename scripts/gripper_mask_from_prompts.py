# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate gripper masks for a NEW recording by replaying SAM2 click prompts
saved from an earlier annotation session — no GUI, no re-clicking.

Why this works: the gripper is RIGIDLY MOUNTED to the camera, so its position in
the image is fixed across recordings of the same rig. A click that landed on the
gripper in one take lands on it in another. What is NOT fixed is the RECTIFICATION:
prompts saved against one calibration are in that rectification's pixel
coordinates, and a re-calibration moves every pixel (for this rig, cx by ~57 px).

So the prompts are transported before use:

    prompt in SOURCE rect --(source map)--> RAW pixel --(inverse target map)--> TARGET rect

``initUndistortRectifyMap`` gives rectified->raw directly, so the first hop is a
lookup. The second has no closed form and is solved numerically by searching the
target map for the pixel whose raw source is nearest — exact to within a pixel,
which is far inside the dilation applied at save time.

Pass ``--same-rectification`` when the prompts were saved against the SAME
calibration as the target (then the coordinates are used as-is).

The result is written in the layout make_masked_recording.py --mask-dir expects:
    <out>/mask/{left,right}/NNNNNN.png     255 = mask out

Usage:
  "$SAM_PYTHON" scripts/gripper_mask_from_prompts.py \\
      --recording <target>_rect --prompts <source>_rect/gripper_mask/prompts.json \\
      --prompts-rect <source>_rect --out <target>_rect/gripper_mask
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
CKPT = _REPO / "ext/checkpoints/sam2.1_hiera_large.pt"
CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"


def _rect_to_raw_maps(rect_dir: Path):
    """Rebuild the rectified->raw maps a recording's rectification used."""
    import cv2
    c = json.loads((rect_dir / "calib.json").read_text())
    # Absolute calibration paths may not resolve after a recording is moved.
    # Fall back to the calibration file beside calib.json.
    _si = Path(c["source_intrinsics"])
    if not _si.exists():
        _cand = rect_dir / _si.name
        if not _cand.exists():
            raise FileNotFoundError(
                f"source_intrinsics {_si} not found, and no {_si.name} beside "
                f"{rect_dir / 'calib.json'}. Copy the recording's intrinsics.json "
                f"next to calib.json to make this rectification self-contained.")
        _si = _cand
    intr = json.loads(_si.read_text())
    L, R, S = intr["left"], intr["right"], intr["stereo"]
    K1 = np.asarray(L["K"], np.float64); D1 = np.asarray(L["dist"], np.float64).reshape(-1, 1)
    K2 = np.asarray(R["K"], np.float64); D2 = np.asarray(R["dist"], np.float64).reshape(-1, 1)
    Rm = np.asarray(S["R"], np.float64); T = np.asarray(S["T"], np.float64).reshape(3, 1)
    size = (int(c["width"]), int(c["height"]))
    dy = float(c.get("dy_bias_px", 0.0))
    if L.get("model", intr.get("model", "fisheye")) == "fisheye":
        R1, R2, P1, P2, _ = cv2.fisheye.stereoRectify(
            K1, D1[:4], K2, D2[:4], size, Rm, T, cv2.CALIB_ZERO_DISPARITY,
            newImageSize=size, balance=c["rectify_balance"],
            fov_scale=c["rectify_fov_scale"])
        P2 = P2.copy(); P2[1, 2] += dy
        return {"left": cv2.fisheye.initUndistortRectifyMap(K1, D1[:4], R1, P1, size, cv2.CV_32FC1),
                "right": cv2.fisheye.initUndistortRectifyMap(K2, D2[:4], R2, P2, size, cv2.CV_32FC1)}, size
    R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(
        K1, D1, K2, D2, size, Rm, T, flags=cv2.CALIB_ZERO_DISPARITY,
        newImageSize=size, alpha=c["rectify_balance"])
    P2 = P2.copy(); P2[1, 2] += dy
    return {"left": cv2.initUndistortRectifyMap(K1, D1, R1, P1, size, cv2.CV_32FC1),
            "right": cv2.initUndistortRectifyMap(K2, D2, R2, P2, size, cv2.CV_32FC1)}, size


def remap_points(pts, src_map, dst_map, size):
    """SOURCE-rect pixels -> TARGET-rect pixels, via raw."""
    w, h = size
    sx, sy = src_map
    dx, dy = dst_map
    out = []
    for x, y in pts:
        xi = int(np.clip(round(x), 0, w - 1)); yi = int(np.clip(round(y), 0, h - 1))
        rx, ry = float(sx[yi, xi]), float(sy[yi, xi])          # -> raw
        # Inverse of the target map: the target pixel whose raw source is nearest.
        # Searched on a coarse grid first, then refined in a small window, so this
        # stays cheap while remaining exact to a pixel.
        d2 = (dx[::4, ::4] - rx) ** 2 + (dy[::4, ::4] - ry) ** 2
        cy, cx = np.unravel_index(int(np.argmin(d2)), d2.shape)
        cy, cx = cy * 4, cx * 4
        y0, y1 = max(0, cy - 8), min(h, cy + 9)
        x0, x1 = max(0, cx - 8), min(w, cx + 9)
        sub = (dx[y0:y1, x0:x1] - rx) ** 2 + (dy[y0:y1, x0:x1] - ry) ** 2
        fy, fx = np.unravel_index(int(np.argmin(sub)), sub.shape)
        out.append((float(x0 + fx), float(y0 + fy)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recording", type=Path, required=True, help="TARGET *_rect")
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--prompts-rect", type=Path, default=None,
                    help="the *_rect the prompts were saved against (for remapping)")
    ap.add_argument("--same-rectification", action="store_true",
                    help="prompts share the target's calibration; use them as-is")
    ap.add_argument("--out", type=Path, default=None, help="default <recording>/gripper_mask")
    ap.add_argument("--sides", nargs="+", default=["left", "right"])
    ap.add_argument("--dilate", type=int, default=8)
    ap.add_argument("--jpeg-quality", type=int, default=95)
    args = ap.parse_args()

    import cv2
    import torch
    from sam2.build_sam import build_sam2_video_predictor
    import sys
    sys.path.insert(0, str(_REPO / "scripts"))
    from gripper_mask_annotate_viser import jpeg_cache

    rec = args.recording.resolve()
    out_dir = (args.out or (rec / "gripper_mask")).resolve()
    payload = json.loads(args.prompts.read_text())

    maps_t, size = _rect_to_raw_maps(rec)
    maps_s = maps_t
    if not args.same_rectification:
        if args.prompts_rect is None:
            raise SystemExit("--prompts-rect is required unless --same-rectification")
        maps_s, size_s = _rect_to_raw_maps(args.prompts_rect.resolve())
        if size_s != size:
            raise SystemExit(f"source rect is {size_s}, target is {size}")

    print(f"[from-prompts] loading SAM2 ({CKPT.name})", flush=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    predictor = build_sam2_video_predictor(CFG, str(CKPT), device="cuda")

    total = 0
    for side in args.sides:
        objs = payload.get("sides", {}).get(side) or {}
        if not objs:
            print(f"… no prompts for {side}; skipping"); continue
        jpg_dir, frames = jpeg_cache(rec, side, out_dir / ".jpg_cache", args.jpeg_quality)
        n = len(frames)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = predictor.init_state(str(jpg_dir), offload_video_to_cpu=True,
                                         offload_state_to_cpu=True)
            n_applied = 0
            for obj_s, per_frame in objs.items():
                obj_id = int(obj_s)
                for idx_s, fp in sorted(per_frame.items(), key=lambda kv: int(kv[0])):
                    idx = int(idx_s)
                    if idx >= n:
                        # The source take may be longer than this one. Replaying a
                        # prompt at a frame that does not exist would either crash
                        # or silently attach to the wrong frame.
                        continue
                    pts = [(p[0], p[1]) for p in fp["points"]]
                    labs = [p[2] for p in fp["points"]]
                    if not pts:
                        continue
                    if not args.same_rectification:
                        pts = remap_points(pts, maps_s[side], maps_t[side], size)
                    predictor.add_new_points_or_box(
                        inference_state=state, frame_idx=idx, obj_id=obj_id,
                        points=np.array(pts, np.float32),
                        labels=np.array(labs, np.int32), clear_old_points=True)
                    n_applied += 1
            print(f"[from-prompts] {side}: applied {n_applied} prompt frame(s); "
                  f"propagating over {n} frames …", flush=True)
            masks = {}
            t0 = time.time()
            for idx, obj_ids, logits in predictor.propagate_in_video(state,
                                                                     start_frame_idx=0):
                m = None
                for lg in logits:
                    mk = (lg[0] > 0.0).cpu().numpy()
                    m = mk if m is None else (m | mk)
                masks[int(idx)] = m
            print(f"[from-prompts] {side}: propagated in {time.time()-t0:.0f}s", flush=True)

        empty = [i for i in range(n) if i not in masks or not masks[i].any()]
        if empty:
            # An all-zero mask file is an UNMASKED frame the backends never learn
            # about. Refuse rather than write one.
            raise SystemExit(
                f"{side}: {len(empty)} of {n} frames have an EMPTY mask "
                f"(first: {empty[:5]}). The replayed prompts do not cover this "
                f"take — annotate it with scripts/gripper_mask_annotate_viser.py.")

        k = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * args.dilate + 1,) * 2)
             if args.dilate else None)
        mdir = out_dir / "mask" / side
        mdir.mkdir(parents=True, exist_ok=True)
        areas = []
        for i in range(n):
            mm = masks[i].astype(np.uint8) * 255
            if k is not None:
                mm = cv2.dilate(mm, k)
            cv2.imwrite(str(mdir / frames[i].name), mm)
            areas.append(float((mm > 127).mean()))
            total += 1
        print(f"[from-prompts] {side}: wrote {n} masks -> {mdir}  "
              f"(area median {100*np.median(areas):.1f}%, max {100*max(areas):.1f}%)")

    (out_dir / "prompts_source.json").write_text(json.dumps(
        {"replayed_from": str(args.prompts),
         "prompts_rect": str(args.prompts_rect) if args.prompts_rect else None,
         "remapped": not args.same_rectification,
         "dilate_px": args.dilate,
         "note": "masks generated by REPLAYING a previous session's SAM2 clicks; "
                 "valid because the gripper is rigidly mounted, so its image "
                 "position is fixed across recordings of this rig",
         "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=2))
    print(f"[from-prompts] {total} masks total -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
