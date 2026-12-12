# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Carry per-frame masks from one rectification of a recording to another.

Re-rectification changes image coordinates. Both rectifications derive from the
same raw frames, so masks can be transported through raw image coordinates:

    old rectified pixel --(old map)--> RAW pixel --(inverse new map)--> new pixel

``cv2.{fisheye.}initUndistortRectifyMap`` gives rectified -> raw. Going the other
way needs the inverse, which has no closed form, so it is built numerically: the
new map is a dense rectified->raw sampling, and scattering an old-rect mask into
raw and then sampling it with the new map composes the two correctly.

Concretely, per frame:
  1. paint the old mask into RAW space by forward-scattering through the old map
     (each old-rect pixel knows its raw source),
  2. close the pinholes that scattering leaves (the raw->rect mapping is not
     area-preserving, so a naive scatter is sparse where the map expands),
  3. sample that raw mask through the NEW map to land in new-rect space.

Nearest-neighbour throughout: a mask is a label, not an intensity. The result is
a mask of the same object under the new geometry, to within a pixel or two —
comfortably inside the dilation that make_masked_recording applies anyway.

Usage:
  python scripts/transfer_masks_between_rectifications.py \\
      --raw <recording>  --old-rect <recording>_rect --new-rect <recording>_rect_new \\
      --masks <old_rect>/gripper_mask/mask --out <new_rect>/gripper_mask/mask
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _maps(intr_path: Path, size, balance: float, fov_scale: float, dy_bias: float):
    """Rebuild the rectified->raw maps a rectification used, per eye."""
    import cv2
    intr = json.loads(Path(intr_path).read_text())
    L, R, S = intr["left"], intr["right"], intr["stereo"]
    K1 = np.asarray(L["K"], np.float64); D1 = np.asarray(L["dist"], np.float64).reshape(-1, 1)
    K2 = np.asarray(R["K"], np.float64); D2 = np.asarray(R["dist"], np.float64).reshape(-1, 1)
    Rm = np.asarray(S["R"], np.float64); T = np.asarray(S["T"], np.float64).reshape(3, 1)
    model = L.get("model", intr.get("model", "fisheye"))
    if model == "fisheye":
        R1, R2, P1, P2, _ = cv2.fisheye.stereoRectify(
            K1, D1[:4], K2, D2[:4], size, Rm, T, cv2.CALIB_ZERO_DISPARITY,
            newImageSize=size, balance=balance, fov_scale=fov_scale)
        P2 = P2.copy(); P2[1, 2] += dy_bias
        m1 = cv2.fisheye.initUndistortRectifyMap(K1, D1[:4], R1, P1, size, cv2.CV_32FC1)
        m2 = cv2.fisheye.initUndistortRectifyMap(K2, D2[:4], R2, P2, size, cv2.CV_32FC1)
    else:
        R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(
            K1, D1, K2, D2, size, Rm, T, flags=cv2.CALIB_ZERO_DISPARITY,
            newImageSize=size, alpha=balance)
        P2 = P2.copy(); P2[1, 2] += dy_bias
        m1 = cv2.initUndistortRectifyMap(K1, D1, R1, P1, size, cv2.CV_32FC1)
        m2 = cv2.initUndistortRectifyMap(K2, D2, R2, P2, size, cv2.CV_32FC1)
    return {"left": m1, "right": m2}


def transfer(mask, old_map, new_map, size, close_px: int = 5):
    """old-rect mask -> raw (scatter) -> new-rect (sample)."""
    import cv2
    w, h = size
    mx, my = old_map
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((h, w), np.uint8)
    rx = np.clip(np.round(mx[ys, xs]).astype(np.int32), 0, w - 1)
    ry = np.clip(np.round(my[ys, xs]).astype(np.int32), 0, h - 1)
    raw = np.zeros((h, w), np.uint8)
    raw[ry, rx] = 255
    if close_px:
        # Scattering is sparse wherever the map expands; close the pinholes so the
        # region is solid before it is resampled.
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
        raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, k)
    return cv2.remap(raw, new_map[0], new_map[1], cv2.INTER_NEAREST)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old-rect", type=Path, required=True)
    ap.add_argument("--new-rect", type=Path, required=True)
    ap.add_argument("--masks", type=Path, required=True,
                    help="dir containing left/ and right/ per-frame PNG masks")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--close-px", type=int, default=5)
    args = ap.parse_args()

    import cv2
    old_c = json.loads((args.old_rect / "calib.json").read_text())
    new_c = json.loads((args.new_rect / "calib.json").read_text())
    size = (int(old_c["width"]), int(old_c["height"]))
    if (int(new_c["width"]), int(new_c["height"])) != size:
        raise SystemExit("old and new rectifications differ in size; not supported")

    old_maps = _maps(old_c["source_intrinsics"], size, old_c["rectify_balance"],
                     old_c["rectify_fov_scale"], old_c.get("dy_bias_px", 0.0))
    new_maps = _maps(new_c["source_intrinsics"], size, new_c["rectify_balance"],
                     new_c["rectify_fov_scale"], new_c.get("dy_bias_px", 0.0))

    total = 0
    for side in ("left", "right"):
        src = args.masks / side
        if not src.is_dir():
            print(f"… no {src}, skipping"); continue
        dst = args.out / side
        dst.mkdir(parents=True, exist_ok=True)
        areas_before, areas_after = [], []
        for f in sorted(src.glob("*.png")):
            m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) > 127
            out = transfer(m, old_maps[side], new_maps[side], size, args.close_px)
            cv2.imwrite(str(dst / f.name), out)
            areas_before.append(float(m.mean())); areas_after.append(float((out > 127).mean()))
            total += 1
        print(f"  [{side}] {len(areas_before)} masks: area {100*np.mean(areas_before):.2f}% "
              f"-> {100*np.mean(areas_after):.2f}%  (a large change means the transfer "
              f"is wrong, not that the mask moved)")
    print(f"[transfer] wrote {total} masks -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
