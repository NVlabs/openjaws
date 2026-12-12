# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Create a masked copy of a rectified stereo PNG recording.

Gripper and fiducial masks are combined and painted over both eyes. Calibration,
metadata, and poses are copied through. Per-frame masks live under
``<mask-dir>/mask/{left,right}/NNNNNN.png``; static masks under
``static_mask/{left,right}.png`` apply one mask to the whole recording. Use
per-frame masks for articulated fingers.

Usage:
  .venv/bin/python scripts/make_masked_recording.py \
      --recording /path/to/take_rect --mask-dir /path/to/gripper_masks \
      --out /path/to/take_rect_masked
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recording", type=Path, required=True)
    ap.add_argument("--mask-dir", type=Path, default=None,
                    help="gripper mask dir (mask/{left,right}/ per-frame, or "
                         "static_mask/{left,right}.png). OPTIONAL: omit it to "
                         "mask ONLY the fiducial, which is what a handheld rig "
                         "needs when the gripper mask has not been built (or "
                         "there is nothing to mask). At least one of --mask-dir "
                         "/ --fiducial-mask-dir must be given -- a 'masked' "
                         "recording that masks nothing would silently be a copy.")
    ap.add_argument("--fiducial-mask-dir", type=Path, default=None,
                    help="per-frame fiducial masks (<dir>/{left,right}/NNNNNN.png "
                         "from `fiducial_gt.py --write-masks`). OR'd with the "
                         "static gripper mask so the SLAM backends never see the "
                         "fiducial -- see specs/slam_fiducial.md.")
    ap.add_argument("--allow-missing-fiducial-mask", action="store_true",
                    help="tolerate frames with no fiducial mask file (default: "
                         "hard-fail, because a silently unmasked frame hands the "
                         "backends a free look at the target)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fill", default="black", choices=["black", "red"],
                    help="colour painted over masked pixels: black for SLAM input, "
                         "red for visualization.")
    args = ap.parse_args()

    import cv2

    rec, out = args.recording.resolve(), args.out.resolve()
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")

    if args.mask_dir is None and args.fiducial_mask_dir is None:
        raise SystemExit(
            "nothing to mask: pass --mask-dir (gripper) and/or "
            "--fiducial-mask-dir (fiducial). Writing a 'masked' recording that "
            "masks nothing would be an invisible copy, and every downstream "
            "result would silently be an UNMASKED one.")

    per_frame = args.mask_dir is not None and all(
        (args.mask_dir / "mask" / s).is_dir() for s in ("left", "right"))
    static_masks = None
    if args.mask_dir is None:
        print("[masked-rec] no --mask-dir: masking the FIDUCIAL ONLY "
              "(the gripper is left visible to the backends)")
    elif not per_frame:
        static_masks = {s: cv2.imread(str(args.mask_dir / "static_mask" / f"{s}.png"),
                                      cv2.IMREAD_GRAYSCALE) for s in ("left", "right")}
        for s in ("left", "right"):
            if static_masks[s] is None:
                raise SystemExit(f"neither mask/{{left,right}}/ (per-frame) nor "
                                 f"static_mask/{s}.png found in {args.mask_dir}")
            static_masks[s] = static_masks[s] > 127
        print(f"[masked-rec] WARNING: using a single STATIC mask for the whole "
              f"recording ({args.mask_dir}/static_mask/) -- fine only if the "
              f"gripper genuinely never moves in-frame. Prefer mask/{{left,right}}/ "
              f"(per-frame) for an articulated gripper.")
    for s in ("left", "right"):
        (out / s).mkdir(parents=True)

    # The fiducial is a MOVING target in image space, so unlike the gripper it
    # needs a per-frame mask. Without this the backends get a patch of ideal,
    # highly-repeatable features from the very apparatus used to measure them --
    # the benchmark would partly be scoring its own ruler (specs/slam_fiducial.md).
    fid_dir = args.fiducial_mask_dir
    fill = (0, 0, 255) if args.fill == "red" else (0, 0, 0)   # BGR
    n = n_fid = 0
    for s in ("left", "right"):
        for p in sorted((rec / s).glob("*.png")):
            img = cv2.imread(str(p))
            if args.mask_dir is None:
                m = None                                # fiducial-only mode
            elif per_frame:
                mp = args.mask_dir / "mask" / s / p.name
                gm = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if gm is None:
                    raise SystemExit(f"missing per-frame gripper mask {mp}")
                m = gm > 127
            else:
                m = static_masks[s]
            if m is not None:
                img[m] = fill                           # paint out the gripper
            if fid_dir is not None:
                fp = fid_dir / s / p.name
                fm = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE) if fp.exists() else None
                if fm is None:
                    if not args.allow_missing_fiducial_mask:
                        raise SystemExit(
                            f"missing fiducial mask {fp} -- rerun fiducial_gt.py "
                            f"--write-masks, or pass --allow-missing-fiducial-mask")
                elif fm.shape == img.shape[:2]:
                    hit = fm > 127
                    img[hit] = fill                     # paint out the fiducial
                    n_fid += int(hit.any())
                else:
                    raise SystemExit(f"fiducial mask {fp} is {fm.shape}, "
                                     f"image is {img.shape[:2]}")
            cv2.imwrite(str(out / s / p.name), img, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            n += 1
    # gt_fiducial.{npz,json} ride along too, so `--gt-source fiducial` works on the
    # masked copy: masking blacks out image pixels, it does not move the camera.
    for f in ("meta.npz", "gt_poses.npz", "poses.npz", "calib.json",
              "frames_index.json",
              "gt_fiducial.npz", "gt_fiducial.json"):
        if (rec / f).exists():
            shutil.copy2(rec / f, out / f)
    extra = (f" + fiducial masked on {n_fid} of them" if args.fiducial_mask_dir
             else "")
    # Name the sources actually applied. Claiming a "static gripper mask" when
    # --mask-dir was omitted would misreport what the backends were shown, which
    # is exactly the provenance the masked copy exists to make auditable.
    if args.mask_dir is None:
        what = "the fiducial mask only (gripper NOT masked)"
    else:
        what = ("per-frame gripper masks" if per_frame
                else "a static gripper mask")
    print(f"[masked-rec] wrote {out}  ({n} images painted {args.fill} with "
          f"{what}{extra})")


if __name__ == "__main__":
    main()
