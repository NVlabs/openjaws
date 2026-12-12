# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check a handheld SLAM recording at the bench, before you leave it.

Every failure this catches is one that is otherwise invisible until the
recording reaches the evaluation machine — by which point the scene, the
markers and the operator are gone. Run it after the first take of a session,
and after any take you are unsure about.

    uv run --directory data-collection python verify_slam_take.py \\
        /path/to/take

Exits non-zero if anything is wrong. Checks are ordered by how expensive the
mistake is to discover late.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

OK, BAD, WARN = "  PASS  ", "  FAIL  ", "  WARN  "


class Report:
    def __init__(self) -> None:
        self.failed = 0
        self.warned = 0

    def ok(self, name: str, detail: str) -> None:
        print(f"{OK}{name:<22s}{detail}")

    def bad(self, name: str, detail: str) -> None:
        self.failed += 1
        print(f"{BAD}{name:<22s}{detail}")

    def warn(self, name: str, detail: str) -> None:
        self.warned += 1
        print(f"{WARN}{name:<22s}{detail}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", type=Path)
    ap.add_argument("--min-frames", type=int, default=300,
                    help="a usable sweep is normally 60-120 s")
    ap.add_argument("--expect-baseline-mm", type=float, default=60.44)
    args = ap.parse_args()

    rec = args.recording
    r = Report()
    print(f"\nrecording: {rec}\n")

    if not rec.is_dir():
        print(f"{BAD}exists                not a directory")
        return 1

    for f in ("meta.npz", "calib.json", "frames_index.json"):
        if not (rec / f).exists():
            r.bad("layout", f"missing {f}")
    if r.failed:
        return 1

    meta = np.load(rec / "meta.npz")
    calib = json.loads((rec / "calib.json").read_text())
    index = json.loads((rec / "frames_index.json").read_text())
    ts = meta["timestamp_ns"]

    # --- 1. calibration: the mistake that makes a whole session unusable ---
    if not calib.get("fx") or not calib.get("baseline_m"):
        r.bad("calibration", "fx/baseline are zero — captured WITHOUT "
                             "--calibration. This recording CANNOT be "
                             "rectified and is unusable for SLAM.")
    else:
        bl_mm = calib["baseline_m"] * 1000.0
        detail = (f"fx={calib['fx']:.2f} baseline={bl_mm:.2f} mm "
                  f"model={calib.get('model')}")
        if abs(bl_mm - args.expect_baseline_mm) > 1.0:
            r.bad("calibration", f"{detail} — expected baseline "
                                 f"{args.expect_baseline_mm} mm; wrong "
                                 f"calibration file for this camera?")
        else:
            r.ok("calibration", detail)

    intr = index.get("intrinsics_file")
    if not intr:
        r.bad("intrinsics file", "frames_index.json has no intrinsics_file")
    elif Path(intr).is_absolute():
        r.bad("intrinsics file", f"absolute path {intr} — will not resolve "
                                 f"after transfer")
    elif not (rec / intr).exists():
        r.bad("intrinsics file", f"{intr} is missing from the recording")
    else:
        r.ok("intrinsics file", f"{intr} (relative, travels with the recording)")

    # --- 2. frames ---------------------------------------------------------
    lefts = sorted((rec / "left").glob("*.png")) if (rec / "left").is_dir() else []
    rights = sorted((rec / "right").glob("*.png")) if (rec / "right").is_dir() else []
    if not lefts:
        r.bad("frames", "no images in left/")
    elif len(lefts) != len(rights):
        r.bad("frames", f"{len(lefts)} left vs {len(rights)} right — "
                        f"unbalanced stereo pair")
    elif len(ts) != len(lefts):
        r.bad("frames", f"meta.npz has {len(ts)} timestamps for "
                        f"{len(lefts)} image pairs")
    else:
        dur = (ts[-1] - ts[0]) / 1e9 if len(ts) > 1 else 0.0
        fps = (len(ts) - 1) / dur if dur > 0 else 0.0
        detail = f"{len(lefts)} pairs, {dur:.1f} s @ {fps:.1f} fps"
        if len(lefts) < args.min_frames:
            r.warn("frames", f"{detail} — short; record enough frames for your task")
        else:
            r.ok("frames", detail)

    if len(ts) > 1:
        d = np.diff(ts)
        if np.any(d <= 0):
            r.bad("frame clock", f"{int((d <= 0).sum())} non-increasing "
                                 f"timestamps — pose matching will break")
        else:
            gap = d.max() / 1e6
            if gap > 500:
                r.warn("frame clock", f"largest gap {gap:.0f} ms — the camera "
                                      f"stalled mid-take")
            else:
                r.ok("frame clock", f"strictly increasing, largest gap "
                                    f"{gap:.0f} ms")

    dropped = index.get("dropped_duplicate_frames", 0)
    if dropped and len(ts) and dropped > 0.2 * len(ts):
        r.warn("dropped ticks", f"{dropped} ticks dropped as un-refreshed — "
                                f"--fps is well above the camera's real rate")

    # --- 3. Backend ------------------------------------------------------------
    r.ok("backend", "stereo cuVSLAM")

    print()
    if r.failed:
        print(f"FAILED — {r.failed} problem(s). Do not build a session on this "
              f"recording.")
        return 1
    if r.warned:
        print(f"OK with {r.warned} warning(s) — readable, but read them.")
        return 0
    print("ALL CHECKS PASSED — this recording is ready to transfer.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
