# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Flag tracking-reset teleports in a SLAM trajectory.

    scripts/check_slam_jumps.py <slam/cuvslam/poses.npz> [--fps 30] [--max-speed 3.0]

cuVSLAM can restart in a new coordinate frame after tracking loss. Without a
tracking-quality field, the discontinuity appears as a large position step.

A per-step displacement above what the hardware can physically move in one frame
interval is therefore the only available reset signal. Two independent tests, so a
run is not judged solely on an absolute threshold that depends on the rig:

  physical  step > max_speed / fps            (default 3 m/s -- generous for a
                                               handheld gripper or a robot arm)
  robust    step > 10x the median step        (scale-free; catches a slow rig whose
                                               teleports are still small in absolute
                                               terms)

Exit code 1 if any jump is found, so a caller can gate on it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("poses", type=Path)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--max-speed", type=float, default=3.0,
                    help="m/s the rig can physically move (default 3.0)")
    ap.add_argument("--robust-factor", type=float, default=10.0)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    d = np.load(a.poses)
    key = "poses" if "poses" in d else d.files[0]
    T = d[key]
    if T.ndim != 3 or T.shape[-2:] != (4, 4):
        raise SystemExit(f"{a.poses}: expected (N,4,4), got {T.shape}")
    c = T[:, :3, 3]
    step = np.linalg.norm(np.diff(c, axis=0), axis=1)
    if len(step) == 0:
        print("[jumps] fewer than 2 poses; nothing to check")
        return 0

    med = float(np.median(step))
    phys_lim = a.max_speed / a.fps
    rob_lim = a.robust_factor * med if med > 0 else np.inf
    lim = min(phys_lim, rob_lim)
    bad = np.nonzero(step > lim)[0]

    n = len(step) + 1
    if not a.quiet:
        print(f"[jumps] {a.poses}")
        print(f"[jumps] {n} poses · median step {1000*med:.2f} mm · "
              f"limit {1000*lim:.1f} mm "
              f"(physical {1000*phys_lim:.1f}, robust {1000*rob_lim:.1f})")
    if len(bad) == 0:
        print(f"[jumps] OK — no tracking resets detected ({n} poses)")
        return 0

    frac = 100.0 * len(bad) / len(step)
    early = 100.0 * np.mean(bad < 0.2 * len(step))
    print(f"[jumps] *** {len(bad)} JUMP(S) ({frac:.1f}% of steps), "
          f"largest {1000*step[bad].max():.0f} mm, {early:.0f}% in the first 20% "
          f"of the sequence")
    print(f"[jumps] first indices: {bad[:10].tolist()}")
    print("[jumps] cuVSLAM restarts its coordinate frame on tracking loss and does "
          "not report it; these poses are NOT one consistent trajectory.")
    print("[jumps] Split the trajectory at resets, or recapture with better visual tracking.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
