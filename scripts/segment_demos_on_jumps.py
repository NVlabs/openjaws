# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Split each demo at pose jumps into continuous segments; keep the long ones.

    scripts/segment_demos_on_jumps.py --dataset data/macbook_slam/gear_08_29 \
        [--threshold 0.02] [--min-frames 32] [--backend cuvslam]

Supersedes the whole-demo reject in `scripts/filter_demo_step_jumps.py`. Same jump
test -- the sequential-neighbour analogue of GraspGen's
`point_cloud_outlier_removal` (`grasp_gen/utils/point_cloud_utils.py:53`), computed
as the first superdiagonal of `cdist(X, X)` -- a jump cuts the trajectory
instead of discarding it:

    step i is the transition frame i -> frame i+1.
    A jump at i ends the current segment at frame i, and the next segment
    starts at frame i+1.  Segments are inclusive [start, end].

    no jumps            -> one segment, the whole demo, unchanged
    jump at 100 of 300  -> segments [0,100] and [101,299]

Segments shorter than --min-frames are dropped. A demo whose every segment is too
short is rejected entirely.

Why cutting beats rejecting: a jump means the frames after it sit in a DIFFERENT
coordinate frame (cuVSLAM restarts its frame on tracking loss and does not report
it). The poses on either side are individually fine -- it is only the transition
across the seam that is meaningless. Throwing away a 300-frame demo because of one
bad seam discards ~299 good poses.

**The first step is skipped by default** (`--skip-first 1`): cuVSLAM's frame is
still settling on the very first interval, so a large first step is an
initialisation artefact rather than a tracking failure.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def step_distances(centres: np.ndarray) -> np.ndarray:
    """Euclidean distance between consecutive poses, using only NumPy."""
    return np.linalg.norm(np.diff(centres, axis=0), axis=1)


def segment(n_poses: int, jumps: list[int], min_frames: int):
    """Jump at step i -> segment ends at frame i, next starts at i+1."""
    segs, start = [], 0
    for i in sorted(jumps):
        segs.append((start, i))
        start = i + 1
    segs.append((start, n_poses - 1))
    kept = [(s, e) for s, e in segs if (e - s + 1) >= min_frames]
    dropped = [(s, e) for s, e in segs if (e - s + 1) < min_frames]
    return segs, kept, dropped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--backend", default="cuvslam")
    ap.add_argument("--threshold", type=float, default=0.02,
                    help="max allowed step between consecutive poses, m (default 0.02)")
    ap.add_argument("--min-frames", type=int, default=32,
                    help="a segment shorter than this is dropped (default 32)")
    ap.add_argument("--skip-first", type=int, default=1)
    ap.add_argument("-o", "--out", type=Path, default=None)
    a = ap.parse_args()

    ds = a.dataset.resolve()
    recs = sorted(p for p in ds.iterdir()
                  if p.is_dir() and not p.name.startswith("_")
                  and p.name.endswith("_rect")
                  and (p / "slam" / a.backend / "poses.npz").exists())
    if not recs:
        raise SystemExit(f"no {a.backend} poses under {ds}")

    out_demos, tot_seg, tot_frames_in, tot_frames_out = [], 0, 0, 0
    n_whole, n_split, n_dead = 0, 0, 0
    for r in recs:
        d = np.load(r / "slam" / a.backend / "poses.npz")
        T = d["poses"] if "poses" in d else d[d.files[0]]
        c = T[:, :3, 3].astype(np.float64)
        steps = step_distances(c)
        jumps = (np.flatnonzero(steps[a.skip_first:] > a.threshold)
                 + a.skip_first).tolist()
        segs, kept, dropped = segment(len(T), jumps, a.min_frames)

        tot_frames_in += len(T)
        tot_frames_out += sum(e - s + 1 for s, e in kept)
        tot_seg += len(kept)
        if not kept:
            n_dead += 1
        elif len(segs) == 1:
            n_whole += 1
        else:
            n_split += 1

        out_demos.append({
            "take": r.name[:-len("_rect")],
            "n_poses": int(len(T)),
            "n_jumps": len(jumps),
            "jump_steps": jumps[:50],
            "segments_all": [[int(s), int(e)] for s, e in segs],
            "segments_kept": [[int(s), int(e)] for s, e in kept],
            "segments_dropped": [[int(s), int(e)] for s, e in dropped],
            "n_frames_kept": int(sum(e - s + 1 for s, e in kept)),
            "status": ("unchanged" if len(segs) == 1 and kept else
                       "split" if kept else "rejected"),
        })

    out = a.out or (ds / "_demo_segments.json")
    out.write_text(json.dumps({
        "dataset": str(ds), "backend": a.backend,
        "threshold_m": a.threshold, "min_frames": a.min_frames,
        "skip_first_steps": a.skip_first,
        "rule": (f"cut at any step > {a.threshold} m (jump at step i ends a segment "
                 f"at frame i, next starts at i+1); drop segments shorter than "
                 f"{a.min_frames} frames"),
        "n_demos": len(out_demos), "n_segments_kept": tot_seg,
        "frames_in": tot_frames_in, "frames_kept": tot_frames_out,
        "demos": out_demos,
    }, indent=2))

    print(f"threshold {100*a.threshold:.1f} cm · min segment {a.min_frames} frames · "
          f"skipping first {a.skip_first} step(s)\n")
    print(f"  demos            : {len(out_demos)}")
    print(f"    unchanged      : {n_whole}  (no jumps)")
    print(f"    split          : {n_split}")
    print(f"    fully rejected : {n_dead}  (no segment reached {a.min_frames} frames)")
    print(f"  segments kept    : {tot_seg}")
    print(f"  frames  {tot_frames_in} -> {tot_frames_out} "
          f"({100*tot_frames_out/max(1,tot_frames_in):.1f}% retained)")

    split = [d for d in out_demos if d["status"] == "split"]
    if split:
        print(f"\n  {'split demo':<24}{'poses':>7}{'jumps':>7}  kept segments")
        for d in sorted(split, key=lambda x: -x["n_jumps"])[:20]:
            segs = " ".join(f"[{s}-{e}]" for s, e in d["segments_kept"])
            print(f"  {d['take'][-22:]:<24}{d['n_poses']:>7}{d['n_jumps']:>7}  "
                  f"{segs if segs else '(none)'}")
    dead = [d for d in out_demos if d["status"] == "rejected"]
    if dead:
        print(f"\n  fully rejected: {', '.join(d['take'][-18:] for d in dead)}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
