# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reject a whole demo if any sequential pose-to-pose step exceeds a threshold.

    scripts/filter_demo_step_jumps.py --dataset data/macbook_slam/gear_08_29 \
        [--threshold 0.02] [--backend cuvslam] [-o <dataset>/_demo_filter.json]

The sequential analogue of GraspGen's `point_cloud_outlier_removal`
(`grasp_gen/utils/point_cloud_utils.py:53`), which runs `torch.cdist` K-NN over a
point cloud and drops points whose neighbour distance exceeds a threshold. Here the
"cloud" is a trajectory, and the neighbour of interest is the NEXT pose in time --
so this is a 1-NN-in-sequence test rather than a spatial K-NN, and the unit of
rejection is the whole demo, not the point: a single teleport means the trajectory
is not one consistent reconstruction, and the frames after it sit in a different
coordinate frame. Dropping just the offending point would silently splice two
frames together.

**The first step is skipped by design** (`d[0]`, pose 0 -> pose 1). cuVSLAM's
coordinate frame is still settling on the first interval and a large first step is
an initialisation artefact, not a tracking failure -- rejecting on it would throw
away otherwise-clean demos.

Writes a JSON verdict per demo so the viewer and the exporter agree on one list
rather than each re-deriving it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def step_distances(centres: np.ndarray) -> np.ndarray:
    """Euclidean distance between consecutive poses, using only NumPy."""
    return np.linalg.norm(np.diff(centres, axis=0), axis=1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--backend", default="cuvslam")
    ap.add_argument("--threshold", type=float, default=0.02,
                    help="max allowed step between consecutive poses, metres "
                         "(default 0.02 = 2 cm)")
    ap.add_argument("--skip-first", type=int, default=1,
                    help="ignore this many leading steps (default 1)")
    ap.add_argument("-o", "--out", type=Path, default=None)
    a = ap.parse_args()

    ds = a.dataset.resolve()
    recs = sorted(p for p in ds.iterdir()
                  if p.is_dir() and not p.name.startswith("_")
                  and p.name.endswith("_rect")
                  and (p / "slam" / a.backend / "poses.npz").exists())
    if not recs:
        raise SystemExit(f"no {a.backend} poses under {ds}")

    results = []
    for r in recs:
        d = np.load(r / "slam" / a.backend / "poses.npz")
        T = d["poses"] if "poses" in d else d[d.files[0]]
        c = T[:, :3, 3].astype(np.float64)
        steps = step_distances(c)
        tested = steps[a.skip_first:]
        bad = np.flatnonzero(tested > a.threshold) + a.skip_first
        results.append({
            "take": r.name[:-len("_rect")],
            "accepted": bool(len(bad) == 0),
            "n_poses": int(len(T)),
            "max_step_m": float(tested.max()) if len(tested) else 0.0,
            "median_step_m": float(np.median(tested)) if len(tested) else 0.0,
            "n_violations": int(len(bad)),
            "violation_indices": bad[:20].tolist(),
            "first_step_m": float(steps[0]) if len(steps) else 0.0,
        })

    acc = [r for r in results if r["accepted"]]
    rej = [r for r in results if not r["accepted"]]
    out = a.out or (ds / "_demo_filter.json")
    out.write_text(json.dumps({
        "dataset": str(ds), "backend": a.backend,
        "threshold_m": a.threshold, "skip_first_steps": a.skip_first,
        "rule": ("reject the whole demo if ANY consecutive pose-to-pose step "
                 f"exceeds {a.threshold} m, ignoring the first "
                 f"{a.skip_first} step(s)"),
        "n_total": len(results), "n_accepted": len(acc), "n_rejected": len(rej),
        "accepted": [r["take"] for r in acc],
        "rejected": [r["take"] for r in rej],
        "demos": results,
    }, indent=2))

    print(f"threshold {a.threshold*100:.1f} cm, skipping first {a.skip_first} step(s)")
    print(f"  ACCEPTED {len(acc)}/{len(results)}   REJECTED {len(rej)}")
    if rej:
        print(f"\n  {'rejected take':<24}{'max step':>10}{'viol':>6}{'poses':>7}")
        for r in sorted(rej, key=lambda x: -x["max_step_m"]):
            print(f"  {r['take'][-22:]:<24}{100*r['max_step_m']:>8.1f}cm"
                  f"{r['n_violations']:>6}{r['n_poses']:>7}")
    worst = max(acc, key=lambda x: x["max_step_m"]) if acc else None
    if worst:
        print(f"\n  worst accepted: {worst['take'][-22:]} "
              f"max step {100*worst['max_step_m']:.1f} cm")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
