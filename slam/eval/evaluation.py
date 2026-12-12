# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared timestamp matching and fiducial trajectory evaluation."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from slam.result import SlamResult
from slam.eval.align import evaluate_trajectory, rotation_angle_deg

LABELS = {"cuvslam": "cuVSLAM stereo"}


def _match_to_gt(slam_ts: np.ndarray, gt_ts: np.ndarray, gt_poses: np.ndarray,
                 gt_valid: np.ndarray, tol_ns: int = 20_000_000):
    """For each slam timestamp, find the GT pose at the nearest frame timestamp.

    Match the NEAREST GT timestamp within `tol_ns` (default
    20 ms < one frame period). Unmatched or invalid-GT frames are dropped.
    Returns (idx_slam_used, gt_poses_matched).
    """
    order = np.argsort(gt_ts)
    gs = gt_ts[order].astype(np.int64)
    sl_idx, gt_matched = [], []
    for k, t in enumerate(slam_ts):
        t = int(t)
        j = int(np.searchsorted(gs, t))
        best, best_dt = None, tol_ns + 1
        for jj in (j - 1, j, j + 1):
            if 0 <= jj < len(gs):
                dt = abs(int(gs[jj]) - t)
                if dt < best_dt and gt_valid[order[jj]]:
                    best, best_dt = order[jj], dt
        if best is not None:
            sl_idx.append(k)
            gt_matched.append(gt_poses[best])
    return np.asarray(sl_idx, int), np.asarray(gt_matched)


def load_gt(rec: Path, source: str):
    """Load independent fiducial ground truth."""
    if source != "fiducial":
        raise ValueError("Only fiducial ground truth is supported.")
    with np.load(rec / "gt_fiducial.npz") as gt:
        return gt["poses"], gt["timestamps_ns"], gt["valid"]


def eval_backend(rec: Path, backend: str, align: str, gt):
    """Match a backend's poses to GT and evaluate. Returns an enriched ev dict."""
    sub = rec / "slam" / backend
    if not SlamResult.exists(sub):
        return None
    res = SlamResult.load(sub)
    gt_poses, gt_ts, gt_valid = gt
    sl_idx, gt_matched = _match_to_gt(res.timestamps_ns, gt_ts, gt_poses, gt_valid)
    if len(sl_idx) < 3:
        print(f"  [{backend}] only {len(sl_idx)} GT-matched frames, skipping")
        return None
    est = res.poses[sl_idx]
    ev = evaluate_trajectory(est, gt_matched, metric=bool(res.meta.get("metric", True)),
                             align=align)
    ts = res.timestamps_ns[sl_idx].astype(np.float64)
    ev.update(backend=backend, label=LABELS.get(backend, backend),
              metric=bool(res.meta.get("metric", True)),
              t_rel=(ts - ts[0]) / 1e9, est=est, gt=gt_matched,
              n_matched=len(sl_idx), runtime_s=res.meta.get("runtime_s", "?"))
    ev["rpe_t_m"], ev["rpe_r_deg"] = _rpe(est, gt_matched, ev["scale"], ev["t_rel"])

    # Path length and spatial extent over matched frames, independent of alignment.
    # Apply Sim(3) scale when comparing a non-metric estimate with metric GT.
    def _path_len(P):
        d = np.diff(P[:, :3, 3], axis=0)
        return float(np.sum(np.linalg.norm(d, axis=1)))

    def _gyration(P):
        """RMS distance of the camera centres from their centroid.

        Gyration measures spatial extent without accumulating per-frame noise
        along the trajectory. It is invariant to rotation and translation.
        """
        t = P[:, :3, 3]
        return float(np.sqrt(np.mean(np.sum((t - t.mean(axis=0)) ** 2, axis=1))))

    s = float(ev.get("scale", 1.0) or 1.0)
    ev["est_path_len_m"] = _path_len(est) * s
    ev["gt_path_len_m"] = _path_len(gt_matched)
    ev["est_gyration_m"] = _gyration(est) * s
    ev["gt_gyration_m"] = _gyration(gt_matched)
    return ev


def _rpe(est, gt, scale, t_rel, dt_s=1.0):
    """Relative Pose Error at ~dt_s spacing. est scaled by `scale` first so the
    translation RPE is metric-comparable even for scale-ambiguous (mono) methods."""
    est = est.copy()
    est[:, :3, 3] *= scale
    # frame delta closest to dt_s (fall back to 1 for sparse trajectories)
    if len(t_rel) > 1:
        med_dt = np.median(np.diff(t_rel))
        delta = max(1, int(round(dt_s / med_dt))) if med_dt > 0 else 1
    else:
        delta = 1
    te, re = [], []
    for i in range(len(est) - delta):
        Q = np.linalg.inv(gt[i]) @ gt[i + delta]
        P = np.linalg.inv(est[i]) @ est[i + delta]
        E = np.linalg.inv(Q) @ P
        te.append(float(np.linalg.norm(E[:3, 3])))
        re.append(rotation_angle_deg(E[:3, :3]))
    return np.asarray(te), np.asarray(re)

