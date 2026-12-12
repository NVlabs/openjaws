# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trajectory alignment (Umeyama) + pose-error metrics.

Ports umeyama_alignment + rotation_angle_deg from
ext/3drw-synth/scripts/colmap_pose_benchmark.py, with an SE(3) (scale=1) variant.

All trajectories are cam2world; we align estimated camera CENTERS to GT centers,
then measure per-frame translation (ATE) and geodesic rotation error.
"""
from __future__ import annotations

import math

import numpy as np


def umeyama_alignment(source: np.ndarray, target: np.ndarray,
                      with_scale: bool = True):
    """Least-squares similarity aligning source→target points (N,3).

    Returns (scale, R, t) such that  target ≈ scale * R @ source + t.
    If with_scale=False, scale is forced to 1 (SE(3)).
    """
    if source.shape != target.shape or source.shape[0] < 3:
        raise ValueError("Need ≥3 paired poses for alignment.")
    src_mean = source.mean(axis=0)
    tgt_mean = target.mean(axis=0)
    src_c = source - src_mean
    tgt_c = target - tgt_mean
    cov = (tgt_c.T @ src_c) / source.shape[0]
    u, sing, vt = np.linalg.svd(cov)
    refl = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        refl[-1, -1] = -1
    R = u @ refl @ vt
    if with_scale:
        var = np.mean(np.sum(src_c * src_c, axis=1))
        scale = float(np.sum(sing * np.diag(refl)) / var)
    else:
        scale = 1.0
    t = tgt_mean - scale * R @ src_mean
    return scale, R, t


def rotation_angle_deg(rotation: np.ndarray) -> float:
    """Geodesic angle of a rotation matrix, in degrees."""
    value = (np.trace(rotation) - 1.0) / 2.0
    return math.degrees(math.acos(float(np.clip(value, -1.0, 1.0))))


def chordal_mean_rotation(rots: np.ndarray) -> np.ndarray:
    """Geodesic (chordal-L2) mean of a stack of (N,3,3) rotations via SVD."""
    M = np.mean(rots, axis=0)
    u, _, vt = np.linalg.svd(M)
    d = np.eye(3)
    d[2, 2] = np.sign(np.linalg.det(u @ vt))
    return u @ d @ vt


def evaluate_trajectory(
    est_poses: np.ndarray,   # (N,4,4) cam2world (estimated)
    gt_poses: np.ndarray,    # (N,4,4) cam2world (ground truth, same timestamps)
    metric: bool = True,
    align: str = "first_frame",   # "first_frame" (native, default) | "se3" | "sim3"
):
    """Align est→gt and compute per-frame errors.

    align="se3"        → Umeyama SE(3) (scale=1); true metric ATE + constant
                          sensor-offset removed from rotation.
    align="sim3"       → Umeyama Sim(3) (fits scale) — for scale-ambiguous methods.
    align="first_frame"→ NATIVE anchoring: place the whole trajectory using the GT
                          first pose (T_anchor = gt[0] @ inv(est[0])), no least
                          squares, no scale, no sensor-offset. error(0)=0 by
                          construction; errors are pure drift. Requires the SLAM
                          camera frame == GT optical-frame convention.

    Returns dict with per-frame arrays + summary scalars + the alignment.
    """
    est_c = est_poses[:, :3, 3]
    gt_c = gt_poses[:, :3, 3]

    # Diagnostic Sim(3) scale (always computed)
    sim3_scale, _, _ = umeyama_alignment(est_c, gt_c, with_scale=True)

    if align == "first_frame":
        # Native SE(3) anchor from the first matched pose — no optimisation.
        T_anchor = gt_poses[0] @ np.linalg.inv(est_poses[0])
        R_align = T_anchor[:3, :3]
        t_align = T_anchor[:3, 3]
        scale = 1.0
        R_sensor = np.eye(3)
        sensor_offset_deg = 0.0
        aligned_c = (est_c @ R_align.T) + t_align
        trans_err = np.linalg.norm(aligned_c - gt_c, axis=1)
        rot_err = np.empty(len(est_poses))
        for i in range(len(est_poses)):
            dR = gt_poses[i, :3, :3].T @ (R_align @ est_poses[i, :3, :3])
            rot_err[i] = rotation_angle_deg(dR)
        return _summarize(trans_err, rot_err, aligned_c, scale, sim3_scale,
                          R_align, t_align, R_sensor, sensor_offset_deg, len(est_poses))

    scale, R_align, t_align = umeyama_alignment(est_c, gt_c, with_scale=(align == "sim3"))

    aligned_c = (scale * (est_c @ R_align.T)) + t_align
    trans_err = np.linalg.norm(aligned_c - gt_c, axis=1)   # metres

    # Constant sensor-frame offset R_S between the SLAM camera frame and the GT
    # optical frame (a calibration/convention constant, not a tracking error).
    # World alignment R_align comes from positions (centers are invariant to a
    # body-frame rotation). Solve R_S as the geodesic mean of the residual:
    #   R_gt_i ≈ R_align · R_est_i · R_S
    resid = np.stack([(R_align @ est_poses[i, :3, :3]).T @ gt_poses[i, :3, :3]
                      for i in range(len(est_poses))])
    R_sensor = chordal_mean_rotation(resid)
    sensor_offset_deg = rotation_angle_deg(R_sensor)

    rot_err = np.empty(len(est_poses))
    for i in range(len(est_poses)):
        R_est_aligned = R_align @ est_poses[i, :3, :3] @ R_sensor
        dR = gt_poses[i, :3, :3].T @ R_est_aligned
        rot_err[i] = rotation_angle_deg(dR)

    return _summarize(trans_err, rot_err, aligned_c, scale, sim3_scale,
                      R_align, t_align, R_sensor, sensor_offset_deg, len(est_poses))


def _summarize(trans_err, rot_err, aligned_c, scale, sim3_scale,
               R_align, t_align, R_sensor, sensor_offset_deg, n):
    return {
        "trans_err_m": trans_err,
        "rot_err_deg": rot_err,
        "aligned_centers": aligned_c,
        "scale": scale,
        "sim3_scale": sim3_scale,
        "R_align": R_align,
        "t_align": t_align,
        "R_sensor": R_sensor,
        "sensor_offset_deg": sensor_offset_deg,
        "ate_rmse_m": float(np.sqrt(np.mean(trans_err**2))),
        "ate_mean_m": float(np.mean(trans_err)),
        "ate_median_m": float(np.median(trans_err)),
        "ate_max_m": float(np.max(trans_err)),
        "rot_mean_deg": float(np.mean(rot_err)),
        "rot_median_deg": float(np.median(rot_err)),
        "rot_max_deg": float(np.max(rot_err)),
        "n_frames": int(n),
    }


def align_full_poses(est_poses: np.ndarray, scale: float,
                     R_align: np.ndarray, t_align: np.ndarray,
                     R_sensor: np.ndarray | None = None) -> np.ndarray:
    """Apply the alignment to full (N,4,4) cam2world poses → aligned poses.

    Rotation: R_align · R_est · R_sensor (R_sensor = constant sensor-frame offset,
    identity if None). Translation: scale · R_align · center + t_align.
    """
    if R_sensor is None:
        R_sensor = np.eye(3)
    out = est_poses.copy().astype(np.float64)
    out[:, :3, :3] = R_align[None] @ est_poses[:, :3, :3] @ R_sensor[None]
    out[:, :3, 3] = (scale * (est_poses[:, :3, 3] @ R_align.T)) + t_align
    return out
