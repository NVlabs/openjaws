# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ATE and RPE exactly as defined in Sturm et al., "A Benchmark for the Evaluation
of RGB-D SLAM Systems" (IROS 2012) -- §V-A (RPE) and §V-B (ATE).

ATE uses the full SE(3) residual F_i := Q_i^-1 S P_i and reports translation
RMSE plus a rotational analogue. RPE compares relative motions, making it
independent of global rigid alignment while remaining sensitive to scale.

Δ is in FRAMES of the source recording, not in matched-trajectory index. Frames
where the fiducial GT is invalid are dropped before evaluation, so consecutive
entries of the matched arrays are not necessarily consecutive in time; pairing on
index would silently mix Δ=1 with Δ=7 across a dropout. Pairs are therefore
selected on TIMESTAMP, keeping only those within half a frame period of Δ/fps.

`--apply-sim3-scale` rescales the estimate by a fitted Sim(3) factor to separate
scale error from trajectory shape error.

Usage:
  PYTHONPATH=$PWD .venv/bin/python -m slam.eval.tum_metrics \\
      --recordings /path/to/session/*_rect_masked --gt-source fiducial --deltas 1 5 10
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- #
# SE(3) helpers
# --------------------------------------------------------------------------- #
def se3_inv(T: np.ndarray) -> np.ndarray:
    """Inverse of a stack of (N,4,4) rigid transforms, via R^T / -R^T t.

    Not np.linalg.inv: that ignores the block structure and would let a
    near-singular numerical inverse pass silently on a matrix we KNOW is rigid."""
    T = np.atleast_3d(T).reshape(-1, 4, 4)
    R, t = T[:, :3, :3], T[:, :3, 3]
    out = np.tile(np.eye(4), (len(T), 1, 1))
    out[:, :3, :3] = np.swapaxes(R, 1, 2)
    out[:, :3, 3] = -np.einsum("nij,nj->ni", out[:, :3, :3], t)
    return out


def rot_angle_deg(R: np.ndarray) -> np.ndarray:
    """Geodesic angle of a stack of rotations: arccos((tr(R)-1)/2)."""
    R = np.atleast_3d(R).reshape(-1, 3, 3)
    tr = np.trace(R, axis1=1, axis2=2)
    return np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))


def umeyama_alignment(P: np.ndarray, Q: np.ndarray, with_scale: bool = False):
    """Closed-form least-squares S mapping estimated centres P onto GT centres Q.
    Returns (s, R, t) with Q ~= s·R·P + t.

    This is UMEYAMA (1991), the SVD route -- not Horn (1987), which the TUM paper
    cites and which solves the same optimisation by a different algorithm: pack the
    cross-covariance into a 4x4 symmetric N and take the eigenvector of its largest
    eigenvalue as the optimal unit quaternion. The two agree on the rotation to
    machine precision (verified: max|R_horn - R_svd| = 8.9e-16), but they are not
    interchangeable in two respects:

      * Unit quaternions parameterise SO(3), so Horn cannot return a reflection.
        The SVD can, which is what the det() guard below is for -- that correction
        is precisely Umeyama's contribution over Arun et al. (1987).
      * Horn's own scale (his eq. 42) is the SYMMETRIC sqrt(sum|q|^2 / sum|p|^2),
        while Umeyama's is the asymmetric least-squares sum(q.Rp)/sum|p|^2. On test
        data these differ by ~0.01%. Immaterial for ATE, where scale is forced to 1,
        but they are different estimators if with_scale=True is ever used.
    """
    muP, muQ = P.mean(0), Q.mean(0)
    Pc, Qc = P - muP, Q - muQ
    H = (Pc.T @ Qc) / len(P)
    U, D, Vt = np.linalg.svd(H)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:      # reflection guard
        S[2, 2] = -1.0
    R = Vt.T @ S @ U.T
    s = float(np.trace(np.diag(D) @ S) / ((Pc ** 2).sum() / len(P))) if with_scale else 1.0
    t = muQ - s * (R @ muP)
    return s, R, t


def horn_alignment(P: np.ndarray, Q: np.ndarray, with_scale: bool = False,
                   symmetric_scale: bool = False):
    """HORN (1987), "Closed-form solution of absolute orientation using unit
    quaternions" -- the algorithm the TUM benchmark paper actually cites.

    Build the 3x3 cross-covariance M = sum p_i q_i^T, pack its nine elements into
    the 4x4 symmetric N, and take the eigenvector of N's LARGEST eigenvalue as the
    optimal unit quaternion; convert that to R. Because unit quaternions
    parameterise SO(3), this cannot return a reflection -- no det() guard needed,
    unlike the SVD route in umeyama_alignment().

    ``symmetric_scale`` selects Horn's own eq. (42), s = sqrt(sum|q|^2/sum|p|^2),
    instead of the asymmetric least-squares scale Umeyama uses. They are different
    estimators (~0.01% apart on test data); the default here is the least-squares
    one so the two functions are comparable term by term."""
    muP, muQ = P.mean(0), Q.mean(0)
    p, q = P - muP, Q - muQ
    M = p.T @ q
    Sxx, Sxy, Sxz = M[0]
    Syx, Syy, Syz = M[1]
    Szx, Szy, Szz = M[2]
    N = np.array([
        [Sxx + Syy + Szz, Syz - Szy,        Szx - Sxz,        Sxy - Syx       ],
        [Syz - Szy,       Sxx - Syy - Szz,  Sxy + Syx,        Szx + Sxz       ],
        [Szx - Sxz,       Sxy + Syx,       -Sxx + Syy - Szz,  Syz + Szy       ],
        [Sxy - Syx,       Szx + Sxz,        Syz + Szy,       -Sxx - Syy + Szz ]])
    w, V = np.linalg.eigh(N)
    q0, qx, qy, qz = V[:, int(np.argmax(w))]
    R = np.array([
        [q0*q0 + qx*qx - qy*qy - qz*qz, 2*(qx*qy - q0*qz),             2*(qx*qz + q0*qy)],
        [2*(qy*qx + q0*qz),             q0*q0 - qx*qx + qy*qy - qz*qz, 2*(qy*qz - q0*qx)],
        [2*(qz*qx - q0*qy),             2*(qz*qy + q0*qx),             q0*q0 - qx*qx - qy*qy + qz*qz]])
    if not with_scale:
        s = 1.0
    elif symmetric_scale:
        s = float(np.sqrt((q ** 2).sum() / (p ** 2).sum()))
    else:
        s = float((q * (p @ R.T)).sum() / (p ** 2).sum())
    return s, R, muQ - s * (R @ muP)


def chordal_mean_rotation(Rs: np.ndarray) -> np.ndarray:
    """Rotation closest to a set of rotations in the Frobenius sense."""
    U, _, Vt = np.linalg.svd(Rs.mean(axis=0))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    return U @ S @ Vt


def _stats(v: np.ndarray) -> dict:
    return {"rmse": float(np.sqrt(np.mean(v ** 2))), "mean": float(np.mean(v)),
            "median": float(np.median(v)), "std": float(np.std(v)),
            "min": float(np.min(v)), "max": float(np.max(v)), "n": int(len(v))}


# --------------------------------------------------------------------------- #
# ATE  (paper eq. 4-5, plus the rotational analogue)
# --------------------------------------------------------------------------- #
def ate(est: np.ndarray, gt: np.ndarray, with_scale: bool = False,
        remove_sensor_offset: bool = True) -> dict:
    """F_i := Q_i^-1 · S · P_i   (eq. 4), reported as RMSE over i (eq. 5).

    ``remove_sensor_offset`` divides out the CONSTANT body-frame rotation between
    the SLAM camera frame and the GT optical frame before measuring rot(F_i). That
    offset is a frame convention, not tracking error, and would otherwise put a
    constant floor under every rotation number. The raw paper value is returned too,
    as ``rot_raw``, so the size of the convention offset is visible rather than
    assumed."""
    P, Q = np.asarray(est, float), np.asarray(gt, float)
    s, R, t = umeyama_alignment(P[:, :3, 3], Q[:, :3, 3], with_scale=with_scale)

    S = np.eye(4)
    S[:3, :3] = s * R
    S[:3, 3] = t
    F = se3_inv(Q) @ (S @ P)                                   # (N,4,4)

    trans = np.linalg.norm(F[:, :3, 3], axis=1)
    rot_raw = rot_angle_deg(F[:, :3, :3])

    R_sensor = np.eye(3)
    if remove_sensor_offset:
        R_sensor = chordal_mean_rotation(F[:, :3, :3])
        rot = rot_angle_deg(F[:, :3, :3] @ R_sensor.T)
    else:
        rot = rot_raw
    return {"trans_m": _stats(trans), "rot_deg": _stats(rot),
            "rot_raw_deg": _stats(rot_raw),
            "sensor_offset_deg": float(rot_angle_deg(R_sensor[None])[0]),
            "scale": s, "per_frame_trans_m": trans, "per_frame_rot_deg": rot}


# --------------------------------------------------------------------------- #
# RPE  (paper eq. 1-2)
# --------------------------------------------------------------------------- #
def rpe(est: np.ndarray, gt: np.ndarray, ts_ns: np.ndarray, delta_frames: int,
        fps: float, tol_frac: float = 0.5) -> dict | None:
    """E_i := (Q_i^-1 Q_{i+Δ})^-1 (P_i^-1 P_{i+Δ})   (eq. 1).

    Pairs are matched on TIMESTAMP, not on array index: dropped invalid-GT frames
    make index spacing an unreliable proxy for Δ, and pairing on index would quietly
    average a Δ=1 drift together with a Δ=7 one across every dropout.

    Invariant to the global alignment S (only relative motions enter), so no Umeyama
    is applied here. NOT invariant to scale."""
    ts = np.asarray(ts_ns, np.int64)
    want = delta_frames / fps * 1e9
    tol = tol_frac / fps * 1e9

    # For each i, the j whose timestamp is closest to ts[i] + Δ/fps.
    j = np.searchsorted(ts, ts + want)
    i_idx, j_idx = [], []
    for i in range(len(ts)):
        for jj in (j[i] - 1, j[i], j[i] + 1):
            if 0 <= jj < len(ts) and abs((ts[jj] - ts[i]) - want) <= tol:
                i_idx.append(i); j_idx.append(jj)
                break
    if len(i_idx) < 3:
        return None
    i_idx, j_idx = np.array(i_idx), np.array(j_idx)

    P, Q = np.asarray(est, float), np.asarray(gt, float)
    Q_rel = se3_inv(Q[i_idx]) @ Q[j_idx]
    P_rel = se3_inv(P[i_idx]) @ P[j_idx]
    E = se3_inv(Q_rel) @ P_rel

    return {"delta_frames": delta_frames,
            "delta_s": delta_frames / fps,
            "trans_m": _stats(np.linalg.norm(E[:, :3, 3], axis=1)),
            "rot_deg": _stats(rot_angle_deg(E[:, :3, :3])),
            "n_pairs": len(i_idx)}


def rpe_averaged(est, gt, ts_ns, deltas, fps) -> dict:
    """Paper eq. (3) restricted to the requested Δ set: the RMSE is computed per Δ
    and then averaged over Δ. Averaging the RMSEs is NOT the same as pooling all
    pairs and taking one RMSE -- the paper averages the per-Δ RMSEs, so that is what
    this does, and the per-Δ values are returned alongside so the average can never
    hide a Δ that behaved differently."""
    per = {}
    for d in deltas:
        r = rpe(est, gt, ts_ns, d, fps)
        if r is not None:
            per[d] = r
    if not per:
        return {"per_delta": {}, "avg_trans_rmse_m": float("nan"),
                "avg_rot_rmse_deg": float("nan")}
    return {"per_delta": per,
            "avg_trans_rmse_m": float(np.mean([r["trans_m"]["rmse"] for r in per.values()])),
            "avg_rot_rmse_deg": float(np.mean([r["rot_deg"]["rmse"] for r in per.values()])),
            "deltas": sorted(per)}
