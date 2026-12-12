# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PnP with the two ambiguities that make naive fiducial GT wrong.

A planar target has **two** failure modes that both produce a pose which
reprojects essentially perfectly, so neither can be rejected on residual alone:

1. **Mirror ambiguity.**  Near frontal-parallel viewing, a plane admits two poses
   related by a reflection about the plane.  Their reprojection errors are nearly
   equal, so the solver flips between them frame to frame -- ~1 deg of rotation
   jitter with correlated depth jumps, indistinguishable from SLAM error.
2. **Corner-ordering ambiguity** (checkerboards).  OpenCV may return the corners
   from either end, which is a 180 deg rotation of the target about its normal.
   Both orderings reproject *exactly*.

Neither is resolvable from a single frame.  Both are resolved here the only way
they can be -- by **temporal continuity**: enumerate every candidate, keep those
whose residual is competitive with the best, and among those pick the one closest
to the previous accepted pose.

A global 180 deg flip on the *first* frame is harmless: it just redefines the
world frame by a constant, which the evaluator's alignment absorbs.  A *per-frame*
flip is catastrophic.  Hence: enforce consistency, don't fight the global choice.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from openjaws.fiducial.targets import Detection


def rotation_distance_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Geodesic angle between two rotation matrices, in degrees."""
    c = np.clip((np.trace(a.T @ b) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


@dataclass
class PoseSolution:
    """``cam_T_target``: maps a point in the target frame into the camera frame."""
    R: np.ndarray                 # (3,3)
    t: np.ndarray                 # (3,)
    rms_px: float
    n_points: int                 # inliers used
    n_detected: int               # points the detector returned
    n_candidates: int             # poses enumerated (ambiguity breadth)
    ambiguity_rms_ratio: float    # 2nd-best rms / best rms (1.0 == fully ambiguous)
    ambiguity_rot_deg: float      # rotation between best and 2nd-best candidate
    reversed_order: bool          # the 180 deg corner ordering was chosen
    detail: dict = field(default_factory=dict)

    def matrix(self) -> np.ndarray:
        """4x4 cam_T_target."""
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3, 3] = self.t
        return T

    def world_T_cam(self) -> np.ndarray:
        """4x4 world_T_cam, with ``world := target frame``.

        Legal only because the target is static -- see specs/slam_fiducial.md.
        """
        return np.linalg.inv(self.matrix())


def _rms(obj, img, rvec, tvec, K, dist) -> float:
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    d = proj.reshape(-1, 2) - img.reshape(-1, 2)
    return float(np.sqrt(np.mean(np.sum(d * d, axis=1))))


def _candidates(obj, img, K, dist, planar, ransac_px):
    """Enumerate refined pose candidates for one correspondence ordering."""
    n = len(obj)
    if n < 4:
        return []
    flag = cv2.SOLVEPNP_IPPE if planar else cv2.SOLVEPNP_SQPNP

    # RANSAC first, purely to identify outliers (mis-detected / occluded points).
    inl = np.arange(n)
    try:
        ok, rv, tv, inliers = cv2.solvePnPRansac(
            obj, img, K, dist, flags=flag,
            reprojectionError=ransac_px, iterationsCount=200, confidence=0.999)
        if ok and inliers is not None and len(inliers) >= 4:
            inl = inliers.reshape(-1)
    except cv2.error:
        pass
    o, i2 = np.ascontiguousarray(obj[inl]), np.ascontiguousarray(img[inl])
    if len(o) < 4:
        return []

    try:
        retval, rvecs, tvecs, _ = cv2.solvePnPGeneric(o, i2, K, dist, flags=flag)
    except cv2.error:
        return []
    if not retval or rvecs is None or len(rvecs) == 0:
        return []

    out = []
    for rv, tv in zip(rvecs, tvecs):
        rv, tv = np.asarray(rv, np.float64), np.asarray(tv, np.float64)
        try:
            rv, tv = cv2.solvePnPRefineLM(o, i2, K, dist, rv, tv)
        except cv2.error:
            pass
        out.append((cv2.Rodrigues(rv)[0], tv.reshape(3),
                    _rms(o, i2, rv, tv, K, dist), len(o)))
    return out


def solve_pose(det: Detection, K: np.ndarray, dist: np.ndarray,
               prev_R: Optional[np.ndarray] = None,
               *, ransac_px: float = 3.0,
               rms_tolerance: float = 2.0) -> Optional[PoseSolution]:
    """Solve ``cam_T_target``, resolving both ambiguities against ``prev_R``.

    ``prev_R`` is the previously **accepted** rotation (not merely the previous
    frame's) so a rejected frame cannot cascade into a lost track.

    ``rms_tolerance``: a candidate is eligible for continuity-based selection
    only if its residual is within this factor of the best candidate's.  This
    stops continuity from selecting a genuinely bad fit just because it happens
    to sit near the previous pose.
    """
    orderings = [(det.img, False)]
    if det.order_ambiguous:
        # 180 deg rotation about the target normal maps grid point k -> N-1-k,
        # so reversing the image points (with obj fixed) is exactly that flip.
        orderings.append((det.img[::-1], True))

    cands = []
    for img, rev in orderings:
        for R, t, rms, npts in _candidates(det.obj, np.ascontiguousarray(img),
                                           K, dist, det.planar, ransac_px):
            cands.append((R, t, rms, npts, rev))
    # A degenerate solve can return a non-finite pose (and hence NaN rms). Drop
    # those here rather than downstream: NaN sorts arbitrarily, and every
    # ``rms <= threshold`` test against a NaN is False, which silently emptied
    # the ``eligible`` list below and crashed min() on real recordings.
    cands = [c for c in cands if np.isfinite(c[2]) and np.isfinite(c[0]).all()
             and np.isfinite(c[1]).all()]
    if not cands:
        return None

    cands.sort(key=lambda c: c[2])
    best_rms = cands[0][2]

    if prev_R is None or len(cands) == 1:
        pick = cands[0]
    else:
        eligible = [c for c in cands
                    if c[2] <= max(best_rms * rms_tolerance, best_rms + 0.5)]
        # cands[0] always satisfies this by construction, but keep the fallback
        # so a future change to the predicate can never resurrect the crash.
        pick = (min(eligible, key=lambda c: rotation_distance_deg(c[0], prev_R))
                if eligible else cands[0])

    second = cands[1] if len(cands) > 1 else None
    R, t, rms, npts, rev = pick
    return PoseSolution(
        R=R, t=t, rms_px=rms, n_points=npts, n_detected=len(det),
        n_candidates=len(cands),
        ambiguity_rms_ratio=float(second[2] / max(best_rms, 1e-9)) if second else float("inf"),
        ambiguity_rot_deg=rotation_distance_deg(cands[0][0], second[0]) if second else 0.0,
        reversed_order=bool(rev), detail=dict(det.detail))


def solve_pose_stereo(det_l: Detection, det_r: Optional[Detection],
                      K_left: np.ndarray, K_right: np.ndarray,
                      dist: np.ndarray, baseline_m: float,
                      prev_R: Optional[np.ndarray] = None,
                      *, ransac_px: float = 3.0,
                      rms_tolerance: float = 2.0) -> Optional[PoseSolution]:
    """Solve ONE ``cam_L_T_target`` against BOTH eyes' observations.

    The single-eye solve wastes half the data: it fits the left image and uses
    the right only as a cross-check.  Here both images constrain one pose, with
    the right camera fixed at ``+baseline_m`` along x in the left frame.

    Requires rectified images with parallel optical axes and a known horizontal
    baseline. Both views constrain target rotation and translation jointly.

    Falls back to the single-eye solve when the right detection is missing, so
    it is safe to call unconditionally.  ``rms_px`` in the result is the
    combined (both-eye) reprojection RMS, so it is comparable across frames but
    NOT directly comparable to a left-only number.
    """
    seed = solve_pose(det_l, K_left, dist, prev_R,
                      ransac_px=ransac_px, rms_tolerance=rms_tolerance)
    if seed is None or det_r is None or len(det_r) < 4:
        return seed

    # Pair the two eyes by POINT IDENTITY, not by order: each eye sees its own
    # subset of tags, so index k means different physical corners in the two
    # images.  ``Detection.ids`` exists precisely for this.
    common = np.intersect1d(det_l.ids, det_r.ids)
    if len(common) < 4:
        return seed
    il = {int(v): i for i, v in enumerate(det_l.ids)}
    ir = {int(v): i for i, v in enumerate(det_r.ids)}
    obj_c = np.stack([det_l.obj[il[int(c)]] for c in common])
    img_l = np.stack([det_l.img[il[int(c)]] for c in common])
    img_r = np.stack([det_r.img[ir[int(c)]] for c in common])

    T_rl = np.eye(4)
    T_rl[0, 3] = -float(baseline_m)          # cam_R_T_cam_L

    def residual(p):
        rv, tv = p[:3].reshape(3, 1), p[3:6].reshape(3, 1)
        pl, _ = cv2.projectPoints(obj_c, rv, tv, K_left, dist)
        M = np.eye(4)
        M[:3, :3], M[:3, 3] = cv2.Rodrigues(rv)[0], tv.ravel()
        Mr = T_rl @ M
        pr, _ = cv2.projectPoints(obj_c, cv2.Rodrigues(Mr[:3, :3])[0],
                                  Mr[:3, 3].reshape(3, 1), K_right, dist)
        return np.concatenate([(pl.reshape(-1, 2) - img_l).ravel(),
                               (pr.reshape(-1, 2) - img_r).ravel()])

    x0 = np.concatenate([cv2.Rodrigues(seed.R)[0].ravel(), seed.t.ravel()])
    try:
        from scipy.optimize import least_squares
        sol = least_squares(residual, x0, method="lm", max_nfev=200)
        x = sol.x
    except Exception:                        # scipy missing / solver failure
        return seed

    r = residual(x).reshape(-1, 2)
    rms = float(np.sqrt(np.mean(np.sum(r * r, axis=1))))
    R = cv2.Rodrigues(x[:3].reshape(3, 1))[0]

    out = PoseSolution(
        R=R, t=x[3:6], rms_px=rms, n_points=2 * len(common),
        n_detected=len(det_l), n_candidates=seed.n_candidates,
        ambiguity_rms_ratio=seed.ambiguity_rms_ratio,
        ambiguity_rot_deg=seed.ambiguity_rot_deg,
        reversed_order=seed.reversed_order, detail=dict(seed.detail))
    out.detail.update(stereo=True, n_common_ids=int(len(common)),
                      seed_rms_px=float(seed.rms_px),
                      rot_change_deg=rotation_distance_deg(seed.R, R))
    return out
