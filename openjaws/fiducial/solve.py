# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-frame target detection and PnP with temporal continuity."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from openjaws.fiducial.pnp import rotation_distance_deg, solve_pose
from openjaws.fiducial.targets import Detection, Target


def _solve_frame(det: Optional[Detection], i: int, state: dict, K: np.ndarray,
                 dist: np.ndarray, *, fps: float, min_points: int, max_rms_px: float,
                 ransac_px: float, max_vel_m_s: float, max_vel_deg_s: float,
                 seed_R: Optional[np.ndarray] = None) -> dict:
    """One frame's detect->solve->gate, against a mutable per-stream ``state``
    (``prev_R``/``prev_T``/``prev_i``, all ``None`` initially). Mutates
    ``state`` in place on acceptance -- callers run this once per frame per
    independent stream, each with its OWN ``state`` dict.
    """
    rec = {"i": i, "sol": None, "reason": ""}
    if det is None:
        rec["reason"] = "no-detection"
        return rec
    if len(det) < min_points:
        rec["reason"] = f"too-few-points({len(det)})"
        return rec

    ref_R = seed_R if seed_R is not None else state["prev_R"]
    sol = solve_pose(det, K, dist, prev_R=ref_R, ransac_px=ransac_px)
    if sol is None:
        rec["reason"] = "pnp-failed"
        return rec
    rec["det"] = det

    if sol.rms_px > max_rms_px:
        rec["sol"], rec["reason"] = sol, f"rms({sol.rms_px:.2f}px)"
        return rec

    T = sol.world_T_cam()
    if state["prev_T"] is not None:
        dt = max((i - state["prev_i"]) / max(fps, 1e-6), 1e-3)
        dp = float(np.linalg.norm(T[:3, 3] - state["prev_T"][:3, 3])) / dt
        dr = rotation_distance_deg(T[:3, :3], state["prev_T"][:3, :3]) / dt
        if dp > max_vel_m_s or dr > max_vel_deg_s:
            rec["sol"] = sol
            rec["reason"] = f"jump({dp:.2f}m/s,{dr:.0f}deg/s)"
            return rec

    rec["sol"], rec["T"], rec["ok"] = sol, T, True
    state["prev_R"], state["prev_T"], state["prev_i"] = sol.R, T, i
    return rec


def solve_stream(frames: list[Path], target: Target, K: np.ndarray, dist: np.ndarray,
                 *, fps: float, label: str = "",
                 min_points: int = 8, max_rms_px: float = 1.5, ransac_px: float = 3.0,
                 max_vel_m_s: float = 2.0, max_vel_deg_s: float = 360.0,
                 progress: int = 0, seed_R: Optional[dict] = None) -> list[dict]:
    """Detect + solve over a list of image paths. Returns per-frame records.

    ``seed_R``: optional per-frame rotation used to disambiguate INSTEAD of this
    stream's own history.  Needed for the right eye: the mirror/ordering
    ambiguities are resolved by continuity, and two streams resolved
    independently can settle on OPPOSITE global conventions -- which shows up as
    a 180 deg left->right rotation and a nonsense baseline.  Seeding the right
    eye from the (near-identical) left rotation pins both to one convention.
    """
    out = []
    state = {"prev_R": None, "prev_T": None, "prev_i": None}
    for i, path in enumerate(frames):
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            out.append({"i": i, "sol": None, "reason": "unreadable"})
            continue
        det = target.detect(img)
        ref_R = seed_R.get(i) if seed_R is not None else None
        rec = _solve_frame(det, i, state, K, dist, fps=fps, min_points=min_points,
                           max_rms_px=max_rms_px, ransac_px=ransac_px,
                           max_vel_m_s=max_vel_m_s, max_vel_deg_s=max_vel_deg_s,
                           seed_R=ref_R)
        out.append(rec)
        if progress and rec.get("sol") is not None and (i % progress == 0):
            print(f"  [{label}] {i}/{len(frames)}  rms={rec['sol'].rms_px:.2f}px  "
                  f"n={rec['sol'].n_points}", flush=True)
    return out
