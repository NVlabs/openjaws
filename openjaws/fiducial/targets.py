# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fiducial targets: 2D<->3D correspondence extraction.

Every target reduces to the same thing — a set of image points with known 3D
coordinates in the target frame, **in metres**.  Everything downstream (PnP,
gates, the stereo self-check, the GT writer) is shared, so adding a target means
implementing ``Target.detect`` and nothing else.

Two targets ship:

* :class:`CheckerboardTarget` — a printed board, e.g. 10x7 squares of 20 mm.
  OpenCV detects *inner* corners, so a 10x7 board yields a (9, 6) pattern = 54
  points.  Planar, hence subject to both the PnP mirror ambiguity and a 180 deg
  corner-ordering ambiguity; both are resolved in :mod:`openjaws.fiducial.pnp`.
* :class:`CharucoBoardTarget` — a printed ChArUco board (checkerboard +
  per-square ArUco IDs).  Also planar, so it still carries the mirror
  ambiguity, but each inner corner's identity is fixed by its neighbouring
  markers rather than detector-return order, so unlike the plain checkerboard
  it has **no** corner-ordering ambiguity (``order_ambiguous=False``).
  Detection uses OpenCV's ``cv2.aruco.CharucoBoard``/``CharucoDetector`` API.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class Detection:
    """One frame's 2D<->3D correspondences.

    ``obj`` is in the **target frame, in metres**.  ``ids`` identifies each point
    so left/right detections can be intersected for the stereo self-check.
    ``planar`` drives the PnP solver choice and whether the mirror ambiguity has
    to be considered.
    """
    obj: np.ndarray      # (N,3) float64, target frame, METRES
    img: np.ndarray      # (N,2) float64, pixels
    ids: np.ndarray      # (N,)  int64, stable point identity
    planar: bool
    hull: np.ndarray     # (H,2) float32, convex hull of img (for masking)
    detail: dict         # target-specific diagnostics
    # True when the detector's point ORDER is ambiguous under a 180 deg rotation
    # of the target about its normal (checkerboards: OpenCV can return either
    # ordering, and both reproject perfectly).  Resolved by temporal continuity.
    order_ambiguous: bool = False

    def __len__(self) -> int:
        return len(self.obj)


class Target:
    """Interface: an image in, correspondences out."""

    name: str = "target"

    def detect(self, gray: np.ndarray) -> Optional[Detection]:
        raise NotImplementedError

    def describe(self) -> dict:
        """Provenance for the gt_fiducial.json sidecar."""
        return {"name": self.name}

    def mask_points(self) -> np.ndarray:
        """(M,3) model points, target frame (metres), whose 2D convex hull covers
        the whole physical target.

        Used to build the SLAM-input mask (specs/slam_fiducial.md). Deliberately
        derived from the MODEL rather than from the detection, so the mask covers
        the target even in frames/eyes where detection failed -- otherwise the
        backends would get a free look at the fiducial exactly on the frames the
        detector found hardest."""
        raise NotImplementedError


def _hull(img: np.ndarray) -> np.ndarray:
    pts = img.astype(np.float32).reshape(-1, 1, 2)
    return cv2.convexHull(pts).reshape(-1, 2)


# --------------------------------------------------------------------------- #
# Checkerboard
# --------------------------------------------------------------------------- #

class CheckerboardTarget(Target):
    """Printed checkerboard, specified in SQUARES (matches make_checkerboard.py).

    ``squares`` is (cols, rows) of squares; OpenCV finds the (cols-1, rows-1)
    inner corners.  ``square_m`` must be the **measured** printed square, not the
    nominal one — a printer that rescales by 0.5% puts a 0.5% scale error on the
    entire ground truth (see specs/slam_fiducial.md).
    """

    name = "checkerboard"

    def __init__(self, squares: tuple[int, int] = (10, 7), square_m: float = 0.020):
        self.squares = (int(squares[0]), int(squares[1]))
        self.pattern = (self.squares[0] - 1, self.squares[1] - 1)
        self.square_m = float(square_m)

        nx, ny = self.pattern
        grid = np.zeros((nx * ny, 3), np.float64)
        grid[:, :2] = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2)
        self._obj = grid * self.square_m
        self._ids = np.arange(nx * ny, dtype=np.int64)

    def detect(self, gray: np.ndarray) -> Optional[Detection]:
        flags = (cv2.CALIB_CB_NORMALIZE_IMAGE
                 | cv2.CALIB_CB_EXHAUSTIVE
                 | cv2.CALIB_CB_ACCURACY)
        ok, corners = cv2.findChessboardCornersSB(gray, self.pattern, flags=flags)
        method = "SB"
        if not ok:
            ok, corners = cv2.findChessboardCorners(
                gray, self.pattern,
                flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
            if ok:
                crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
                corners = cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), crit)
                method = "classic+subpix"
        if not ok or corners is None:
            return None

        img = corners.reshape(-1, 2).astype(np.float64)
        return Detection(obj=self._obj.copy(), img=img, ids=self._ids.copy(),
                         planar=True, hull=_hull(img), detail={"method": method},
                         order_ambiguous=True)

    def mask_points(self) -> np.ndarray:
        # Inner-corner grid padded by one square, i.e. the printed board area.
        o = self._obj
        lo, hi = o[:, :2].min(axis=0) - self.square_m, o[:, :2].max(axis=0) + self.square_m
        return np.array([[lo[0], lo[1], 0.0], [hi[0], lo[1], 0.0],
                         [hi[0], hi[1], 0.0], [lo[0], hi[1], 0.0]], np.float64)

    def describe(self) -> dict:
        return {"name": self.name, "squares": list(self.squares),
                "inner_corners": list(self.pattern), "square_m": self.square_m,
                "n_points": int(len(self._obj))}


# --------------------------------------------------------------------------- #
# ChArUco board
# --------------------------------------------------------------------------- #

_ARUCO_DICT_MAP = {
    "4x4_50": cv2.aruco.DICT_4X4_50, "4x4_100": cv2.aruco.DICT_4X4_100,
    "4x4_250": cv2.aruco.DICT_4X4_250, "4x4_1000": cv2.aruco.DICT_4X4_1000,
    "5x5_50": cv2.aruco.DICT_5X5_50, "5x5_100": cv2.aruco.DICT_5X5_100,
    "5x5_250": cv2.aruco.DICT_5X5_250, "5x5_1000": cv2.aruco.DICT_5X5_1000,
    "6x6_50": cv2.aruco.DICT_6X6_50, "6x6_100": cv2.aruco.DICT_6X6_100,
    "6x6_250": cv2.aruco.DICT_6X6_250, "6x6_1000": cv2.aruco.DICT_6X6_1000,
    "apriltag_36h11": cv2.aruco.DICT_APRILTAG_36h11,
}

# A frame must yield at least this many interpolated chessboard corners to be
# usable for PnP (IPPE degrades badly on a near-degenerate handful of points).
_MIN_CHARUCO_CORNERS = 6


class CharucoBoardTarget(Target):
    """Printed ChArUco board: ``squares`` inner-corner checkerboard geometry,
    each corner uniquely identified via the surrounding ArUco markers.

    ``squares`` is (cols, rows) of squares, matching ``CheckerboardTarget``'s
    convention. ``square_m``/``marker_m`` must be the **measured** printed
    sizes (see specs/slam_fiducial.md). Detection uses the OpenCV >= 4.7
    ``cv2.aruco.CharucoBoard`` /
    ``CharucoDetector`` API. Detection and PnP use the shared
    ``Target``/``Detection`` interface.

    Unlike the plain checkerboard, ``interpolateCornersCharuco``/
    ``CharucoDetector`` return each detected inner corner's **absolute** grid
    index (from the surrounding markers' known IDs), not just an ordered list
    -- so ``order_ambiguous`` is False. The planar mirror ambiguity (see specs/slam_fiducial.md) still applies and is handled the same way as the checkerboard,
    via :mod:`openjaws.fiducial.pnp`.
    """

    name = "charuco"

    def __init__(self, squares: tuple[int, int] = (9, 14), square_m: float = 0.020,
                marker_m: float = 0.015, dict_name: str = "5x5_100"):
        self.squares = (int(squares[0]), int(squares[1]))
        self.square_m = float(square_m)
        self.marker_m = float(marker_m)
        self.dict_name = dict_name
        if dict_name not in _ARUCO_DICT_MAP:
            raise ValueError(f"unknown dict_name {dict_name!r}, "
                             f"known: {sorted(_ARUCO_DICT_MAP)}")
        aruco_dict = cv2.aruco.getPredefinedDictionary(_ARUCO_DICT_MAP[dict_name])
        self.board = cv2.aruco.CharucoBoard(
            self.squares, self.square_m, self.marker_m, aruco_dict)
        self._detector = cv2.aruco.CharucoDetector(self.board)
        # (N,3) ALL inner corners, target frame, metres, indexed by charuco ID.
        self._obj_all = self.board.getChessboardCorners().astype(np.float64)

    def detect(self, gray: np.ndarray) -> Optional[Detection]:
        corners, ids, marker_corners, marker_ids = self._detector.detectBoard(gray)
        if corners is None or ids is None or len(ids) < _MIN_CHARUCO_CORNERS:
            return None

        ids = ids.reshape(-1).astype(np.int64)
        img = corners.reshape(-1, 2).astype(np.float64)
        obj = self._obj_all[ids]
        n_markers = 0 if marker_ids is None else len(marker_ids)
        return Detection(obj=obj, img=img, ids=ids, planar=True, hull=_hull(img),
                         detail={"n_markers": n_markers, "n_corners": len(ids)},
                         order_ambiguous=False)

    def mask_points(self) -> np.ndarray:
        # Board-plane bounding box, padded by one square, matching
        # CheckerboardTarget.mask_points.
        o = self._obj_all
        lo = o[:, :2].min(axis=0) - self.square_m
        hi = o[:, :2].max(axis=0) + self.square_m
        return np.array([[lo[0], lo[1], 0.0], [hi[0], lo[1], 0.0],
                         [hi[0], hi[1], 0.0], [lo[0], hi[1], 0.0]], np.float64)

    def describe(self) -> dict:
        return {"name": self.name, "squares": list(self.squares),
                "square_m": self.square_m, "marker_m": self.marker_m,
                "dict": self.dict_name, "n_corners": int(len(self._obj_all))}


# --------------------------------------------------------------------------- #
# Target construction
# --------------------------------------------------------------------------- #


def make_target(kind: str, *, squares=(10, 7), square_m=0.020,
                marker_m: float = 0.015, charuco_dict: str = "5x5_100") -> Target:
    if kind == "checkerboard":
        return CheckerboardTarget(squares=squares, square_m=square_m)
    if kind == "charuco":
        return CharucoBoardTarget(squares=squares, square_m=square_m,
                                  marker_m=marker_m, dict_name=charuco_dict)
    raise ValueError(f"unknown target kind: {kind}")
