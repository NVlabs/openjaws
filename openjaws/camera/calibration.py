# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Intrinsic (+ optional stereo extrinsic) camera calibration via OpenCV.

Pure calibration logic — no camera access, no threading, no UI. The interactive
capture front end lives in ``scripts/calibrate_intrinsics.py``.

A planar **checkerboard** (or ChArUco board) is viewed from many poses; for each
view we detect the board corners and pair the 2D image points with the known 3D
board points. ``cv2.calibrateCamera`` then solves for each eye's pinhole
intrinsics (camera matrix ``K`` and lens distortion), and ``cv2.stereoCalibrate``
(intrinsics held fixed) recovers the rigid left↔right transform.

OpenCV convention: ``pattern_size`` is the number of **inner corners** =
``(squares_x - 1, squares_y - 1)``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Board geometry + corner detection
# ---------------------------------------------------------------------------

def make_object_points(pattern_size, square_mm) -> np.ndarray:
    """The flat checkerboard grid in board coordinates (mm), shape ``(N, 3)``.

    ``pattern_size`` is ``(cols, rows)`` inner corners. Z is 0 (planar board).
    """
    cols, rows = pattern_size
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= float(square_mm)
    return objp


def _to_gray(image_rgb, cv2):
    if image_rgb.ndim == 2:
        return image_rgb
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)


def detect_corners(image_rgb, pattern_size, *, legacy: bool = False):
    """Detect checkerboard inner corners; return ``(N, 1, 2)`` float32 sub-pixel
    corners, or ``None`` if the full board was not found.

    Uses the robust ``findChessboardCornersSB`` by default (returns sub-pixel
    corners directly). ``legacy=True`` falls back to ``findChessboardCorners`` +
    ``cornerSubPix`` for the iterative corner detector.
    """
    import cv2
    gray = _to_gray(image_rgb, cv2)
    if not legacy and hasattr(cv2, "findChessboardCornersSB"):
        flags = (cv2.CALIB_CB_NORMALIZE_IMAGE
                 + cv2.CALIB_CB_EXHAUSTIVE
                 + cv2.CALIB_CB_ACCURACY)
        ok, corners = cv2.findChessboardCornersSB(gray, pattern_size, flags)
        if ok:
            return corners.astype(np.float32)
        return None
    # Iterative corner detector.
    flags = (cv2.CALIB_CB_ADAPTIVE_THRESH
             + cv2.CALIB_CB_NORMALIZE_IMAGE
             + cv2.CALIB_CB_FAST_CHECK)
    ok, corners = cv2.findChessboardCorners(gray, pattern_size, flags)
    if not ok:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return corners.astype(np.float32)


# ---------------------------------------------------------------------------
# ChArUco board
# ---------------------------------------------------------------------------
#
# Why ChArUco rather than a plain checkerboard, for THIS rig:
#
#   * A checkerboard is accepted only when EVERY inner corner is found, so views
#     where the board runs off the edge are thrown away entirely. Those are
#     exactly the views that constrain distortion and the principal point, which
#     is why edge coverage is usually the weakest part of a fisheye calibration.
#     ChArUco corners carry absolute IDs from the surrounding ArUco markers, so a
#     PARTIAL view is still usable -- the board can be pushed into the corners.
#   * For the STEREO extrinsic it is stronger still: corner IDs give an exact
#     left<->right correspondence even when the two eyes see different, partly
#     overlapping subsets of the board. A checkerboard needs the whole board in
#     BOTH eyes simultaneously, which on a 60 mm baseline with wide FOV is the
#     binding constraint on how many stereo views a session yields.
#
# The board geometry itself is NOT redefined here: it comes from
# openjaws.fiducial.targets.CharucoBoardTarget via the marker registry, so the
# curated per-marker configs (which encode the VERIFIED (squaresX, squaresY)
# transposition and the verified 5x5 dict -- a transposed board silently detects
# zero corners) remain the single source of truth.


def charuco_target(marker: str | None = None, *, squares=None, square_mm=None,
                   marker_mm=None, dict_name: str = "5x5_100"):
    """Build a ``CharucoBoardTarget`` from a registry ``marker`` label (D, E, ...)
    or from explicit geometry. Returns the target; ``target.square_m`` etc. are
    in METRES (the fiducial module's convention)."""
    from openjaws.fiducial.targets import CharucoBoardTarget
    if marker is not None:
        from openjaws.fiducial.registry import make_marker_target
        target = make_marker_target(marker)
        if not isinstance(target, CharucoBoardTarget):
            raise ValueError(
                f"marker {marker!r} is a {target.name!r} target, not a ChArUco board")
        return target
    if squares is None or square_mm is None or marker_mm is None:
        raise ValueError("give --marker, or all of squares/square_mm/marker_mm")
    return CharucoBoardTarget(squares=tuple(squares), square_m=square_mm / 1000.0,
                              marker_m=marker_mm / 1000.0, dict_name=dict_name)


def detect_charuco(image_rgb, target, *, min_corners: int = 6):
    """Detect ChArUco inner corners.

    Returns ``(corners, ids)`` with corners ``(N, 1, 2)`` float32 and ids
    ``(N,)`` int64 -- the ABSOLUTE inner-corner index on the board -- or ``None``
    if fewer than ``min_corners`` were found.

    Unlike :func:`detect_corners` this does NOT require the whole board: that is
    the entire point of using it."""
    import cv2
    gray = _to_gray(image_rgb, cv2)
    corners, ids, _mc, _mi = target._detector.detectBoard(gray)
    if corners is None or ids is None or len(ids) < min_corners:
        return None
    return (np.asarray(corners, np.float32).reshape(-1, 1, 2),
            np.asarray(ids, np.int64).reshape(-1))


def charuco_object_points(target, ids) -> np.ndarray:
    """3D positions (MM) of the given ChArUco corner IDs, shape ``(N, 3)``.

    The board object is metric in metres; the rest of this module works in mm
    (``square_mm``), and the unit only affects the metric scale of the poses and
    the stereo baseline -- never the intrinsics."""
    obj_m = np.asarray(target._obj_all, np.float64)
    return (obj_m[np.asarray(ids, np.int64)] * 1000.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass
class CalibrationResult:
    """Per-eye intrinsic calibration result."""
    K: np.ndarray            # (3, 3) camera matrix
    dist: np.ndarray         # (1, k) distortion coefficients
    image_size: tuple        # (width, height)
    rms_px: float            # RMS reprojection error, pixels
    n_views: int             # number of views used
    model: str = "pinhole"   # "pinhole" (Brown-Conrady) or "fisheye" (KB)
    # Per-view data kept for diagnostics (reprojection video); not serialized.
    # All three lists are aligned and ordered by ``view_indices``.
    image_points: list = field(default_factory=list, repr=False)  # (N,1,2) each
    rvecs: list = field(default_factory=list, repr=False)         # Rodrigues
    tvecs: list = field(default_factory=list, repr=False)         # (3,1) mm
    view_indices: list = field(default_factory=list, repr=False)  # source idx

    @property
    def fx(self) -> float: return float(self.K[0, 0])
    @property
    def fy(self) -> float: return float(self.K[1, 1])
    @property
    def cx(self) -> float: return float(self.K[0, 2])
    @property
    def cy(self) -> float: return float(self.K[1, 2])

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy,
            "K": self.K.tolist(),
            "dist": np.asarray(self.dist).reshape(-1).tolist(),
            "rms_px": float(self.rms_px),
            "n_views": int(self.n_views),
        }


@dataclass
class StereoResult:
    """Stereo extrinsics (left -> right rigid transform)."""
    R: np.ndarray            # (3, 3) rotation, left -> right
    T: np.ndarray            # (3, 1) translation (mm), left -> right
    rms_px: float
    n_views: int

    @property
    def baseline_mm(self) -> float:
        return float(np.linalg.norm(self.T))

    def to_dict(self) -> dict:
        return {
            "R": self.R.tolist(),
            "T": np.asarray(self.T).reshape(-1).tolist(),
            "baseline_mm": self.baseline_mm,
            "rms_px": float(self.rms_px),
            "n_views": int(self.n_views),
        }


# ---------------------------------------------------------------------------
# Solving
# ---------------------------------------------------------------------------

MODELS = ("pinhole", "fisheye")


def _cv_flag(cv2, name):
    """Fisheye calibration flags live under ``cv2.fisheye`` in OpenCV 4 but at
    the top-level ``cv2`` namespace in OpenCV 5; resolve from either."""
    return getattr(cv2.fisheye, name, None) or getattr(cv2, name)


def _fisheye_flags(cv2):
    return (_cv_flag(cv2, "CALIB_RECOMPUTE_EXTRINSIC")
            + _cv_flag(cv2, "CALIB_FIX_SKEW"))


def calibrate_one_eye(image_points, pattern_size, square_mm, image_size,
                      view_indices=None, model="pinhole", *,
                      object_points=None) -> CalibrationResult:
    """Solve intrinsics for one eye.

    ``image_points`` is a list of ``(N, 1, 2)`` detected-corner arrays (one per
    accepted view). ``image_size`` is ``(width, height)``. ``view_indices``
    optionally labels each view with its source index (used to align the
    per-view poses with source frames for reprojection QA images). ``model`` is
    ``"pinhole"`` (Brown-Conrady, ``cv2.calibrateCamera``) or ``"fisheye"``
    (Kannala-Brandt, ``cv2.fisheye.calibrate``, 4 distortion coeffs).
    """
    import cv2
    if len(image_points) < 3:
        raise ValueError(
            f"need at least 3 views to calibrate, got {len(image_points)}")
    # object_points is the CHARUCO path: each view sees a different subset of the
    # board, so the correspondences vary per view. Left None (the default) the
    # behaviour is exactly the checkerboard case -- one fixed grid
    # replicated across views.
    if object_points is None:
        objp = make_object_points(pattern_size, square_mm)
        per_view_obj = [objp.copy() for _ in image_points]
    else:
        if len(object_points) != len(image_points):
            raise ValueError("object_points and image_points must be the same length")
        per_view_obj = [np.asarray(o, np.float32).reshape(-1, 3)
                        for o in object_points]
    if model == "fisheye":
        # Fisheye wants per-view object pts (1, N, 3) and image pts (1, N, 2).
        obj = [o.reshape(1, -1, 3).astype(np.float64) for o in per_view_obj]
        img = [np.asarray(p).reshape(1, -1, 2).astype(np.float64)
               for p in image_points]
        K = np.zeros((3, 3))
        dist = np.zeros((4, 1))
        rvecs = [np.zeros((1, 1, 3), np.float64) for _ in image_points]
        tvecs = [np.zeros((1, 1, 3), np.float64) for _ in image_points]
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                    100, 1e-6)
        try:
            rms, K, dist, rvecs, tvecs = cv2.fisheye.calibrate(
                obj, img, tuple(image_size), K, dist, rvecs, tvecs,
                _fisheye_flags(cv2), criteria)
        except cv2.error as e:
            raise RuntimeError(
                "fisheye calibration failed to initialize "
                f"({str(e).splitlines()[-1].strip()}). This usually means the "
                "board views are too frontal/planar or too similar — recapture "
                "with more out-of-plane tilt (±30–45°) and varied distance, or "
                "use --camera-type usb-standard-stereo if the lens isn't a "
                "wide-angle fisheye.") from None
    elif model == "pinhole":
        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
            per_view_obj, image_points, tuple(image_size), None, None)
    else:
        raise ValueError(f"unknown camera model {model!r}; expected {MODELS}")
    if view_indices is None:
        view_indices = list(range(len(image_points)))
    return CalibrationResult(
        K=np.asarray(K), dist=np.asarray(dist),
        image_size=(int(image_size[0]), int(image_size[1])),
        rms_px=float(rms), n_views=len(image_points), model=model,
        image_points=list(image_points), rvecs=list(rvecs), tvecs=list(tvecs),
        view_indices=list(view_indices))


def reproject(object_points, rvec, tvec, K, dist, model="pinhole") -> np.ndarray:
    """Project board points into the image for one view; returns ``(N, 2)``."""
    import cv2
    if model == "fisheye":
        obj = np.asarray(object_points).reshape(-1, 1, 3).astype(np.float64)
        proj, _ = cv2.fisheye.projectPoints(
            obj, np.asarray(rvec).reshape(3, 1), np.asarray(tvec).reshape(3, 1),
            K, np.asarray(dist).reshape(4, 1))
        return proj.reshape(-1, 2)
    proj, _ = cv2.projectPoints(object_points, rvec, tvec, K, dist)
    return proj.reshape(-1, 2)


def per_corner_error(detected, reprojected) -> np.ndarray:
    """Per-corner reprojection error magnitude (pixels); ``(N,)``."""
    d = np.asarray(detected).reshape(-1, 2)
    r = np.asarray(reprojected).reshape(-1, 2)
    return np.linalg.norm(d - r, axis=1)


# ---------------------------------------------------------------------------
# Undistortion / rectification (single eye)
# ---------------------------------------------------------------------------

def _scale_K(K, calib_size, image_size):
    """Rescale an intrinsic matrix calibrated at ``calib_size`` to the working
    ``image_size`` (same aspect ratio assumed), per the Kenneth Jiang fisheye
    tutorial: ``scaled_K = K * dim/DIM``, with ``K[2,2]`` pinned to 1."""
    K = np.asarray(K, dtype=np.float64).copy()
    if calib_size is None or tuple(calib_size) == tuple(image_size):
        return K
    K *= float(image_size[0]) / float(calib_size[0])
    K[2, 2] = 1.0
    return K


def undistort_maps(K, dist, image_size, model="pinhole", balance=0.0,
                   calib_size=None):
    """Build ``(map1, map2)`` remap tables that undistort one eye.

    ``image_size`` is the ``(width, height)`` of the images you will undistort;
    pass ``calib_size`` if that differs from the size the intrinsics were
    calibrated at (the maps then scale ``K`` accordingly). ``balance`` (fisheye
    0..1) trades field-of-view for edge cropping: 0 keeps only the well-defined
    center, 1 retains every pixel (black borders). Returns maps for
    ``cv2.remap`` plus the ``new_K`` they project into.
    """
    import cv2
    size = (int(image_size[0]), int(image_size[1]))
    K = _scale_K(K, calib_size, size)
    if model == "fisheye":
        D = np.asarray(dist, dtype=np.float64).reshape(4, 1)
        new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, D, size, np.eye(3), balance=float(balance))
        map1, map2 = cv2.fisheye.initUndistortRectifyMap(
            K, D, np.eye(3), new_K, size, cv2.CV_16SC2)
    elif model == "pinhole":
        D = np.asarray(dist, dtype=np.float64).reshape(-1)
        new_K, _roi = cv2.getOptimalNewCameraMatrix(
            K, D, size, float(balance), size)
        map1, map2 = cv2.initUndistortRectifyMap(
            K, D, np.eye(3), new_K, size, cv2.CV_16SC2)
    else:
        raise ValueError(f"unknown camera model {model!r}; expected {MODELS}")
    return map1, map2, new_K


def undistort_image(image, K, dist, model="pinhole", balance=0.0,
                    calib_size=None):
    """Undistort a single image with :func:`undistort_maps`; returns the
    remapped image (same size as the input)."""
    import cv2
    h, w = image.shape[:2]
    map1, map2, _ = undistort_maps(K, dist, (w, h), model=model,
                                   balance=balance, calib_size=calib_size)
    return cv2.remap(image, map1, map2, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)


def view_flatness(object_points, image_points) -> float:
    """How FRONTO-PARALLEL a planar view is, in [0, inf); ~0 = board parallel to
    the sensor. Camera-intrinsics-free.

    Fit the board->image homography and normalise h33=1: for a fronto-parallel
    board the projective row [h31, h32] vanishes, since the mapping degenerates to
    an affine one. cv2.fisheye.calibrate's InitExtrinsics extracts the initial
    rotation from exactly this homography and divides by a vector whose norm goes
    to zero in that case -- the "(-215:Assertion failed) fabs(norm_u1) > 0" crash.

    Returned in pixels-of-perspective across the image, so it is comparable
    between views regardless of board size or distance.
    """
    import cv2
    obj = np.asarray(object_points, np.float64).reshape(-1, 3)[:, :2]
    img = np.asarray(image_points, np.float64).reshape(-1, 2)
    if len(obj) < 4:
        return 0.0
    H, _ = cv2.findHomography(obj, img, method=0)
    if H is None or abs(H[2, 2]) < 1e-12:
        return 0.0
    H = H / H[2, 2]
    scale = float(np.abs(obj - obj.mean(0)).max()) or 1.0
    return float(np.hypot(H[2, 0], H[2, 1]) * scale)


def uniform_charuco_subset(ids_list, min_views: int = 6, min_corners: int = 6):
    """Pick the set of views sharing a COMMON set of ChArUco corner IDs that
    maximises the number of point observations (views x corners).

    ``cv2.fisheye.stereoCalibrate`` requires the same point count in every view
    (verified on OpenCV 5.0.0: variable counts raise "total number of matrix
    elements is not divisible by the new number of rows", for both the (1,N,k)
    and (N,1,k) layouts). ``cv2.stereoCalibrate`` (pinhole) has no such limit, so
    this reduction is only needed on the fisheye path.

    Sweep the common-corner count floor and maximize the product of retained
    views and shared corners, subject to ``min_views``.

    Returns ``(kept_view_indices, common_ids)``.
    """
    if not ids_list:
        return [], np.zeros(0, np.int64)
    order = sorted(range(len(ids_list)), key=lambda i: -len(ids_list[i]))

    def _grow(floor):
        common = np.asarray(ids_list[order[0]], np.int64)
        kept = [order[0]]
        for i in order[1:]:
            cand = np.intersect1d(common, np.asarray(ids_list[i], np.int64))
            if len(cand) >= floor:
                common = cand
                kept.append(i)
        return kept, common

    best = None
    floors = sorted({min_corners, *(len(x) for x in ids_list)})
    for floor in floors:
        kept, common = _grow(floor)
        if len(common) < min_corners:
            continue
        score = len(kept) * len(common)
        if len(kept) >= min_views and (best is None or score > best[0]):
            best = (score, kept, common)
    if best is None:                     # relax: any solvable subset beats none
        for floor in floors:
            kept, common = _grow(floor)
            if len(kept) >= 3 and len(common) >= min_corners:
                score = len(kept) * len(common)
                if best is None or score > best[0]:
                    best = (score, kept, common)
    if best is None:
        return [], np.zeros(0, np.int64)
    return sorted(best[1]), np.sort(best[2])


def calibrate_stereo(left_points, right_points, pattern_size, square_mm,
                     image_size, left: CalibrationResult,
                     right: CalibrationResult, model="pinhole", *,
                     object_points=None) -> StereoResult:
    """Recover the left->right rigid transform from views detected in *both*
    eyes, holding the per-eye intrinsics fixed (``CALIB_FIX_INTRINSIC``).

    ``left_points`` / ``right_points`` are aligned lists (same length, one entry
    per dual-eye view). ``model`` picks the pinhole vs fisheye stereo solver and
    must match the per-eye intrinsics in ``left`` / ``right``.
    """
    import cv2
    if len(left_points) != len(right_points):
        raise ValueError("left/right point lists must be the same length")
    if len(left_points) < 3:
        raise ValueError(
            f"need at least 3 dual-eye views for stereo, got {len(left_points)}")
    # See calibrate_one_eye: None keeps the fixed-grid behaviour.
    # For charuco the caller passes the object points of the corner IDs seen in
    # BOTH eyes, so the left/right lists are already an exact correspondence.
    if object_points is None:
        objp = make_object_points(pattern_size, square_mm)
        per_view_obj = [objp.copy() for _ in left_points]
    else:
        if len(object_points) != len(left_points):
            raise ValueError("object_points and left_points must be the same length")
        per_view_obj = [np.asarray(o, np.float32).reshape(-1, 3)
                        for o in object_points]
    if model == "fisheye":
        obj = [o.reshape(1, -1, 3).astype(np.float64) for o in per_view_obj]
        lp = [np.asarray(p).reshape(1, -1, 2).astype(np.float64)
              for p in left_points]
        rp = [np.asarray(p).reshape(1, -1, 2).astype(np.float64)
              for p in right_points]
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                    100, 1e-6)
        # OpenCV 4 returns 7 values; OpenCV 5 appends (rvecs, tvecs).
        ret = cv2.fisheye.stereoCalibrate(
            obj, lp, rp,
            left.K, np.asarray(left.dist).reshape(4, 1),
            right.K, np.asarray(right.dist).reshape(4, 1), tuple(image_size),
            flags=_cv_flag(cv2, "CALIB_FIX_INTRINSIC"), criteria=criteria)
        rms, _Kl, _dl, _Kr, _dr, R, T = ret[:7]
        return StereoResult(R=np.asarray(R), T=np.asarray(T),
                            rms_px=float(rms), n_views=len(left_points))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-5)
    rms, _Kl, _dl, _Kr, _dr, R, T, _E, _F = cv2.stereoCalibrate(
        per_view_obj, left_points, right_points,
        left.K, left.dist, right.K, right.dist, tuple(image_size),
        criteria=criteria, flags=cv2.CALIB_FIX_INTRINSIC)
    return StereoResult(R=np.asarray(R), T=np.asarray(T),
                        rms_px=float(rms), n_views=len(left_points))


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------

def build_output(camera, pattern_size, square_mm, *, left=None, right=None,
                 stereo=None, model="pinhole", board_extra=None) -> dict:
    """Assemble the JSON-serializable calibration document.

    ``board_extra`` adds keys to the ``board`` block (charuco: board type, marker
    label, dict, marker_mm). The ``pattern_size`` / ``square_mm`` keys
    are included for all board types."""
    out = {
        "camera": camera,
        "model": model,
        "board": {
            "pattern_size": [int(pattern_size[0]), int(pattern_size[1])],
            "square_mm": float(square_mm),
        },
    }
    if board_extra:
        out["board"].update(board_extra)
    if left is not None:
        out["left"] = left.to_dict()
    if right is not None:
        out["right"] = right.to_dict()
    if stereo is not None:
        out["stereo"] = stereo.to_dict()
    return out


def save_calibration(path, doc: dict) -> None:
    """Write the calibration document as pretty JSON."""
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(doc, f, indent=2)


def load_calibration(path) -> dict:
    import json
    with open(path) as f:
        return json.load(f)
