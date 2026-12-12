#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

#
# run_charuco_calibration.sh — live stereo intrinsic + extrinsic calibration
# against a ChArUco board (markers D / E), with the per-eye coverage heatmap.
#
# Use ChArUco for partial board views and identified stereo correspondences:
#
#   * PARTIAL views. A checkerboard view is accepted only when EVERY inner corner
#     is found, so any view where the board runs off the edge is discarded — and
#     those are exactly the views that constrain fisheye distortion and the
#     principal point. ChArUco corners carry absolute IDs from the surrounding
#     ArUco markers, so you can deliberately push the board into the frame corners
#     and still use the view.
#   * A stronger STEREO extrinsic. Corner IDs give an exact left<->right
#     correspondence even when the eyes see different, partly-overlapping subsets.
#     A checkerboard needs the whole board in BOTH eyes at once, which on a ~60 mm
#     baseline with wide FOV is what limits how many stereo views a session yields.
#
# STAND CLOSE. A 5x5 ArUco marker needs roughly 25 px across to decode. At this
# rig's fx ~ 587 that is:
#
#     marker D (14x9 squares, 20 mm square, 15 mm marker) -> within ~35 cm
#     marker E (12x9 squares, 15 mm square, 11 mm marker) -> within ~26 cm
#
# Keep printed markers large enough in the image for reliable decoding.
#
# The preview prints a live per-eye corner count. Low or flickering = too far.
#
# NOTHING IS OVERWRITTEN: the output path is timestamped, and no code in the repo
# reads a fixed calibration file — existing recordings resolve intrinsics through
# their own frames_index.json, so a new calibration is invisible until you
# deliberately re-rectify against it.
#
# Keys in the preview: SPACE accept (both eyes detected) · u undo · c calibrate now
#                      · q quit without solving. Auto-solves at NUM_VIEWS.
#
# Usage:
#   examples/run_charuco_calibration.sh [MARKER] [NUM_VIEWS] [-- EXTRA ARGS]
#
#   MARKER      charuco board from the fiducial registry: D (default) or E.
#               Geometry, ArUco dict and the (squaresX, squaresY) ORIENTATION all
#               come from fiducial_models/<marker>/config.json, and must match the
#               printed board — a transposed board can detect markers but yield zero
#               charuco corners, silently.
#   NUM_VIEWS   target accepted views before auto-solving (default: 25)
#   EXTRA ARGS  passed through to calibrate_intrinsics.py (after `--`), e.g.
#               --coverage-grid 8x5 · --usb-device 0 · --usb-size 3200x1200
#
#   Env overrides:
#     CAMERA_TYPE  usb-fisheye-stereo (default) | usb-standard-stereo
#     CAMERA       usb1 (default) | usb2
#     USB_SIZE     side-by-side capture size (default: 3200x1200 = 2x 1600x1200).
#                  Must match the recording resolution.
#     OUT_DIR      where accepted pairs + JSON are saved
#                  (default: calibration/charuco_<MARKER>_<ts>)
#
# Examples:
#   examples/run_charuco_calibration.sh              # marker D, 25 views
#   examples/run_charuco_calibration.sh E 30         # marker E, 30 views
#   examples/run_charuco_calibration.sh D 25 -- --coverage-grid 8x5
#
# Re-solve offline from the saved PNGs (never needs the camera):
#   uv run --extra calib python scripts/calibrate_intrinsics.py calibrate \
#       --frames-dir calibration/charuco_D_<ts> \
#       --camera-type usb-fisheye-stereo --board charuco --marker D
#
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

MARKER="${1:-D}"
NUM_VIEWS="${2:-25}"
# Drop the consumed positional args; anything after an optional `--` passes
# straight through to the python script.
shift "$(( $# > 2 ? 2 : $# ))" || true
[[ "${1:-}" == "--" ]] && shift || true

CAMERA_TYPE="${CAMERA_TYPE:-usb-fisheye-stereo}"
CAMERA="${CAMERA:-usb1}"
USB_SIZE="${USB_SIZE:-3200x1200}"
TS="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-calibration/charuco_${MARKER}_${TS}}"

if [[ "$MARKER" == "D" ]]; then REACH="~35 cm"; else REACH="~26 cm"; fi

echo "[charuco] repo        : $REPO"
echo "[charuco] camera-type : $CAMERA_TYPE  ($CAMERA @ $USB_SIZE)"
echo "[charuco] board       : marker $MARKER (geometry + dict from the registry)"
echo "[charuco] target views: $NUM_VIEWS"
echo "[charuco] out-dir     : $OUT_DIR   (timestamped — overwrites nothing)"
echo "[charuco] STAND WITHIN $REACH, or the ArUco markers stop decoding."
echo "[charuco] fill BOTH coverage grids — with charuco you CAN let the board"
echo "[charuco] run off the edge, so reach the corners."

exec uv run --extra calib python scripts/calibrate_intrinsics.py capture \
    --camera-type "$CAMERA_TYPE" --camera "$CAMERA" \
    --usb-size "$USB_SIZE" \
    --board charuco --marker "$MARKER" \
    --out-dir "$OUT_DIR" --num-views "$NUM_VIEWS" \
    "$@"
