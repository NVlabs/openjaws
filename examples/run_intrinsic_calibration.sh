#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

#
# run_intrinsic_calibration.sh — live stereo intrinsic calibration with the
# per-eye frame-coverage heatmap.
#
# Opens the USB stereo camera, detects the checkerboard, and shows a live
# preview with a COVERAGE GRID over each eye: red cells = the board has never
# reached there, green = covered, yellow = where the board is right now. The
# goal is to turn BOTH grids fully green — deliberately push the board into the
# edges and corners, which is exactly what constrains fisheye distortion.
# Writes a timestamped calibration_intrinsics_<type>_<ts>.json (+ QA video).
#
# Keys in the preview: SPACE accept (both eyes green) · u undo · c calibrate now
#                      · q quit without solving. Auto-solves at NUM_VIEWS.
#
# Usage:
#   examples/run_intrinsic_calibration.sh [SQUARE_MM] [NUM_VIEWS] [-- EXTRA ARGS]
#
#   SQUARE_MM   measured checkerboard square size in mm (default: 20)
#               -> MEASURE a square with calipers and pass the true value.
#   NUM_VIEWS   target accepted views before auto-solving (default: 35)
#   EXTRA ARGS  passed through to calibrate_intrinsics.py (after `--`), e.g.
#               --coverage-grid 8x5 · --usb-device 0 · --usb-size 2560x720
#
#   Env overrides:
#     CAMERA_TYPE  usb-fisheye-stereo (default) | usb-standard-stereo |
#                  zedmini-standard-stereo
#     CAMERA       usb1 (default) | usb2
#     BOARD        board size in SQUARES (default: 10x7 -> 9x6 inner corners)
#     OUT_DIR      where accepted pairs are saved
#                  (default: calibration/intrinsic_session_<ts>)
#
# Examples:
#   # fisheye, measured 19.8 mm squares, 35 views
#   examples/run_intrinsic_calibration.sh 19.8
#   # finer coverage grid + explicit device
#   examples/run_intrinsic_calibration.sh 20 40 -- --coverage-grid 8x5 --usb-device 0
#
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

SQUARE_MM="${1:-20}"
NUM_VIEWS="${2:-35}"
# Drop the two consumed positional args; anything after an optional `--` is
# passed straight through to the python script.
shift "$(( $# > 2 ? 2 : $# ))" || true
[[ "${1:-}" == "--" ]] && shift || true

CAMERA_TYPE="${CAMERA_TYPE:-usb-fisheye-stereo}"
CAMERA="${CAMERA:-usb1}"
BOARD="${BOARD:-10x7}"
TS="$(date +%Y%m%d-%H%M%S)"
OUT_DIR="${OUT_DIR:-calibration/intrinsic_session_${TS}}"

echo "[calib] repo        : $REPO"
echo "[calib] camera-type : $CAMERA_TYPE  ($CAMERA)"
echo "[calib] board       : $BOARD squares @ ${SQUARE_MM} mm"
echo "[calib] target views: $NUM_VIEWS"
echo "[calib] out-dir     : $OUT_DIR"
echo "[calib] fill BOTH coverage grids (edges + corners) before solving."

exec uv run --extra calib python scripts/calibrate_intrinsics.py capture \
    --camera-type "$CAMERA_TYPE" --camera "$CAMERA" \
    --board-squares "$BOARD" --square-mm "$SQUARE_MM" \
    --out-dir "$OUT_DIR" --num-views "$NUM_VIEWS" \
    "$@"
