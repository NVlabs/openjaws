#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Rectify handheld recordings and run stereo cuVSLAM without requiring fiducial GT.
# Usage: scripts/run_slam_poses.sh <raw_recording> [...]
# Or: DATASET=<session_dir> scripts/run_slam_poses.sh
# OPENJAWS_PYTHON selects the preprocessing interpreter (default python3).
# CUVSLAM_PYTHON selects the separately installed cuVSLAM interpreter.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
PY="${OPENJAWS_PYTHON:-python3}"
RECS=("$@")
if [[ ${#RECS[@]} -eq 0 ]]; then
  : "${DATASET:?Pass recording directories or set DATASET to a capture session}"
  for d in "$DATASET"/*/; do
    [[ -f "$d/calib.json" && "$d" != *_rect*/ && "$d" != *_results/ ]] && RECS+=("${d%/}")
  done
fi
[[ ${#RECS[@]} -gt 0 ]] || { echo "No raw recordings found" >&2; exit 1; }
EXTRA=()
[[ "${LOOP:-1}" == "1" ]] && EXTRA+=(--cuvslam-slam)
for RAW in "${RECS[@]}"; do
  R="${RAW}${OUT_SUFFIX:-_rect}"
  if [[ ! -f "$R/calib.json" ]]; then
    "$PY" scripts/rectify_slam_recording.py --recording "$RAW" --out "$R"
  fi
  SRC="$R"
  if [[ -n "${MASK_DIR:-}" ]]; then
    SRC="${R}_masked"
    if [[ ! -f "$SRC/calib.json" ]]; then
      "$PY" scripts/make_masked_recording.py --recording "$R" \
          --mask-dir "$MASK_DIR" --allow-missing-fiducial-mask --out "$SRC"
    fi
  fi
  "$PY" -m slam.run "$SRC" "${EXTRA[@]}"
  if [[ "${NO_CHECK:-0}" != "1" ]]; then
    FPS=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["fps"])' "$SRC/calib.json")
    "$PY" scripts/check_slam_jumps.py "$SRC/slam/cuvslam/poses.npz" --fps "$FPS" --max-speed "${MAX_SPEED:-3.0}"
  fi
done
