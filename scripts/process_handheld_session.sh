#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Unzip a handheld capture session, recover poses with cuVSLAM, and segment it.
#
#   scripts/process_handheld_session.sh <session.zip> <dataset_dir> [PAR]
#
# Chains the three unattended stages so a session can be handed over and left:
#
#   1. unzip           (skipped if <dataset_dir> already holds the takes)
#   2. rectify + cuVSLAM per take, PAR at a time   (run_slam_poses_parallel.sh)
#   3. segment at pose jumps                       (segment_demos_on_jumps.py)
#
# Then review in viser and approve:
#   PYTHONPATH=$PWD .venv/bin/python \
#       scripts/view_demo_segments_viser.py --dataset <dataset_dir>
#
# approval pass, and reads <dataset_dir>/_approvals.json.
#
# Env: THRESHOLD (0.02 m), MIN_FRAMES (32), PAR (default 5).
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

ZIP="${1:?usage: process_handheld_session.sh <zip> <dataset_dir> [PAR]}"
DS="${2:?usage: process_handheld_session.sh <zip> <dataset_dir> [PAR]}"
PAR="${3:-${PAR:-5}}"
THRESHOLD="${THRESHOLD:-0.02}"
MIN_FRAMES="${MIN_FRAMES:-32}"

banner() { echo; echo "=============== $* ==============="; date '+%F %T'; }

n_takes() { find "$DS" -mindepth 1 -maxdepth 1 -type d ! -name '_*' \
              ! -name '*_rect*' -exec test -f '{}/calib.json' \; -print 2>/dev/null | wc -l; }

banner "1/3 unzip $(basename "$ZIP")"
if [[ "$(n_takes)" -gt 0 ]]; then
  echo "SKIP: $DS already holds $(n_takes) take(s)"
else
  mkdir -p "$DS"
  # The archive has one top-level folder; extract into a staging dir and lift the
  # takes out, so DS holds take directories directly whatever the zip is named.
  STAGE="$DS/_unzip"
  mkdir -p "$STAGE"
  unzip -q -o "$ZIP" -x '__MACOSX/*' -d "$STAGE" || { echo "unzip FAILED" >&2; exit 1; }
  find "$STAGE" -name '.DS_Store' -delete 2>/dev/null
  # move any directory containing a calib.json up to DS
  while IFS= read -r d; do
    mv "$d" "$DS/" 2>/dev/null
  done < <(find "$STAGE" -mindepth 1 -maxdepth 3 -type d \
             -exec test -f '{}/calib.json' \; -print)
  rm -rf "$STAGE"
  echo "extracted $(n_takes) take(s)"
fi
[[ "$(n_takes)" -gt 0 ]] || { echo "ERROR: no takes in $DS" >&2; exit 1; }
df -h "$DS" | tail -1

banner "2/3 rectify + cuVSLAM ($(n_takes) takes, $PAR at a time)"
DATASET="$DS" PAR="$PAR" scripts/run_slam_poses_parallel.sh

banner "3/3 segment at pose jumps (threshold ${THRESHOLD} m, min ${MIN_FRAMES})"
"${OPENJAWS_PYTHON:-python3}" scripts/segment_demos_on_jumps.py \
    --dataset "$DS" --threshold "$THRESHOLD" --min-frames "$MIN_FRAMES"

banner "DONE — $(basename "$DS")"
echo "poses:    $(ls "$DS"/*_rect/slam/cuvslam/poses.npz 2>/dev/null | wc -l) / $(n_takes) takes"
df -h "$DS" | tail -1
echo "review:   scripts/view_demo_segments_viser.py --dataset $DS"
echo "SESSION PROCESSING COMPLETE"
