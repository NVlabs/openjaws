#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Evaluate stereo cuVSLAM against fiducial GT, with GT targets masked out.
# DATASET=<raw_session> [DATASET_RESULTS=<results_root>] scripts/run_handheld_slam_pipeline.sh
# OPENJAWS_PYTHON: preprocessing/report interpreter; SAM_PYTHON: optional SAM2 runtime.
# CUVSLAM_PYTHON: separately installed cuVSLAM runtime. No runtime is bundled.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
: "${DATASET:?Set DATASET to a raw capture session}"
RESULTS="${DATASET_RESULTS:-${DATASET}_results}"
PY="${OPENJAWS_PYTHON:-python3}"
SAM="${SAM_PYTHON:-$PY}"
PROMPTS="${PROMPTS_RECT:-config/gripper_mask_prompts/handheld_umi_gripper}"
if [[ "${GRIPPER_MASK:-1}" == "1" ]]; then
  for FILE in "$PROMPTS/gripper_mask/prompts.json" "$PROMPTS/calib.json"; do
    [[ -f "$FILE" ]] || {
      echo "Missing user-generated mask prompts/calibration: $FILE" >&2
      echo "Set PROMPTS_RECT to your annotated rectified recording, or GRIPPER_MASK=0. See config/README.md." >&2
      exit 2
    }
  done
fi
mkdir -p "$RESULTS"
SCORED=()
FAILED=0
process_one() {
  local RAW="$1" NAME RES R
  NAME=$(basename "$RAW")
  RES="$RESULTS/${NAME}_results"
  R="$RES/${NAME}_rect"
  mkdir -p "$RES" || return
  if [[ ! -f "$R/calib.json" ]]; then
    "$PY" scripts/rectify_slam_recording.py --recording "$RAW" --out "$R" || return
  fi
  if [[ ! -f "$R/gt_fiducial.npz" ]]; then
    "$PY" scripts/fiducial_gt.py --recording "$R" --marker "${MARKER:-A}" \
        --write-masks --stereo-check --max-stereo-rot-deg "${STEREO_ROT_GATE:-6.0}" || return
  fi
  local MASK_ARGS=()
  if [[ "${GRIPPER_MASK:-1}" == "1" ]]; then
    if [[ ! -d "$R/gripper_mask/mask/right" ]]; then
      "$SAM" scripts/gripper_mask_from_prompts.py --recording "$R" \
          --prompts "$PROMPTS/gripper_mask/prompts.json" --prompts-rect "$PROMPTS" \
          --out "$R/gripper_mask" || return
    fi
    MASK_ARGS=(--mask-dir "$R/gripper_mask")
  fi
  if [[ ! -f "${R}_masked/calib.json" ]]; then
    "$PY" scripts/make_masked_recording.py --recording "$R" "${MASK_ARGS[@]}" \
        --fiducial-mask-dir "$R/fiducial_mask" --out "${R}_masked" || return
  fi
  "$PY" -m slam.run "${R}_masked" --cuvslam-slam || return
  FPS=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["fps"])' "${R}_masked/calib.json") || return
  "$PY" scripts/check_slam_jumps.py "${R}_masked/slam/cuvslam/poses.npz" --fps "$FPS" || return
  SCORED+=("${R}_masked")
}
for RAW in "$DATASET"/*/; do
  [[ -f "$RAW/calib.json" && "$RAW" != *_rect*/ && "$RAW" != *_results/ ]] || continue
  [[ "$(basename "$RAW")" == *_map_* ]] && continue
  if ! process_one "${RAW%/}"; then
    echo "Failed: $RAW" >&2
    FAILED=$((FAILED + 1))
  fi
done
if [[ ${#SCORED[@]} -gt 0 ]]; then
  "$PY" -m slam.eval.tum_report --recordings "${SCORED[@]}" --gt-source fiducial \
      --deltas 1 5 10 --out "$RESULTS/metrics_combined"
else
  echo "No evaluation recordings completed" >&2
  exit 1
fi
[[ "$FAILED" -eq 0 ]]
