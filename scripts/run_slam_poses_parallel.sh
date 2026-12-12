#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Process every raw take in DATASET with at most PAR workers. Keeps all images.
# PAR=1 is the default to avoid competing cuVSLAM processes on one GPU.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
: "${DATASET:?Set DATASET to the capture session directory}"
PAR="${PAR:-1}"
[[ "$PAR" =~ ^[1-9][0-9]*$ ]] || { echo "PAR must be a positive integer" >&2; exit 1; }
RECS=()
for d in "$DATASET"/*/; do
  [[ -f "$d/calib.json" && "$d" != *_rect*/ && "$d" != *_results/ ]] && RECS+=("${d%/}")
done
[[ ${#RECS[@]} -gt 0 ]] || { echo "No raw recordings found" >&2; exit 1; }
printf '%s\0' "${RECS[@]}" | xargs -0 -P "$PAR" -I{} \
  bash -c 'bash "$1/scripts/run_slam_poses.sh" "$2" > "${2}_slam.log" 2>&1' _ "$REPO" '{}'
echo "Completed ${#RECS[@]} recordings; logs are beside each raw take."
