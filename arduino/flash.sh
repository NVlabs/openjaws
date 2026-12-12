#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Programmatic flash for OpenRB-150 sketches. Auto-detects the board port.
#
#   arduino/flash.sh [sketch_dir] [port]
#
# Defaults: sketch_dir = arduino/gripper_controller, port = auto-detect.
# Requires: arduino-cli with the OpenRB-150:samd core + Dynamixel2Arduino
# libraries (see arduino/README.md). One-time lib install:
#   arduino-cli lib install Dynamixel2Arduino
set -euo pipefail

FQBN="OpenRB-150:samd:OpenRB-150"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKETCH="${1:-$REPO/arduino/gripper_controller}"
PORT="${2:-}"

# Wait for discovery to settle, then try native Linux and macOS serial ports.
if [[ -z "$PORT" ]]; then
  PORT="$(arduino-cli board list --discovery-timeout 5s 2>/dev/null \
          | awk '/OpenRB-150/{print $1; exit}')"
  if [[ -z "$PORT" ]]; then
    PORT="$(ls /dev/ttyACM* /dev/cu.usbmodem* 2>/dev/null | head -1 || true)"
  fi
fi
if [[ -z "$PORT" ]]; then
  echo "ERROR: no OpenRB-150 found (looked for /dev/ttyACM*, /dev/cu.usbmodem*)." >&2
  echo "       Plug in the board (USB) and retry." >&2
  echo "       Current ports:" >&2
  arduino-cli board list --discovery-timeout 5s >&2 || true
  exit 1
fi

echo ">> sketch: $SKETCH"
echo ">> port:   $PORT"
echo ">> compile ..."
arduino-cli compile --fqbn "$FQBN" "$SKETCH"
echo ">> upload ..."
arduino-cli upload --fqbn "$FQBN" -p "$PORT" "$SKETCH"
echo ">> done. Verify with:  (Serial Monitor @115200 should show DATA, lines)"
