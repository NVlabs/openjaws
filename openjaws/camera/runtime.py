# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate the separately installed OpenCV camera runtime."""
import re


def require_opencv():
    """Return OpenCV after checking that video codec backends are disabled."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Build OpenCV using scripts/build_opencv.sh; see docs/opencv.md.") from exc
    info = cv2.getBuildInformation()
    if re.search(r"(?:FFMPEG|GStreamer):\s+YES", info, re.IGNORECASE):
        raise RuntimeError("This OpenCV bundles a video codec backend. Use the build in docs/opencv.md.")
    return cv2
