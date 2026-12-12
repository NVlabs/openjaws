#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build external OpenCV into the selected Python environment, without video codecs.
# Usage: OPENJAWS_PYTHON=/path/to/python scripts/build_opencv.sh /path/to/opencv-source [build-dir]
set -euo pipefail
SRC="${1:?Supply an OpenCV 4.13.0 source checkout; see docs/opencv.md}"
BUILD="${2:-${XDG_CACHE_HOME:-$HOME/.cache}/openjaws/opencv-4.13.0}"
PY="${OPENJAWS_PYTHON:-python3}"
PY_EXE=$("$PY" -c 'import sys;print(sys.executable)')
PY_INCLUDE=$("$PY" -c 'import sysconfig;print(sysconfig.get_path("include"))')
PY_LIBRARY=$("$PY" -c 'import sysconfig,pathlib;print(pathlib.Path(sysconfig.get_config_var("LIBDIR"))/sysconfig.get_config_var("LDLIBRARY"))')
PY_SITE=$("$PY" -c 'import sysconfig;print(sysconfig.get_path("platlib"))')
NP_INCLUDE=$("$PY" -c 'import numpy;print(numpy.get_include())')
cmake -S "$SRC" -B "$BUILD" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$BUILD/install" \
    -DBUILD_SHARED_LIBS=OFF \
    -DBUILD_LIST=core,imgproc,imgcodecs,videoio,highgui,calib3d,features2d,objdetect,python3,python_bindings_generator \
    -DBUILD_opencv_python3=ON -DBUILD_opencv_python_bindings_generator=ON \
    -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF \
    -DBUILD_opencv_apps=OFF -DBUILD_JAVA=OFF \
    -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_IPP=OFF \
    -DWITH_OPENEXR=OFF -DWITH_OPENCL=OFF \
    -DPYTHON3_EXECUTABLE="$PY_EXE" -DPYTHON3_INCLUDE_DIR="$PY_INCLUDE" \
    -DPYTHON3_INCLUDE_PATH="$PY_INCLUDE" -DPYTHON3_LIBRARY="$PY_LIBRARY" -DPYTHON3_NUMPY_INCLUDE_DIRS="$NP_INCLUDE" \
    -DPYTHON3_PACKAGES_PATH="$PY_SITE"
cmake --build "$BUILD" --parallel "${JOBS:-8}"
cmake --install "$BUILD"
"$PY" -c 'from openjaws.camera.runtime import require_opencv; c=require_opencv(); print("OpenCV",c.__version__,"ready")'
