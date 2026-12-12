# OpenCV without FFmpeg

OpenJaws uses OpenCV for USB capture, image processing and fiducial detection.
Standard PyPI OpenCV wheels bundle FFmpeg libraries, so the project deliberately
does not declare those wheels as dependencies. Build OpenCV separately with
FFmpeg and GStreamer disabled. USB capture uses native V4L2 on Linux and
AVFoundation on macOS; image loading/saving uses PNG and JPEG codecs.

Create the Python environment using the [main setup](../README.md#setup-and-capture).
Install a C++ compiler, CMake, Git, and Python development headers matching that
environment. Linux live calibration preview also needs GTK development libraries;
headless calibration remains available without them.

```bash
# Source and build artifacts stay outside the release checkout.
git clone --depth 1 --branch 4.13.0 https://github.com/opencv/opencv.git /tmp/openjaws-opencv
OPENJAWS_PYTHON="$PWD/.venv/bin/python" \
    scripts/build_opencv.sh /tmp/openjaws-opencv
.venv/bin/python -c 'from openjaws.camera.runtime import require_opencv; print(require_opencv().__version__)'
```

The script builds the required image, calibration, fiducial, native camera and
Python modules. It installs the Python binding into the selected environment,
with native build/install artifacts under `~/.cache/openjaws/` (or the explicit
second argument). FFmpeg and GStreamer are disabled. Native camera capture still
decodes MJPEG, and image processing uses PNG and JPEG codecs. The project does
not bundle the resulting OpenCV binary or its native dependencies.
Do not subsequently install a PyPI OpenCV wheel over this binding. OpenCV itself
is [Apache-2.0](https://github.com/opencv/opencv/blob/4.13.0/LICENSE); retain its
included third-party notices when redistributing a compiled runtime.

This follows the upstream [build instructions](https://docs.opencv.org/4.13.0/d7/d9f/tutorial_linux_install.html)
and [configuration options](https://docs.opencv.org/4.13.0/db/d05/tutorial_config_reference.html).
The camera startup check rejects builds reporting FFmpeg or GStreamer enabled.
External cuVSLAM and SAM2 interpreters remain independently installed runtimes;
this setup does not modify or qualify their internal dependencies.
