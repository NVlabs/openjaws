# Stereo camera calibration

Use the same camera, lens, mounting and image resolution for calibration and
capture. A calibration solved at another resolution cannot be used for SLAM.
Follow [setup](../README.md#setup-and-capture), including the
[external OpenCV build](opencv.md), then install the calibration dependencies:

```bash
uv sync --locked --all-packages --extra calib --inexact
.venv/bin/python scripts/calibrate_intrinsics.py capture --help
```

The capture command supports side-by-side USB cameras (`usb-standard-stereo`
or `usb-fisheye-stereo`) and checkerboard or ChArUco targets. Supply your
measured square size and target dimensions using the flags shown by `--help`.
On Linux, `scripts/list_cameras.py` lists devices and supported full stereo
frame sizes. On macOS use an explicit `--usb-size` and AVFoundation camera index.

Calibration captures and diagnostics are PNG image sequences. The resulting JSON
contains per-eye intrinsics/distortion, calibrated image size and stereo geometry.
For a checkerboard, reprojection review images show detected versus projected
corners and undistorted images. ChArUco reprojection review is not implemented;
inspect its fit statistics and retained calibration images instead.

The live OpenCV preview needs a GUI-enabled build; use the script's headless
capture mode if a display is unavailable. Capture varied board orientations and
positions covering both eyes and the image edges, without motion blur. Review
fit errors and rectified alignment before recording data.

Pass the resulting calibration explicitly to the [collector](../data-collection/README.md)
with `--calibration /path/to/stereo.json` and matching `--usb-size WxH`.
