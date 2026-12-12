# Handheld PNG data collection

One collector supports the single-motor gripper (ID 0), OpenRB-150 and a
side-by-side USB stereo camera, on Linux or macOS.

## Setup

Follow the repository [setup](../README.md#setup-and-capture) and build
[OpenCV without FFmpeg or GStreamer](../docs/opencv.md). Flash the
[joystick/motor firmware](../arduino/README.md).

```bash
.venv/bin/python data-collection/collect_handheld_umi_slam.py \
    /absolute/path/to/captures pick_cube --device /dev/ttyACM0 \
    --calibration /path/to/stereo.json
```

On macOS use `/dev/cu.usbmodem*`. `--usb-size` is the full side-by-side image
size; it must match the calibration. The default is 3200x1200 (1600x1200 per eye).
Use `--help` for camera, recording-rate and gripper-control options.

Press **a** to start, **s** to save, **c** to cancel, **q** to quit. Continuous
joystick gripper control is the default; `--discrete-actions` selects button-hold
open/close. Optional `--joystick-start-stop` uses a deliberate double tap to
start/save when the gripper is open. `--demo-gripper` uses synthetic motor state
while retaining real camera capture.

## Saved take

```text
<session>/<name>_<timestamp>/
  left/000000.png       right/000000.png
  meta.npz              camera timestamps and intrinsics
  gripper.npz           measured position/load, commanded goal and timestamps
  calib.json            capture geometry and calibration summary
  intrinsics.json       copied stereo calibration
  frames_index.json     task and calibration provenance
```

Images stream to a bounded writer queue during capture; PNGs stay on disk after
save. No video codec, IMU or training-dataset library is needed. Capture is ready
for [stereo rectification and cuVSLAM](../docs/slam_eval_handheld.md).

## Hardware-free writer check

```bash
.venv/bin/python data-collection/_test_handheld_slam.py
```

This checks synthetic PNG save/cancel/empty takes, timestamps and gripper alignment.
It does not exercise physical hardware.

## License

See [LICENSE](../LICENSE), [third-party notices](../THIRD_PARTY_NOTICES.md),
and [contribution requirements](../CONTRIBUTING.md).
