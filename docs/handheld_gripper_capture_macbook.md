# Handheld capture on macOS

Use [the collector instructions](../data-collection/README.md). The board
port is typically `/dev/cu.usbmodem*`; pass the actual device through `--device`.
USB stereo capture uses OpenCV AVFoundation on macOS. Use the collector's own
`uv` environment and a calibration matching the camera resolution.

SLAM processing requires a separately configured cuVSLAM runtime;
see [the cuVSLAM workflow](slam_eval_handheld.md).
