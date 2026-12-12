# Handheld stereo capture

The rig uses one motor, an OpenRB-150 joystick controller and a USB stereo camera.
The collector writes PNG stereo frames, camera timestamps, measured position/load,
commanded motor goals and a copy of the stereo calibration. It records no IMU.

Use the [capture guide](../data-collection/README.md),
[intrinsic calibration guide](../docs/intrinsic_calibration_handheld.md), and
[processing runbook](../docs/slam_eval_handheld.md).

Capture requires no fiducial or mapping sweep. A calibrated static target is needed
only for independent fiducial evaluation. Rectify raw images before stereo cuVSLAM;
preserve the raw recording and calibration as the source data.
