# Fiducial ground truth for stereo SLAM

A target fixed in the workspace provides an independent reference trajectory.
Per-frame PnP estimates `camera_T_target`; its inverse gives `target_T_camera`,
with the target frame serving as the world frame. Target dimensions and camera
calibration determine the metric scale.

See the [SLAM workflow](../docs/slam_eval_handheld.md) for runtime setup and
processing, and [stereo calibration](../docs/intrinsic_calibration_handheld.md)
for camera calibration.

## Target geometry and calibration

Keep the target rigidly fixed throughout the recording. Measure printed square
and tag sizes and configure the matching ArUco dictionary. ChArUco square
counts and orientation must match the printed board. Reprojection error alone cannot establish metric accuracy:
an incorrect target size can still produce a low residual.

The target implementations in [targets.py](../openjaws/fiducial/targets.py) are:

| Target | Detection | Pose considerations |
|---|---|---|
| Checkerboard | OpenCV inner corners | Planar mirror and corner-order ambiguities |
| ChArUco | OpenCV identified corners | Known corner identities; planar mirror ambiguity |

Use calibration at the actual capture resolution. Rectify images before running
stereo cuVSLAM. A rectified pair has parallel optical axes and a horizontal
baseline; check scene-feature alignment before relying on joint stereo PnP.

## Local marker registry

Supply `fiducial_models/registry.json` to use marker-label shortcuts. Paths are
relative to the repository root. For example, label D can name a ChArUco target:

```json
{
  "D": {
    "kind": "charuco",
    "config": "fiducial_models/board/config.json"
  }
}
```

Its configuration describes your measured board:

```json
{
  "squares": [9, 14],
  "square_mm": 20.0,
  "marker_mm": 15.0,
  "dict": "5x5_100"
}
```

Checkerboard entries use `"kind": "checkerboard"` and a configuration with
`squares` and `square_mm`. See
[registry.py](../openjaws/fiducial/registry.py) for resolution rules. The registry
and target configurations are user-supplied and are excluded from version control.

## Pose estimation and acceptance

[solve.py](../openjaws/fiducial/solve.py) and [pnp.py](../openjaws/fiducial/pnp.py)
solve target poses, resolve planar ambiguities, and apply acceptance gates.
The CLI exposes minimum point counts, reprojection error, RANSAC, and motion
limits. Invalid observations remain invalid; visibility limits reference coverage.

Run the CLI on a rectified recording, using your registry and target geometry:

```bash
.venv/bin/python scripts/fiducial_gt.py \
    --recording /path/to/take_rect --marker D --stereo-check --write-masks
```

Use `--help` for explicit target geometry and gate settings.
The output is `gt_fiducial.npz` with poses, timestamps, and validity information,
plus `gt_fiducial.json` with configuration and quality statistics.

## Stereo consistency

Independent left- and right-eye solves should recover the calibrated baseline
and the expected relative rotation. `--stereo-check` measures this agreement and
applies configurable baseline and rotation tolerances when enough paired frames
are available. A failure requires checking image size, calibration, target
geometry, and pose conditioning before treating the trajectory as ground truth.

Joint stereo PnP constrains one target pose with both images and the known
baseline. Use measured printed board dimensions to preserve metric scale.

## Masks and evaluation

Exclude the fiducial from the SLAM input so the tracker does not use the object
that defines its reference trajectory. `--write-masks` writes per-frame masks
under `fiducial_mask/{left,right}/`. Each eye uses its own pose when available;
a transformed left-eye pose provides a fallback for missing right-eye detections.
Mask holding is bounded by `--mask-max-hold`.

Use [make_masked_recording.py](../scripts/make_masked_recording.py) to combine
fiducial masks with optional gripper masks. Use black fill for tracking input.
Articulated gripper fingers require per-frame masks. Inspect both eyes in the
[Viser annotator](../scripts/gripper_mask_annotate_viser.py).

Evaluation matches reference and estimated poses by timestamp. Report valid-frame
coverage alongside ATE and RPE. Sim(3) scale is a diagnostic of metric scale;
short-offset RPE also includes per-frame reference measurement noise. See
[tum_metrics.py](../slam/eval/tum_metrics.py) for metric definitions.
