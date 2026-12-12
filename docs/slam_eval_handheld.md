# Stereo cuVSLAM workflow

This release supports one SLAM method: stereo cuVSLAM, with optional loop closure.
It ships OpenJaws's Python adapter and worker. cuVSLAM source, native libraries,
wheels, and container images are external dependencies and are not bundled.

## External runtime

Install cuVSLAM separately using the [upstream instructions](https://github.com/nvidia-isaac/cuVSLAM).
The adapter targets the v16.0.0 Python API; upgrading the runtime requires a
tracking regression check on recorded data. Select the external interpreter:

```bash
export CUVSLAM_PYTHON=/opt/cuvslam-16/bin/python
"$CUVSLAM_PYTHON" -c 'import cuvslam, numpy, PIL; print(cuvslam.__version__, cuvslam.get_version())'
```

The external interpreter must provide cuVSLAM, NumPy, and Pillow. OpenJaws's worker
runs there as a subprocess. Its reported runtime version is saved alongside each
result. First build [OpenCV without FFmpeg or GStreamer](opencv.md). OpenJaws's preprocessing environment remains separate:

```bash
uv sync --locked --all-packages --extra slam --extra viz --extra serial --inexact
export OPENJAWS_PYTHON="$PWD/.venv/bin/python"
```

cuVSLAM v16.0.0 uses the [NVIDIA Community License](https://github.com/nvidia-isaac/cuVSLAM/blob/v16.0.0/LICENSE),
which permits commercial use subject to its terms and restricts use to NVIDIA
platforms. Installing it separately does not waive those terms. This release does
not redistribute it or relicense it under OpenJaws's terms.

## Capture and extract poses

Capture using `data-collection/collect_handheld_umi_slam.py`; see
[the collector](../data-collection/README.md). No mapping atlas or initialization
sweep is required. The collector saves stereo PNGs and gripper signals; the adapter uses images only.

```bash
scripts/run_slam_poses.sh /path/to/raw_take
```

This rectifies the stereo frames, runs cuVSLAM, and checks for trajectory jumps.
For an already rectified recording:

```bash
"$OPENJAWS_PYTHON" -m slam.run /path/to/take_rect --cuvslam-slam
```

The CLI reads the positive stereo baseline from `calib.json`; `--baseline-m`
overrides it. Raw/unrectified input is rejected. Add `--overwrite` to rerun,
`--cuvslam-max-frames N` to limit a run, or omit `--cuvslam-slam` for visual
odometry without loop closure.

Results live under `<rectified_take>/slam/cuvslam/`: `poses.npz`,
`meta.json`, `runtime.json`, `frame_list.json`, and `run.log`.
Inspect them using `scripts/view_slam_poses_viser.py` or `python -m slam.visualise`.
Tracking loss can restart the coordinate frame: a produced trajectory must still
pass the jump check before dataset export.

## Session processing

```bash
DATASET=/path/to/session PAR=1 scripts/run_slam_poses_parallel.sh
```

One worker is the default. Increasing `PAR` launches concurrent tracking processes
and requires sufficient GPU resources. Images are retained. Failures return a
nonzero status; per-take logs are written beside the raw recordings.

`process_handheld_session.sh` additionally extracts a session archive and segments
trajectories at discontinuities. Review the PNG frames and segments in Viser.

## Fiducial evaluation

Evaluation requires a calibrated, static checkerboard or ChArUco board visible
in the recording, with measured target geometry. Both detectors use OpenCV.
Generate gripper-mask prompts for your rig; none are bundled (see
[configuration](../config/README.md)). They additionally require an external SAM2
installation and checkpoint; set `SAM_PYTHON` to that interpreter.

```bash
DATASET=/path/to/evaluation_session DATASET_RESULTS=/path/to/results \
    scripts/run_handheld_slam_pipeline.sh
```

The pipeline rectifies, computes fiducial GT, masks the GT
target and optionally the gripper, runs cuVSLAM, checks trajectory jumps, and
produces a TUM-style report. The GT target is always masked from the tracking
input. Set `GRIPPER_MASK=0` to omit optional SAM2 gripper masking; set `MARKER`
and `PROMPTS_RECT` for your physical rig. Source calibration and source captures
are retained; rectified images and results go under the results root.

The report uses fixed-scale SE(3) ATE and RPE with coverage reported alongside.
Fitted-scale metrics are diagnostics of scale error. Ground truth is independent
fiducial pose estimation; camera-to-TCP conversion and robot tracking error are
separate measurements. Failed takes are reported and make the pipeline return a
nonzero status, even when reports for other takes were produced.
