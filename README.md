# OpenJaws: An Open Hardware UMI Framework with Stereo Localization for Generalist Manipulation

**Website:** [open-jaws.github.io](https://open-jaws.github.io/)

OpenJaws provides hardware assets, handheld stereo data collection, gripper
control, and stereo localization with cuVSLAM. The hand model uses one motor
(ID 0), an OpenRB-150 controller, and a side-by-side USB stereo camera.

## Repository guide

| Part | Location | Contents |
|---|---|---|
| Hardware | [assets/yam_umi/](assets/yam_umi/) | Hand model URDF and STL meshes |
| Firmware | [arduino/](arduino/) | OpenRB-150 motor and joystick firmware, flashing instructions |
| Data collection | [data-collection/](data-collection/) | Stereo PNG collector, recording writer, and capture instructions |
| Device utilities | [openjaws/](openjaws/) | Camera capture, calibration, gripper control, and fiducial utilities |
| SLAM | [slam/](slam/) | cuVSLAM adapter, recording reader, trajectories, and evaluation |
| Processing and visualization | [scripts/](scripts/) | Rectification, masking, session processing, and Viser viewers |
| User configuration | [config/](config/) | Instructions for supplying your calibration and mask prompts |
| Documentation | [docs/](docs/) | Calibration, SLAM workflow, dependencies, and licenses |

## Hardware files

The OpenJaws hand model is [UMI_gripper.urdf](assets/yam_umi/UMI_gripper.urdf),
with printable part meshes in [meshes/](assets/yam_umi/meshes/). Editable CAD
source files are not included. The motor is represented by a cuboid in the URDF.
The [hand model and meshes](assets/yam_umi/) and
[printable calibration target](calibration/checkerboard_10x7_20mm_letter.pdf)
are NVIDIA-authored assets covered by [Apache-2.0](LICENSE). See
[asset ownership and attribution](THIRD_PARTY_NOTICES.md#hardware-and-printable-assets).

See [Arduino setup](arduino/README.md) to compile and flash the controller.
The [gripper viewer](scripts/view_gripper_urdf_viser.py) displays the assembled
model and provides joint sliders; it requires the `viz` extra.

## Setup and capture

Python 3.11 or newer is required. Run these commands from the repository root:

```bash
uv venv --python 3.11 .venv
uv lock --check
uv sync --locked --all-packages --inexact
```

The committed `uv.lock` covers `openjaws`, `umi-data-collection`, and the optional
`viz`, `serial`, `calib`, and `slam` dependencies. Use
`uv sync --locked --all-packages --all-extras --inexact` to install all of them.
`--inexact` preserves the separately built OpenCV binding. External cuVSLAM and
SAM2 environments are provisioned independently. After changing package
requirements, run `uv lock` and commit the updated lockfile with the manifests.

Build OpenCV using [these instructions](docs/opencv.md), which disable FFmpeg
and GStreamer. Then [calibrate your stereo camera](docs/intrinsic_calibration_handheld.md)
and supply the resulting JSON to the collector:

```bash
.venv/bin/python data-collection/collect_handheld_umi_slam.py \
    /absolute/path/to/captures pick_cube --device /dev/ttyACM0 \
    --calibration /path/to/stereo.json
```

Press **a** to start a take, **s** to save, **c** to cancel, and **q** to quit.
On macOS, select the controller using `/dev/cu.usbmodem*`. The capture resolution
must match your calibration. See [data collection](data-collection/README.md)
for camera settings, gripper controls, and recording options.

## Recording storage

The example above saves each take under
`/absolute/path/to/captures/pick_cube/pick_cube_<timestamp>/`:

```text
pick_cube_<timestamp>/
├── left/000000.png      # left-eye RGB frames
├── right/000000.png     # matching right-eye RGB frames
├── meta.npz             # camera timestamps, intrinsics, and frame rate
├── gripper.npz          # measured position/load, commanded goal, and timestamps
├── calib.json           # capture geometry and calibration summary
├── intrinsics.json      # copy of your full stereo calibration
└── frames_index.json    # task and calibration provenance
```

Images stream to disk as PNGs during capture. Saving flushes pending writes and
stores the metadata. Keep the entire take directory together when moving data:
it contains the calibration needed for processing on another machine. Choose a
capture location outside the source checkout for your recordings.

## Stereo localization and SLAM

The [SLAM package](slam/) reads recordings and runs stereo cuVSLAM. Install
cuVSLAM separately following the [runtime setup](docs/slam_eval_handheld.md#external-runtime);
the adapter targets its v16.0.0 Python API. No cuVSLAM source or binaries are bundled.

```bash
uv sync --locked --all-packages --extra slam --extra viz --inexact
export OPENJAWS_PYTHON="$PWD/.venv/bin/python"
export CUVSLAM_PYTHON=/opt/cuvslam-16/bin/python
scripts/run_slam_poses.sh /absolute/path/to/captures/pick_cube/pick_cube_YYYYmmdd_HHMMSS
```

Replace `YYYYmmdd_HHMMSS` with the saved take's timestamp. The script rectifies the
images into a sibling `<take>_rect/` directory, runs cuVSLAM with loop closure,
and checks the trajectory for jumps. Results are stored in
`<take>_rect/slam/cuvslam/`, including `poses.npz`, runtime metadata, and logs.

See [processing and evaluation](docs/slam_eval_handheld.md) for batch processing,
optional SAM2 masking, fiducial evaluation, and Viser trajectory inspection.
cuVSLAM uses the [NVIDIA Community License](https://github.com/nvidia-isaac/cuVSLAM/blob/v16.0.0/LICENSE),
including its NVIDIA-platform restriction.

## Dependencies and license

See [dependencies and licenses](docs/dependencies.md) for the required packages
and optional feature runtimes. The root Python package is `openjaws`; the
processing package is `slam`, and the collector package is `umi_datacollect`.

NVIDIA-authored source code is licensed under [Apache 2.0](LICENSE).
[Third-party notices](THIRD_PARTY_NOTICES.md) cover adapted source, external
dependencies, and hardware assets. Contributions require DCO sign-off; see
[CONTRIBUTING.md](CONTRIBUTING.md).

Dependency versions, upstream license references, and copyright notices are
listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md#dependency-assessment).

## External materials

OpenJaws interacts with separately installed cuVSLAM and optional masking
runtimes. Their source, binaries, and model checkpoints are not bundled with
this source release. See [external feature runtimes](docs/dependencies.md#external-feature-runtimes)
for the components and license links.

**NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials.  Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses.  You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.**
