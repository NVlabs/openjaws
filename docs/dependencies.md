# Dependencies and licenses

OpenJaws provides stereo PNG capture and a stereo cuVSLAM adapter. Camera capture
and image processing use the [external OpenCV build](opencv.md); the collector
stores PNGs with Pillow.

License material was assessed on 2026-10-28. The table describes direct components;
compiled runtimes and optional external environments retain their own third-party
notices. Assessed versions, upstream sources, and copyright/license material
are recorded in [third-party notices](../THIRD_PARTY_NOTICES.md#dependency-assessment).
See [LICENSE](../LICENSE) for OpenJaws's Apache-2.0 terms.

| Dependency | Required for | License |
|---|---|---|
| NumPy | Images, camera/pose arrays, timestamps, signals and metrics | [BSD-3-Clause, with bundled-component notices](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| Pillow | Collector PNG writing and tracking-worker image reads | [MIT-CMU / PIL](https://github.com/python-pillow/Pillow/blob/main/LICENSE) |
| pyserial | OpenRB gripper/joystick transport | [BSD-3-Clause](https://github.com/pyserial/pyserial/blob/master/LICENSE.txt) |
| OpenCV, external build | Native USB camera capture, rectification, calibration, fiducials | [Apache-2.0](https://github.com/opencv/opencv/blob/4.13.0/LICENSE); retain native dependency notices |
| SciPy (`calib`, `slam`) | Fiducial least-squares and bundle refinement | [BSD-3-Clause](https://github.com/scipy/scipy/blob/main/LICENSE.txt) |
| imageio (`calib`) | Calibration PNG input/output | [BSD-2-Clause](https://github.com/imageio/imageio/blob/master/LICENSE) |
| Matplotlib (`slam`) | Trajectory metrics figures and gripper plots | [Matplotlib license, based on PSF](https://matplotlib.org/stable/project/license.html) |
| Viser (`viz`) | Browser-based trajectory, camera and gripper inspection | [Apache-2.0](https://github.com/viser-project/viser/blob/v1.1.1/LICENSE) |
| yourdfpy (`viz`) | URDF loading for the gripper viewer | [MIT](https://github.com/clemense/yourdfpy/blob/main/LICENSE.txt) |
| setuptools >=77 | Build Python packages with SPDX license metadata | [MIT](https://github.com/pypa/setuptools/blob/main/LICENSE) |
| CMake | Build the external OpenCV runtime | [BSD-3-Clause](https://gitlab.kitware.com/cmake/cmake/-/blob/master/Copyright.txt) |
| Dynamixel2Arduino | Motor/joystick firmware | [Apache-2.0](https://github.com/ROBOTIS-GIT/Dynamixel2Arduino/blob/master/LICENSE) |
| OpenRB-150 board support | Compile/upload controller firmware | [Repository Apache-2.0](https://github.com/ROBOTIS-GIT/OpenRB-150/blob/master/LICENSE); Arduino core/variant files are LGPL-2.1-or-later, as documented in the [firmware notices](../THIRD_PARTY_NOTICES.md#openrb-150-board-support) |

`tqdm` is an optional progress display in rectification with a fallback, not a
direct requirement. It is also a dependency of Viser and is imported by the
optional SAM2 runtime. Its
[license](https://github.com/tqdm/tqdm/blob/master/LICENCE) is MPL-2.0 AND MIT.
OpenJaws imports the externally installed package without modifying, copying,
or bundling its files. During SAM2 masking it shares a Python process with
PyTorch and CUDA; a separate environment does not imply process isolation.

Dependency requirements are declared in the package manifests; review the
license files of the versions selected for installation. Assessed versions in
the notices identify the material inspected, without adding dependency pins.

## External feature runtimes

- **cuVSLAM v16.0.0:** the sole tracking backend, using an external
  `CUVSLAM_PYTHON` interpreter with NumPy and Pillow. Its
  [NVIDIA Community License](https://github.com/nvidia-isaac/cuVSLAM/blob/v16.0.0/LICENSE)
  includes an NVIDIA-platform restriction. No binaries or upstream source are bundled.
- **SAM2 and PyTorch:** optional gripper masking using JPEG image sequences.
  The NVIDIA-authored masking script imports both into its Python process;
  they can be installed in a separate environment. The scripts expect
  `sam2.1_hiera_large.pt` at
  `ext/checkpoints/sam2.1_hiera_large.pt`, supplied by the user.
  [SAM2 code and model checkpoints use Apache-2.0](https://github.com/facebookresearch/sam2#license);
  [PyTorch uses BSD-3-Clause](https://github.com/pytorch/pytorch/blob/main/LICENSE).
  CUDA libraries retain their NVIDIA license terms. No checkpoints, PyTorch, or
  CUDA binaries are bundled with OpenJaws.

External runtimes are not installed by the OpenJaws dependency metadata. Their
complete dependency and license inventories must be reviewed in their own
environments.

## Recording format

Capture stores stereo PNG sequences with timestamps, calibration, and gripper
signals. PyTorch is required only by the optional external SAM2 runtime.

## Image and camera codecs

The collector writes PNG images with Pillow. Linux USB capture requests MJPEG
from the camera and decodes it through OpenCV; calibration and optional SAM2
preprocessing also use PNG/JPEG I/O. The external OpenCV build disables FFmpeg
and GStreamer, but retains these image codecs. Native codec libraries and their
notices belong to the separately built runtime, not the OpenJaws source package.
