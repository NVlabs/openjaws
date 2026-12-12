# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Worker script run by a separately installed external cuVSLAM interpreter.

Called by slam/backends/cuvslam.py as a subprocess.
Reads frame_list.json, runs cuVSLAM stereo VO, writes poses_raw.npz to output_dir.

API notes (verified against cuvslam 16.0.0):
  - Camera(size=[w,h], focal=[fx,fy], principal=[cx,cy], rig_from_camera=Pose(...))
  - Pose(rotation=[x,y,z,w], translation=[tx,ty,tz]) — xyzw quaternion, metres
  - PoseEstimate.world_from_rig  — Pose or None on failure
  - Tracker(rig, odom_config, slam_config) from cuvslam.tracker
"""
from __future__ import annotations

import sys
from pathlib import Path

# Remove the script's own directory from sys.path so it doesn't shadow the
# installed `cuvslam` package with slam/backends/cuvslam.py.
_here = str(Path(__file__).parent.resolve())
sys.path = [p for p in sys.path if Path(p).resolve() != Path(_here)]

import argparse
import json

import numpy as np
from PIL import Image as PILImage


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--frame-list", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--fx", type=float, required=True)
    p.add_argument("--fy", type=float, required=True)
    p.add_argument("--cx", type=float, required=True)
    p.add_argument("--cy", type=float, required=True)
    p.add_argument("--baseline-m", type=float, required=True)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--height", type=int, required=True)
    p.add_argument("--slam", action="store_true")
    return p.parse_args()


def pose_to_matrix(pose) -> np.ndarray:
    """Convert cuVSLAM Pose (xyzw quaternion + translation in metres) → 4×4 cam2world."""
    # rotation is [x, y, z, w]
    x, y, z, w = pose.rotation
    tx, ty, tz = pose.translation

    # Quaternion → rotation matrix
    n = np.sqrt(w**2 + x**2 + y**2 + z**2)
    w, x, y, z = w/n, x/n, y/n, z/n
    R = np.array([
        [1 - 2*(y**2+z**2),   2*(x*y-z*w),   2*(x*z+y*w)],
        [  2*(x*y+z*w), 1 - 2*(x**2+z**2),   2*(y*z-x*w)],
        [  2*(x*z-y*w),   2*(y*z+x*w), 1 - 2*(x**2+y**2)],
    ])
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = [tx, ty, tz]   # already in metres
    return T


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)

    with open(args.frame_list) as f:
        frame_list = json.load(f)

    left_paths = frame_list["left"]
    right_paths = frame_list["right"]
    timestamps_ns = np.array(frame_list["timestamps_ns"], dtype=np.int64)

    import cuvslam
    (output_dir / "runtime.json").write_text(json.dumps({
        "version": str(getattr(cuvslam, "__version__", "unknown")),
        "library_version": str(cuvslam.get_version()),
    }, indent=2))
    from cuvslam import Pose, Rig, Camera, Distortion
    from cuvslam.tracker import Tracker
    from cuvslam.pycuvslam import Odometry, Slam

    # Left camera: identity rig_from_camera (rig origin = left cam)
    left_cam = Camera(
        size=[args.width, args.height],
        focal=[args.fx, args.fy],
        principal=[args.cx, args.cy],
        rig_from_camera=Pose(rotation=[0.0, 0.0, 0.0, 1.0], translation=[0.0, 0.0, 0.0]),
        distortion=Distortion(),   # pinhole — no distortion
    )

    # Right camera: shifted +baseline along x from the rig (left cam) origin
    right_cam = Camera(
        size=[args.width, args.height],
        focal=[args.fx, args.fy],
        principal=[args.cx, args.cy],
        rig_from_camera=Pose(
            rotation=[0.0, 0.0, 0.0, 1.0],
            translation=[args.baseline_m, 0.0, 0.0],
        ),
        distortion=Distortion(),
    )

    rig = Rig(cameras=[left_cam, right_cam])
    odom_config = Odometry.Config(
        odometry_mode=Odometry.OdometryMode.Multicamera,
        use_gpu=True,
    )
    slam_config = Slam.Config() if args.slam else None

    tracker = Tracker(rig, odom_config=odom_config, slam_config=slam_config)

    poses_out = []
    timestamps_out = []
    n = len(left_paths)
    print(f"[cuvslam_worker] tracking {n} stereo frames...")
    for i, (lp, rp, ts) in enumerate(zip(left_paths, right_paths, timestamps_ns)):
        try:
            left_img = np.array(PILImage.open(lp).convert("RGB"))
            right_img = np.array(PILImage.open(rp).convert("RGB"))
        except (OSError, ValueError) as e:
            # Truncated/corrupt frame — VO needs a gapless sequence, so stop here.
            print(f"[cuvslam_worker] stopping at frame {i} ({Path(lp).name}/"
                  f"{Path(rp).name}): unreadable image ({e})")
            break

        pose_est, _slam_pose = tracker.track(
            timestamp=int(ts),
            images=[left_img, right_img],
        )

        if pose_est.world_from_rig is not None:
            T = pose_to_matrix(pose_est.world_from_rig.pose)
            poses_out.append(T)
            timestamps_out.append(int(ts))

        if (i + 1) % 50 == 0 or i == n - 1:
            print(f"  {i+1}/{n} frames, {len(poses_out)} tracked")

    # If SLAM enabled, replace with smoother optimised trajectory
    if args.slam and slam_config is not None:
        try:
            slam_poses = tracker.get_all_slam_poses()
            if slam_poses:
                poses_out = [pose_to_matrix(ps.pose) for ps in slam_poses]
                timestamps_out = [ps.timestamp_ns for ps in slam_poses]
                print(f"[cuvslam_worker] using SLAM-optimised trajectory ({len(poses_out)} poses)")
        except Exception as e:
            print(f"[cuvslam_worker] SLAM pose retrieval failed: {e}; keeping VO trajectory")

    poses_arr = np.stack(poses_out).astype(np.float64) if poses_out else np.zeros((0, 4, 4))
    ts_arr = np.array(timestamps_out, dtype=np.int64)

    np.savez(output_dir / "poses_raw.npz", poses=poses_arr, timestamps_ns=ts_arr)
    print(f"[cuvslam_worker] saved {len(poses_arr)} poses → {output_dir}/poses_raw.npz")


if __name__ == "__main__":
    main()
