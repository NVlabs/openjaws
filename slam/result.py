# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SlamResult — stereo cuVSLAM output format."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class SlamResult:
    backend: str                  # "cuvslam"
    poses: np.ndarray             # (N, 4, 4) float64, cam2world
    timestamps_ns: np.ndarray     # (N,) int64
    meta: dict
    pointcloud_xyz: Optional[np.ndarray] = None  # (M, 3) float32
    pointcloud_rgb: Optional[np.ndarray] = None  # (M, 3) uint8

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #

    def save(self, result_dir: Path) -> None:
        result_dir = Path(result_dir)
        result_dir.mkdir(parents=True, exist_ok=True)

        np.savez(
            result_dir / "poses.npz",
            poses=self.poses.astype(np.float64),
            timestamps_ns=self.timestamps_ns,
        )

        if self.pointcloud_xyz is not None:
            np.savez(
                result_dir / "pointcloud.npz",
                xyz=self.pointcloud_xyz.astype(np.float32),
                rgb=self.pointcloud_rgb.astype(np.uint8)
                if self.pointcloud_rgb is not None
                else np.zeros((len(self.pointcloud_xyz), 3), dtype=np.uint8),
            )

        with open(result_dir / "meta.json", "w") as f:
            json.dump(self.meta, f, indent=2)

    @classmethod
    def load(cls, result_dir: Path) -> "SlamResult":
        result_dir = Path(result_dir)
        d = np.load(result_dir / "poses.npz")
        poses = d["poses"]
        timestamps_ns = d["timestamps_ns"]

        with open(result_dir / "meta.json") as f:
            meta = json.load(f)

        xyz, rgb = None, None
        pc_path = result_dir / "pointcloud.npz"
        if pc_path.exists():
            pc = np.load(pc_path)
            xyz = pc["xyz"]
            rgb = pc["rgb"]

        return cls(
            backend=meta["backend"],
            poses=poses,
            timestamps_ns=timestamps_ns,
            meta=meta,
            pointcloud_xyz=xyz,
            pointcloud_rgb=rgb,
        )

    @classmethod
    def exists(cls, result_dir: Path) -> bool:
        return (Path(result_dir) / "poses.npz").exists()

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #

    @property
    def positions(self) -> np.ndarray:
        """(N, 3) camera positions in world frame."""
        return self.poses[:, :3, 3]

    @property
    def n_frames(self) -> int:
        return len(self.poses)

    def path_length_m(self) -> float:
        return float(np.linalg.norm(np.diff(self.positions, axis=0), axis=1).sum())
