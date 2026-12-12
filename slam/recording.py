# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recording dataclass — loads a OpenJaws stereo recording directory."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class Recording:
    path: Path
    timestamps_ns: np.ndarray  # (N,) int64 — one per frame in left/
    fps: float
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    intrinsics_source: str  # "meta" | "estimated" | "override"

    # ------------------------------------------------------------------ #
    # Frame accessors
    # ------------------------------------------------------------------ #

    @property
    def frames_left(self) -> list[Path]:
        d = self.path / "left"
        return sorted(d.glob("*.png")) if d.exists() else []

    @property
    def frames_right(self) -> list[Path]:
        d = self.path / "right"
        return sorted(d.glob("*.png")) if d.exists() else []

    def frames_left_strided(self, stride: int) -> list[Path]:
        return self.frames_left[::stride]

    def frames_right_strided(self, stride: int) -> list[Path]:
        return self.frames_right[::stride]

    def timestamps_strided(self, stride: int) -> np.ndarray:
        n = len(self.frames_left)
        return self.timestamps_ns[:n:stride]

    @property
    def has_stereo(self) -> bool:
        return len(self.frames_right) > 0


    # ------------------------------------------------------------------ #
    # ------------------------------------------------------------------ #


    # ------------------------------------------------------------------ #
    # Factory
    # ------------------------------------------------------------------ #

    @classmethod
    def load(
        cls,
        path: Path,
        intrinsics_override: Optional[tuple[float, float, float, float]] = None,
    ) -> "Recording":
        path = Path(path)
        meta = np.load(path / "meta.npz")
        timestamps_ns: np.ndarray = meta["timestamp_ns"]  # (N,) int64
        fps = float(meta["fps"])

        # Image size from first available left frame
        left_frames = sorted((path / "left").glob("*.png"))
        if left_frames:
            from PIL import Image as _PIL
            w, h = _PIL.open(left_frames[0]).size
        else:
            w, h = 1920, 1080

        if intrinsics_override is not None:
            fx, fy, cx, cy = intrinsics_override
            source = "override"
        else:
            fx0 = float(meta["fx"].flat[0])
            fy0 = float(meta["fy"].flat[0])
            cx0 = float(meta["cx"].flat[0])
            cy0 = float(meta["cy"].flat[0])
            if fx0 == 0.0 and fy0 == 0.0:
                f = 0.8 * max(w, h)
                fx, fy = f, f
                cx, cy = w / 2.0, h / 2.0
                source = "estimated"
                print(
                    f"[recording] WARNING: intrinsics are zero in meta.npz; "
                    f"using estimated fx=fy={f:.1f}, cx={cx:.1f}, cy={cy:.1f}. "
                    f"Pass --intrinsics FX FY CX CY for accurate results."
                )
            else:
                fx, fy, cx, cy = fx0, fy0, cx0, cy0
                source = "meta"

        return cls(
            path=path,
            timestamps_ns=timestamps_ns,
            fps=fps,
            fx=fx, fy=fy, cx=cx, cy=cy,
            width=w, height=h,
            intrinsics_source=source,
        )
