# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""slam/visualise.py — viser viewer for SLAM results.

Discovers every backend result under <recording>/slam/*/ and shows them together
in one viser session:
  - Point cloud (if available, e.g. from MASt3R)
  - Camera frustums colour-coded per backend
  - Camera trajectory as a spline
  - Start (green) / end (red) markers
  - A GUI panel with a visibility checkbox per backend

Usage:
    python -m slam.visualise <recording_dir> [--backends ...] [--port 8080]

Standalone (without the slam package on PYTHONPATH):
    python slam/visualise.py <recording_dir>
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import viser
import viser.transforms as vtf

# Allow running as a plain script: `python slam/visualise.py ...`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from slam.result import SlamResult

BACKEND_COLORS = {"cuvslam": (80, 210, 90)}
BACKEND_LABELS = {"cuvslam": "cuVSLAM stereo"}
_PALETTE = [(80, 210, 90)]


def _color_for(backend: str, idx: int) -> tuple[int, int, int]:
    return BACKEND_COLORS.get(backend, _PALETTE[idx % len(_PALETTE)])


def _label_for(result: SlamResult) -> str:
    return result.meta.get("label") or BACKEND_LABELS.get(result.backend, result.backend)


def _wxyz_from_matrix(R: np.ndarray) -> np.ndarray:
    return vtf.SO3.from_matrix(R).wxyz


def discover_results(slam_root: Path, only: list[str] | None = None) -> dict[str, SlamResult]:
    """Find every <slam_root>/<backend>/poses.npz and load it."""
    results: dict[str, SlamResult] = {}
    if not slam_root.exists():
        return results
    for sub in sorted(slam_root.iterdir()):
        if sub.name != "cuvslam" or not sub.is_dir():
            continue
        if only is not None and sub.name not in only:
            continue
        if SlamResult.exists(sub):
            try:
                results[sub.name] = SlamResult.load(sub)
            except Exception as e:
                print(f"[visualise] failed to load {sub.name}: {e}")
    return results


def add_result_to_scene(server: viser.ViserServer, result: SlamResult,
                        color: tuple[int, int, int]) -> list:
    """Add all geometry for one backend; return the list of scene handles."""
    ns = f"/{result.backend}"
    handles = []

    # Point cloud (MASt3R only, for now)
    if result.pointcloud_xyz is not None and len(result.pointcloud_xyz) > 0:
        rgb = (result.pointcloud_rgb if result.pointcloud_rgb is not None
               else np.tile(np.array(color, np.uint8), (len(result.pointcloud_xyz), 1)))
        handles.append(server.scene.add_point_cloud(
            f"{ns}/pointcloud", points=result.pointcloud_xyz, colors=rgb, point_size=0.008,
        ))

    positions = result.positions.astype(np.float32)
    n = len(positions)

    # Frustum geometry from intrinsics in meta
    intr = result.meta.get("intrinsics", {})
    fx = intr.get("fx", 500.0)
    img_h = result.meta.get("height", 512)
    img_w = result.meta.get("width", 512)
    est = result.meta.get("estimated_focals")
    if est:
        fx = float(np.mean(est))
    fov = float(2 * np.arctan(img_h / (2 * fx))) if fx > 0 else 0.7
    aspect = (img_w / img_h) if img_h > 0 else 1.0

    for i, pose in enumerate(result.poses):
        R = pose[:3, :3]
        t = pose[:3, 3].astype(np.float32)
        alpha = i / max(n - 1, 1)
        c = tuple(int(v * (0.4 + 0.6 * alpha)) for v in color)
        handles.append(server.scene.add_camera_frustum(
            f"{ns}/cams/cam_{i:04d}", fov=fov, aspect=aspect, scale=0.06,
            wxyz=_wxyz_from_matrix(R), position=t, color=c,
        ))

    if n >= 2:
        handles.append(server.scene.add_spline_catmull_rom(
            f"{ns}/trajectory", positions=positions, tension=0.5,
            line_width=3.0, color=color, segments=max(200, n * 4),
        ))
    handles.append(server.scene.add_icosphere(f"{ns}/start", radius=0.035,
                                              color=(0, 255, 0), position=positions[0]))
    handles.append(server.scene.add_icosphere(f"{ns}/end", radius=0.035,
                                              color=(255, 50, 50), position=positions[-1]))
    return handles


def main():
    p = argparse.ArgumentParser(description="Visualise SLAM results in viser.")
    p.add_argument("recording_dir", type=Path)
    p.add_argument("--backends", nargs="+", default=None,
                   help="Subset of backends to show (default: all found).")
    p.add_argument("--port", type=int, default=8080)
    args = p.parse_args()

    rec_path = args.recording_dir.resolve()
    slam_root = rec_path / "slam"
    results = discover_results(slam_root, only=args.backends)

    if not results:
        print(f"No results found under {slam_root}.")
        print("Run first: python -m slam.run <recording_dir> --backends ...")
        return

    server = viser.ViserServer(port=args.port)
    print(f"\nViser running at http://localhost:{args.port}")
    print(f"Recording : {rec_path.name}")

    handles_by_backend: dict[str, list] = {}
    for idx, (backend, result) in enumerate(results.items()):
        color = _color_for(backend, idx)
        handles_by_backend[backend] = add_result_to_scene(server, result, color)
        print(f"  {_label_for(result):26s} — {result.n_frames} frames, "
              f"path={result.path_length_m():.3f}, "
              f"runtime={result.meta.get('runtime_s','?')}s")

    # GUI: per-backend visibility toggles
    with server.gui.add_folder("Backends"):
        for idx, (backend, result) in enumerate(results.items()):
            handles = handles_by_backend[backend]
            cb = server.gui.add_checkbox(_label_for(result), initial_value=True)

            def _make_cb(hs):
                def _on_update(event):
                    for h in hs:
                        h.visible = event.target.value
                return _on_update
            cb.on_update(_make_cb(handles))

    # Info panel
    with server.gui.add_folder("Info"):
        for backend, result in results.items():
            server.gui.add_markdown(
                f"**{_label_for(result)}**: {result.n_frames} poses  \n"
                f"{result.meta.get('note','')}"
            )

    print("\nPress Ctrl+C to exit.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
