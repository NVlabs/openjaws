# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stream stereo PNGs to disk and save calibration, timestamps and gripper signals."""
from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path

import numpy as np

from umi_datacollect.take_recorder import BaseTakeRecorder

TIMESTAMP_FMT = "%Y%m%d_%H%M%S"     # matches the SLAM recording naming convention

class SlamTakeRecorder(BaseTakeRecorder):
    """Records one SLAM recording directory per ``start``/``stop`` cycle."""

    def __init__(self, root_parent, name: str, fps: int, grabber, gripper,
                 width: int, height: int, *,
                 calibration: str | None = None,
                 task: str = "handheld umi slam capture",
                 extra_meta: dict | None = None,
                 writer_threads: int = 4):
        super().__init__(root_parent, fps, grabber, gripper, width, height)
        self.name = name
        self.calibration = calibration
        self.task = task
        self.extra_meta = dict(extra_meta or {})
        self._intr = self._load_intrinsics(calibration)
        # Bounded so a slow disk applies backpressure to the tick loop instead
        # of growing an unbounded in-memory backlog.
        self._q: queue.Queue = queue.Queue(maxsize=max(16, 8 * writer_threads))
        self._stop_evt = threading.Event()
        self._writers = [threading.Thread(target=self._writer_loop, daemon=True)
                         for _ in range(max(1, writer_threads))]
        for w in self._writers:
            w.start()

        self._idx = 0
        self._write_error = None
        self._ts: list[int] = []
        self._grip: list[tuple[float, float, int]] = []
        self._last_ts = -1
        self._dupes = 0
    def _take_name(self) -> str:
        return f"{self.name}_{time.strftime(TIMESTAMP_FMT)}"

    # ---- calibration ------------------------------------------------------

    @staticmethod
    def _load_intrinsics(path: str | None) -> dict | None:
        if not path:
            return None
        return json.loads(Path(path).read_text())

    def _pinhole(self) -> tuple[float, float, float, float, float, str, list]:
        """``(fx, fy, cx, cy, baseline_m, model, dist)`` from the calibration.

        Zeros when there is no calibration — the same convention
        ``slam/recording.py`` already handles (it falls back to an estimate and
        flags the source), so downstream code never has to branch on absence.
        """
        c = self._intr
        if not c:
            return 0.0, 0.0, 0.0, 0.0, 0.0, "unknown", []
        left = c.get("left", {})
        stereo = c.get("stereo", {})
        K = left.get("K")
        if K:
            fx, fy = float(K[0][0]), float(K[1][1])
            cx, cy = float(K[0][2]), float(K[1][2])
        else:
            fx, fy = float(left.get("fx", 0.0)), float(left.get("fy", 0.0))
            cx, cy = float(left.get("cx", 0.0)), float(left.get("cy", 0.0))
        mm = stereo.get("baseline_mm")
        baseline = float(mm) / 1000.0 if mm is not None else 0.0
        dist = left.get("dist") or []
        if hasattr(dist, "tolist"):
            dist = dist.tolist()
        model = left.get("model") or c.get("model") or "fisheye"
        return fx, fy, cx, cy, baseline, model, list(np.asarray(dist).ravel())

    # ---- image writer pool ------------------------------------------------

    @staticmethod
    def _png_writer():
        from PIL import Image

        def write(path, rgb):
            Image.fromarray(rgb).save(path, compress_level=1)
        return write

    def _writer_loop(self) -> None:
        write = self._png_writer()
        while not self._stop_evt.is_set():
            try:
                d, idx, left, right = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                write(d / "left" / f"{idx:06d}.png", left)
                write(d / "right" / f"{idx:06d}.png", right)
            except Exception as e:  # noqa: BLE001
                self._write_error = e
                print(f"\n[writer] frame {idx} failed: {e}", flush=True)
            finally:
                self._q.task_done()

    def _drain_queue(self) -> None:
        """Throw away pending writes (cancel path) without writing them."""
        while True:
            try:
                self._q.get_nowait()
                self._q.task_done()
            except queue.Empty:
                return

    # ---- storage hooks ----------------------------------------------------

    def _open_take(self, take: Path) -> bool:
        (take / "left").mkdir(parents=True, exist_ok=False)
        (take / "right").mkdir(parents=True, exist_ok=False)
        self._idx = 0
        self._write_error = None
        self._ts.clear()
        self._grip.clear()
        self._last_ts = -1
        self._dupes = 0
        return True

    def _write_frame(self, f: dict, s: dict) -> bool:
        # The grabber holds the LATEST frame, so ticking at or above the camera
        # rate re-reads one that has not refreshed. Writing it would put two
        # frames on one timestamp, and the whole SLAM stack matches poses by
        # timestamp — evaluation and GT alignment
        # assume a strictly increasing clock. Dropping the tick is the honest
        # answer: the recording ends up at the camera's true rate.
        ts = int(f["timestamp_ns"])
        if ts <= self._last_ts:
            self._dupes += 1
            return False
        self._last_ts = ts

        # Blocks when the writer pool falls behind — backpressure, not a leak.
        self._q.put((self._take_dir, self._idx, f["left"], f["right"]))
        self._ts.append(int(f["timestamp_ns"]))
        # NaN, not 0, when the controller does not publish a goal: 0 is a
        # reachable tick value, so a zero here would read as "commanded fully
        # past open" rather than "not recorded".
        goal = s.get("goal")
        self._grip.append((float(s["pos"]), float(s["load"]),
                           float("nan") if goal is None else float(goal),
                           int(s.get("ts", 0) or 0)))
        self._idx += 1
        return True

    def _close_take(self, take: Path, frames: int) -> bool:
        self._q.join()                      # flush every streamed PNG first
        if self._write_error is not None:
            raise RuntimeError("PNG write failed; partial take preserved") from self._write_error
        ts = np.asarray(self._ts, np.int64)
        n = len(ts)
        if n == 0:
            return False
        fx, fy, cx, cy, baseline, model, dist = self._pinhole()
        span = (ts[-1] - ts[0]) / 1e9 if n > 1 else 0.0
        fps = float((n - 1) / span) if span > 0 else float(self.fps)

        np.savez(take / "meta.npz",
                 timestamp_ns=ts,
                 fx=np.full(n, fx, np.float32), fy=np.full(n, fy, np.float32),
                 cx=np.full(n, cx, np.float32), cy=np.full(n, cy, np.float32),
                 fps=np.float32(fps))

        grip = np.asarray(self._grip, np.float64) if self._grip else np.zeros((0, 4))
        np.savez(take / "gripper.npz",
                 pos=grip[:, 0], load=grip[:, 1], goal=grip[:, 2],
                 t_ns=grip[:, 3].astype(np.int64), cam_ts_ns=ts)

        calib = {"fx": fx, "fy": fy, "cx": cx, "cy": cy,
                 "width": self.width, "height": self.height,
                 "baseline_m": baseline, "distortion": dist, "model": model,
                 "stereo_order": "left", "n_frames": n, "fps": fps,
                 "name": self.name, "rectified": False,
                 "dropped_duplicate_frames": self._dupes,
                 "source": "handheld_umi_slam_collect"}
        (take / "calib.json").write_text(json.dumps(calib, indent=2))

        # The rectifier reads intrinsics_file out of frames_index.json, so the
        # calibration must travel with the recording (see the module docstring).
        # RELATIVE, not absolute: the recording is captured on one machine and
        # rectified on another, so an absolute path would name a directory that
        # does not exist there. rectify_slam_recording.py resolves a relative
        # intrinsics_file against the recording itself.
        intr_path = None
        if self._intr is not None:
            (take / "intrinsics.json").write_text(json.dumps(self._intr, indent=2))
            intr_path = "intrinsics.json"

        index = {"name": self.name, "task": self.task,
                 "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                 "fps": fps, "n_frames": n,
                 "slam_backends_available": ["cuvslam"],
                 "intrinsics_file": intr_path,
                 "source_calibration": self.calibration,
                 "capture_rig": "handheld_umi_gripper"}
        index.update(self.extra_meta)
        (take / "frames_index.json").write_text(json.dumps(index, indent=2))

        msg = f"\n  saved {n} frames @ {fps:.1f} fps -> {take}"
        if self._dupes:
            msg += (f"\n  dropped {self._dupes} tick(s) the camera had not "
                    f"refreshed (recording is at the camera's true rate)")
        print(msg, flush=True)
        return True

    def _discard_take(self, take: Path) -> None:
        # Drain the PENDING writes, then wait for the IN-FLIGHT ones.
        #
        # Wait for in-flight writers before deleting the take directory so no
        # writer can recreate files during cancellation.
        self._drain_queue()
        self._q.join()
        self._ts.clear()
        self._grip.clear()

    def _on_thread_exit(self) -> None:
        self._stop_evt.set()
