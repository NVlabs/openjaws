# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hardware-free PNG writer checks: save, cancel, empty take and synchronization."""
from __future__ import annotations
import json
import tempfile
import threading
import time
from pathlib import Path
import numpy as np
from PIL import Image
from umi_datacollect.demo_gripper import DemoGripper
from umi_datacollect.slam_recorder import SlamTakeRecorder

W, H, FPS = 160, 120, 30

class FakeGrabber(threading.Thread):
    """Stand-in for LatestStereoFrame: a moving gradient, fresh timestamps."""

    def __init__(self):
        super().__init__(daemon=True)
        self._lock = threading.Lock()
        self._latest = None
        self._running = True

    def run(self):
        i = 0
        while self._running:
            base = np.full((H, W, 3), (i * 7) % 255, dtype=np.uint8)
            rec = {"left": base, "right": (base + 40) % 255,
                   "timestamp_ns": time.time_ns()}
            with self._lock:
                self._latest = rec
            i += 1
            time.sleep(1.0 / FPS)

    def latest(self):
        with self._lock:
            return self._latest

    def close(self):
        self._running = False

CALIB = {
    "model": "fisheye",
    "left": {"model": "fisheye", "image_size": [W, H],
             "K": [[100.0, 0, W / 2], [0, 100.0, H / 2], [0, 0, 1]],
             "dist": [0.01, -0.002, 0.0, 0.0]},
    "right": {"model": "fisheye", "image_size": [W, H],
              "K": [[100.0, 0, W / 2], [0, 100.0, H / 2], [0, 0, 1]],
              "dist": [0.01, -0.002, 0.0, 0.0]},
    "stereo": {"R": np.eye(3).tolist(), "T": [[-60.44], [0], [0]],
               "baseline_mm": 60.44},
}


def wait_for(rec, predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate(rec.status()):
            return
        time.sleep(0.01)
    raise AssertionError(f"Recorder timed out: {rec.status()}")


def main():
    with tempfile.TemporaryDirectory(prefix="openjaws_png_") as tmp:
        base = Path(tmp)
        calibration = base / "stereo.json"
        calibration.write_text(json.dumps(CALIB))
        root = base / "capture"
        root.mkdir()
        grabber, gripper = FakeGrabber(), DemoGripper()
        grabber.start()
        gripper.start()
        time.sleep(0.2)
        rec = SlamTakeRecorder(root, "capture", FPS, grabber, gripper, W, H,
                               calibration=str(calibration), writer_threads=2)
        rec.start()
        try:
            rec.submit("start")
            wait_for(rec, lambda s: s["frames"] >= 15)
            rec.submit("stop")
            wait_for(rec, lambda s: s["saved"] == 1)
            take = next(root.iterdir())
            left, right = sorted((take/"left").glob("*.png")), sorted((take/"right").glob("*.png"))
            assert len(left) == len(right) >= 15
            meta = np.load(take/"meta.npz")
            grip = np.load(take/"gripper.npz")
            ts = meta["timestamp_ns"]
            assert len(ts) == len(left) and np.all(np.diff(ts) > 0)
            assert all(len(grip[key]) == len(ts) for key in ["pos", "load", "goal", "t_ns", "cam_ts_ns"])
            np.testing.assert_array_equal(grip["cam_ts_ns"], ts)
            assert not np.array_equal(grip["goal"], grip["pos"])
            assert Image.open(left[0]).size == (W, H)
            assert not list(take.glob("*.csv")) and not list(take.glob("*.mkv"))
            index = json.loads((take/"frames_index.json").read_text())
            assert index["intrinsics_file"] == "intrinsics.json"
            assert (take/index["intrinsics_file"]).is_file()
            rec.submit("start")
            wait_for(rec, lambda s: s["state"] == "recording" and s["frames"] > 0)
            rec.submit("cancel")
            wait_for(rec, lambda s: s["state"] == "idle")
            assert len(list(root.iterdir())) == 1
            rec.submit("start")
            rec.submit("stop")
            time.sleep(0.15)
            wait_for(rec, lambda s: s["state"] == "idle")
            assert len(list(root.iterdir())) == 1
        finally:
            rec.submit("quit"); rec.join(10)
            gripper.submit("quit"); gripper.join(5)
            grabber.close(); grabber.join(5)
        assert not rec.is_alive()
        # A frozen camera must not generate duplicate timestamps.
        direct = SlamTakeRecorder(root, "frozen", FPS, None, None, W, H,
                                  calibration=str(calibration), writer_threads=1)
        try:
            assert direct._do_start()
            frame = {"left": np.zeros((H,W,3),np.uint8),
                     "right": np.zeros((H,W,3),np.uint8), "timestamp_ns": 100}
            state = {"pos": 123, "load": 7, "goal": 456, "ts": 1}
            assert direct._write_frame(frame, state)
            assert not direct._write_frame(frame, state)
            frame = dict(frame, timestamp_ns=200)
            assert direct._write_frame(frame, state)
            direct._do_stop(2)
            assert direct.status()["saved"] == 1
        finally:
            direct._on_thread_exit()
            for worker in direct._writers:
                worker.join(2)
        # Storage errors must not mark a partial take as successfully saved.
        from unittest.mock import patch
        def fail_write(*args):
            raise OSError("injected storage failure")
        with patch.object(SlamTakeRecorder, "_png_writer", return_value=fail_write):
            broken = SlamTakeRecorder(root, "broken", FPS, None, None, W, H,
                                      calibration=str(calibration), writer_threads=1)
            try:
                assert broken._do_start()
                partial = broken._take_dir
                assert broken._write_frame(frame, state)
                broken._do_stop(1)
                assert broken.status()["saved"] == 0 and partial.is_dir()
            finally:
                broken._on_thread_exit()
                for worker in broken._writers:
                    worker.join(2)
        print("Duplicate frame rejection and failed-write preservation passed")
        print("PNG save/cancel/empty take, image counts, timestamps and gripper synchronization passed")


if __name__ == "__main__":
    main()
