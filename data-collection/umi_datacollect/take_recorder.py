# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Take lifecycle: fixed-rate sampling, command queue, status and guarded cancellation."""
from __future__ import annotations

import queue
import re
import shutil
import threading
import time
from pathlib import Path

TAKE_DIR_RE = re.compile(r"^[A-Za-z0-9][\w.-]*_\d{8}_\d{6}(_\d+)?$")


class BaseTakeRecorder(threading.Thread):
    """Command-queue recorder thread. Subclasses supply the storage format.

    Hooks:

    ``_open_take(take)``   create storage; return True on success
    ``_write_frame(f, s)`` persist one synchronized (frame, gripper-state) pair;
                       return False to decline the tick (it is not counted)
    ``_close_take(take, frames)``  finish a saved take; return True if kept
    ``_discard_take(take)``  release storage for a take about to be deleted
    """

    def __init__(self, root_parent, fps: int, grabber, gripper,
                 width: int, height: int):
        super().__init__(daemon=True)
        self.root_parent = Path(root_parent)
        self.fps = int(fps)
        self.grabber = grabber
        self.gripper = gripper
        self.width = int(width)
        self.height = int(height)

        self._cmds: queue.Queue[str] = queue.Queue()
        self._lock = threading.Lock()
        self._take_dir: Path | None = None
        self._saved = 0
        self._status = {"state": "idle", "frames": 0, "elapsed": 0.0,
                        "take_dir": None}

    # ---- owning-thread API ------------------------------------------------

    def submit(self, command: str) -> None:
        self._cmds.put(command)

    def status(self) -> dict:
        with self._lock:
            return dict(self._status, saved=self._saved)

    # ---- hooks (subclass) -------------------------------------------------

    def _open_take(self, take: Path) -> bool:
        raise NotImplementedError

    def _write_frame(self, f: dict, s: dict) -> None:
        raise NotImplementedError

    def _close_take(self, take: Path, frames: int) -> bool:
        raise NotImplementedError

    def _discard_take(self, take: Path) -> None:
        raise NotImplementedError

    def _take_name(self) -> str:
        """Directory name for a new take (without collision suffix)."""
        raise NotImplementedError

    # ---- helpers ----------------------------------------------------------

    def _set_status(self, **kw) -> None:
        with self._lock:
            self._status.update(kw)

    def _new_take_dir(self) -> Path:
        """``<parent>/<stamp>``, suffixed if that already exists.

        The storage hook creates the directory after a free name is selected.
        """
        stamp = self._take_name()
        take = self.root_parent / stamp
        n = 1
        while take.exists():
            take = self.root_parent / f"{stamp}_{n}"
            n += 1
        return take

    def _safe_rmtree(self, take: Path) -> bool:
        """Delete a take directory, but only one we are certain we created.

        Three guards must all hold: the path came from this take's ``start``, it
        sits directly under the session's parent directory, and its name is a
        take stamp. On any mismatch the directory is left alone and its path
        printed — a stray directory is recoverable, a wrongly deleted one is not.
        """
        try:
            if take.parent.resolve() != self.root_parent.resolve():
                raise ValueError(f"not inside {self.root_parent}")
            if not TAKE_DIR_RE.match(take.name):
                raise ValueError(f"name {take.name!r} is not a take stamp")
            if not take.is_dir():
                return True
            # Retry once: a storage layer that still has a writer in flight can
            # put a file back into a directory rmtree has just emptied, and the
            # rmdir then fails with ENOTEMPTY. The formats are expected to have
            # quiesced their writers in ``_discard_take`` before we get here, so
            # this is a backstop, not the mechanism.
            for attempt in range(3):
                try:
                    shutil.rmtree(take)
                    return True
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(0.2)
            return True
        except Exception as e:  # noqa: BLE001
            print(f"\nrefusing to delete {take}: {e}", flush=True)
            return False

    # ---- take lifecycle ---------------------------------------------------

    def _do_start(self) -> bool:
        take = self._new_take_dir()
        try:
            if not self._open_take(take):
                return False
        except Exception as e:  # noqa: BLE001
            print(f"\ncould not create take at {take}: {e}", flush=True)
            return False
        self._take_dir = take
        self._set_status(state="recording", frames=0, elapsed=0.0,
                         take_dir=str(take))
        return True

    def _do_stop(self, frames: int) -> None:
        take = self._take_dir
        if take is None:
            self._set_status(state="idle", frames=0, take_dir=None)
            return

        if frames <= 0:
            # Nothing recorded: drop the empty take rather than leaving a
            # zero-frame directory behind to confuse the next person.
            self._set_status(state="cancelling")
            self._discard_take(take)
            self._safe_rmtree(take)
            self._take_dir = None
            self._set_status(state="idle", frames=0, take_dir=None)
            return

        self._set_status(state="saving", frames=frames)
        try:
            kept = self._close_take(take, frames)
        except Exception as e:  # noqa: BLE001
            # Leave the partial directory on disk: a broken take is more useful
            # than a silently vanished one.
            print(f"\nsaving the take failed: {e}", flush=True)
            kept = False
        if kept:
            with self._lock:
                self._saved += 1
        self._take_dir = None
        self._set_status(state="idle", frames=0, take_dir=str(take))

    def _do_cancel(self, frames: int) -> None:
        take = self._take_dir
        if take is None:
            self._set_status(state="idle", frames=0, take_dir=None)
            return
        self._set_status(state="cancelling", frames=frames)
        self._discard_take(take)
        self._safe_rmtree(take)
        self._take_dir = None
        self._set_status(state="idle", frames=0, take_dir=None)

    # ---- control loop -----------------------------------------------------

    def run(self) -> None:
        period = 1.0 / self.fps
        active = False
        frames = 0
        t0 = 0.0
        next_t = 0.0

        try:
            while True:
                cmd = None
                try:
                    cmd = self._cmds.get_nowait()
                except queue.Empty:
                    pass

                if cmd == "quit":
                    if active or self._take_dir is not None:
                        self._do_cancel(frames)
                    break
                elif cmd == "start":
                    if self._do_start():
                        active = True
                        frames = 0
                        t0 = time.monotonic()
                        next_t = t0 + period
                elif cmd == "stop":
                    active = False
                    self._do_stop(frames)
                    frames = 0
                elif cmd == "cancel":
                    active = False
                    self._do_cancel(frames)
                    frames = 0

                if not active:
                    time.sleep(0.005)
                    continue

                now = time.monotonic()
                if now < next_t:
                    time.sleep(min(0.005, next_t - now))
                    continue
                next_t += period


                f = self.grabber.latest()
                s = self.gripper.get_state()
                if f is None or s is None:
                    continue    # warm-up / transient — never write a half frame

                try:
                    # A storage layer may decline a tick — the SLAM recorder
                    # drops a frame the camera has not refreshed, rather than
                    # writing a duplicate timestamp.
                    if self._write_frame(f, s) is not False:
                        frames += 1
                except Exception as e:  # noqa: BLE001
                    print(f"\nwriting a frame failed: {e}", flush=True)
                st = {"state": "recording", "frames": frames,
                      "elapsed": now - t0}
                self._set_status(**st)
        finally:
            self._on_thread_exit()
            self._set_status(state="idle")

    def _on_thread_exit(self) -> None:
        """Last-resort cleanup on thread teardown. Override if needed."""
