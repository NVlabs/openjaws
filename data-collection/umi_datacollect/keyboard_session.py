# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keyboard record-control state machine + colour-coded terminal UI.

Single keypresses, no Enter:

    a   start recording          (ARMED  -> RECORDING, green)
    s   stop and save the take   (RECORDING -> SAVING, cyan -> ARMED)
    c   cancel the take          (RECORDING -> CANCELLED, red -> ARMED)
    q   quit                     (ARMED -> QUITTING, magenta)

Each state has its own colour so the operator can read the recorder's state from
across the room. By default the keyboard — not the KY-023 button — drives
recording, because on the gripper the button *is* the open/close input
(held = CLOSE); the two would otherwise fight over the same switch.

``button=`` overrides that: a DOUBLE TAP stands in for ``a`` when armed and for
``s`` while recording, so a take can be started and saved without the keyboard.
``c`` and ``q`` stay on the keyboard, and ``a``/``s`` keep working as a fallback.

Two taps, not one, because on a gripper in DISCRETE mode this switch is also
the open/close input: single presses happen constantly during a demo, so a
one-tap trigger fires on ordinary gripper use. A deliberate double tap does not
occur by accident.

``can_start`` gates BOTH, and is sampled at the FIRST PRESS rather than at the
trigger. Pressing the button already commands the finger closed, so by release
the gripper has left OPEN and a gate evaluated then would reject every tap —
which is exactly what made the single-tap version unreliable.

Gating the save too is deliberate: mid-demo the operator taps this switch to
grasp, and two grasps inside the double-tap window would otherwise end the take.
Requiring the finger to be parked at OPEN means a save can only be triggered
between manipulations, not during one. ``s`` remains unconditional.

``select`` gives a single-threaded loop that both renders at ~30 Hz and reads
keys, so the terminal is only ever touched from one thread.
"""
from __future__ import annotations

import select
import sys
import termios
import time
import tty
from pathlib import Path

from umi_datacollect import term

UI_HZ = 30.0


def _bar(frac: float, width: int = 12, fill: str = "█", empty: str = "·") -> str:
    frac = max(0.0, min(1.0, frac))
    n = int(round(frac * width))
    return fill * n + empty * (width - n)


class KeyboardSession:
    """Keyboard/button control for one PNG recording session."""

    def __init__(self, recorder, label: str, *,
                 button=None, can_start=None, tap_max_s: float = 1.0,
                 double_max_s: float = 3.0):
        self._rec = recorder
        self._label = label
        # Zero-arg callable -> True while the switch is held, or None to leave
        # recording on the keyboard alone. Fires on RELEASE, not on press, so
        # the hold duration can be measured and a clamp distinguished from a tap.
        self._button = button
        self._can_start = can_start
        self._tap_max = float(tap_max_s)        # longer press = a clamp
        self._double_max = float(double_max_s)  # first release -> second release
        self._btn_prev = False
        self._btn_down_t = None
        self._taps: list[float] = []            # release times of short presses
        self._open_at_press = True
        self._state = "ARMED"
        self._quit_requested = False
        self._saving_interrupts = 0
        # frame count / saved-take count captured at the moment a take ends,
        # because the recorder resets them as it returns to idle.
        self._pending_frames = 0
        self._saved_before = 0


    # ---- rendering --------------------------------------------------------

    def _line(self, body: str, color) -> str:
        st = self._rec.status()
        head = f"{self._label} | takes {st.get('saved', 0):03d} | "
        return color(head + body)

    @staticmethod
    def _clear() -> str:
        """Return to column 0 and erase to end of line.

        A fixed run of trailing spaces is not enough — the status line changes
        length constantly, and any longer previous line bleeds through as
        trailing garbage. ``\\033[K`` erases whatever is actually there.
        """
        return "\r\033[K"

    def _render(self, body: str, color) -> None:
        sys.stdout.write(self._clear() + self._line(body, color))
        sys.stdout.flush()

    def _flash(self, body: str, color) -> None:
        """Print a permanent line: the session leaves an audit trail."""
        sys.stdout.write(self._clear() + self._line(body, color) + "\n")
        sys.stdout.flush()

    def _note(self, msg: str) -> None:
        """Explain an ignored keypress instead of silently swallowing it."""
        sys.stdout.write(self._clear() + term.grey(f"  ({msg})") + "\n")
        sys.stdout.flush()

    # ---- input ------------------------------------------------------------

    def _button_key(self) -> str | None:
        """Synthesise ``a`` from a DOUBLE TAP of the gripper button.

        ``a`` when armed, ``s`` while recording. Cancel stays keyboard-only: it
        discards a take, and a stray sequence should never be able to lose one.

        Each tap is timed on release -- a press held past ``tap_max_s`` is the
        operator clamping, not asking to record, and it resets the sequence.
        """
        if self._button is None:
            return None
        try:
            now = bool(self._button())
        except Exception:  # noqa: BLE001 - a flaky read must not kill the UI
            return None
        prev, self._btn_prev = self._btn_prev, now
        t = time.monotonic()

        if now and not prev:                     # pressed
            self._btn_down_t = t
            if not self._taps:
                # Sample readiness BEFORE the press drives the finger anywhere.
                self._open_at_press = (self._can_start is None
                                       or bool(self._can_start()))
            return None
        if not (prev and not now):               # no release this tick
            return None

        held = t - (self._btn_down_t if self._btn_down_t is not None else t)
        self._btn_down_t = None
        if held > self._tap_max:
            self._taps.clear()                   # a clamp cancels any sequence
            return None

        self._taps = [x for x in self._taps if t - x <= self._double_max]
        self._taps.append(t)
        if len(self._taps) < 2:
            return None                          # first tap: wait for the second
        self._taps.clear()

        if self._state == "ARMED":
            want = "a"
        elif self._state == "RECORDING":
            want = "s"
        else:
            return None                          # SAVING/QUITTING: ignore
        if not self._open_at_press:
            verb = "start" if want == "a" else "save"
            self._note(f"double tap ignored — open the gripper fully to {verb} "
                       f"(or press '{want}')")
            return None
        return want

    def _read_key(self, timeout: float) -> str | None:
        try:
            ready, _, _ = select.select([sys.stdin], [], [], timeout)
        except (OSError, ValueError):
            return None
        if not ready:
            return None
        ch = sys.stdin.read(1)
        return ch.lower() if ch else None

    # ---- main loop --------------------------------------------------------

    def run(self) -> None:
        if not sys.stdin.isatty():
            raise RuntimeError("The PNG collector needs an interactive terminal "
                               "(a/s/c/q are single keypresses)")
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)   # leaves ISIG on, so Ctrl-C still interrupts
            self._loop()
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
            sys.stdout.write("\n")
            sys.stdout.flush()

    def _loop(self) -> None:
        period = 1.0 / UI_HZ
        while True:
            try:
                key = self._read_key(period)
                if key is None:
                    key = self._button_key()
            except KeyboardInterrupt:
                key = None
                if not self._handle_sigint():
                    return
            else:
                try:
                    if self._step(key):
                        return
                except KeyboardInterrupt:
                    if not self._handle_sigint():
                        return

    def _handle_sigint(self) -> bool:
        """Ctrl-C. Returns False when the session should exit."""
        if self._state == "RECORDING":
            self._flash("✗ CANCELLED (Ctrl-C) — take discarded", term.red)
            self._rec.submit("cancel")
            self._state = "QUITTING"
            return False
        if self._state == "SAVING":
            self._saving_interrupts += 1
            if self._saving_interrupts == 1:
                self._note("Ctrl-C ignored while saving — interrupting PNG writes "
                           "in flight corrupts the take; press again to force")
                return True
            st = self._rec.status()
            self._flash(f"⚠ ABORTED during save — partial take left at "
                        f"{st.get('take_dir')}", term.red)
            return False
        return False

    def _step(self, key: str | None) -> bool:
        """One UI tick. Returns True when the session is finished."""
        st = self._rec.status()
        rec_state = st.get("state", "idle")

        if self._state == "ARMED":
            if key == "a":
                self._rec.submit("start")
                self._state = "RECORDING"
            elif key == "q":
                self._state = "QUITTING"
                self._render("⏻ QUITTING — finishing up", term.magenta)
                return True
            elif key in ("s", "c"):
                self._note("not recording — press [a] to start")
            else:
                self._render("⬤ ARMED — [a] record  [q] quit", term.yellow)

        elif self._state == "RECORDING":
            if key == "s":
                self._pending_frames = st.get("frames", 0)
                self._saved_before = st.get("saved", 0)
                self._rec.submit("stop")
                self._state = "SAVING"
                self._saving_interrupts = 0
            elif key == "c":
                self._pending_frames = st.get("frames", 0)
                self._rec.submit("cancel")
                self._state = "CANCELLING"
            elif key == "a":
                self._note("already recording — [s] save or [c] cancel")
            elif key == "q":
                self._note("press [s] to save or [c] to cancel this take first")
            else:
                frames = st.get("frames", 0)
                elapsed = st.get("elapsed", 0.0)
                fps = frames / elapsed if elapsed > 0 else 0.0
                self._render(
                    f"● REC  frames={frames:<5d} {elapsed:5.1f}s {fps:4.1f} fps  "
                    f"[{_bar((elapsed % 10.0) / 10.0)}]  ([s] save  [c] cancel)",
                    term.green)

        elif self._state == "SAVING":
            if key in ("a", "c", "s"):
                self._note("still saving — wait for the PNG writes to finish")
            elif key == "q":
                self._quit_requested = True
                self._note("quit queued — will exit once the save completes")
            if rec_state == "idle":
                saved_ok = st.get("saved", 0) > self._saved_before
                if saved_ok:
                    name = Path(st.get("take_dir") or "?").name
                    self._flash(f"✓ SAVED {self._pending_frames} frames → {name}",
                                term.green)
                elif self._pending_frames == 0:
                    self._flash("✗ empty take — nothing saved", term.red)
                else:
                    self._flash("✗ SAVE FAILED — see the error above; the "
                                "partial take was left on disk", term.red)
                self._state = "ARMED"
                if self._quit_requested:
                    return True
            else:
                self._render(
                    f"⏳ SAVING {self._pending_frames} frames — flushing PNG writes, "
                    f"do not interrupt", term.cyan)

        elif self._state == "CANCELLING":
            if rec_state == "idle":
                self._flash(f"✗ CANCELLED — {self._pending_frames} frames "
                            f"discarded, take dir removed", term.red)
                self._state = "ARMED"
            else:
                self._render("✗ cancelling — discarding take", term.red)

        return False
