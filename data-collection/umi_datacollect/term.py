# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tiny ANSI colour helpers shared by the preflight check and the session UI.

Colour is a real signal in this tool (the operator reads recording state off the
line colour from across the room), so it gets one honest implementation instead
of two sets of escape codes drifting apart. ``set_enabled`` is called once at
startup; when disabled — ``--no-color`` or a non-tty stdout — every helper is the
identity function and piping the script to a file yields clean text.
"""
from __future__ import annotations

import sys

RESET = "\033[0m"
YELLOW = "\033[93m"
GREEN = "\033[92m"
RED = "\033[91m"
CYAN = "\033[96m"
MAGENTA = "\033[95m"
GREY = "\033[90m"
BOLD = "\033[1m"

_enabled = True


def set_enabled(enabled: bool) -> None:
    global _enabled
    _enabled = bool(enabled)


def supported() -> bool:
    """True when stdout is a terminal that can render colour."""
    return sys.stdout.isatty()


def paint(text: str, color: str) -> str:
    return f"{color}{text}{RESET}" if _enabled else text


def green(t: str) -> str:
    return paint(t, GREEN)


def red(t: str) -> str:
    return paint(t, RED)


def yellow(t: str) -> str:
    return paint(t, YELLOW)


def cyan(t: str) -> str:
    return paint(t, CYAN)


def magenta(t: str) -> str:
    return paint(t, MAGENTA)


def blue(t: str) -> str:
    return paint(t, "94")


def grey(t: str) -> str:
    return paint(t, GREY)
