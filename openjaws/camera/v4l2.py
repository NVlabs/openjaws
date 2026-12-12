# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small Linux camera-control interface using the documented V4L2 kernel ABI.

Streaming and MJPEG decoding belong to OpenCV. These ioctls only enumerate
formats/sizes and access integer controls, without opening a streaming handle.
ABI reference: https://www.kernel.org/doc/html/latest/userspace-api/media/v4l/
The request layout below is the Linux asm-generic ABI (x86 and ARM).
"""
from __future__ import annotations

import errno
import os
import re
import struct
from contextlib import contextmanager

# Stable control IDs from the V4L2 userspace API; preserve our config names
# regardless of the human-readable labels supplied by a particular driver.
CONTROL_IDS = {
    "brightness": 0x00980900,
    "white_balance_automatic": 0x0098090C,
    "gamma": 0x00980910,
    "gain": 0x00980913,
    "power_line_frequency": 0x00980918,
    "white_balance_temperature": 0x0098091A,
    "auto_exposure": 0x009A0901,
    "exposure_time_absolute": 0x009A0902,
}


@contextmanager
def device_fd(device):
    fd = os.open(f"/dev/video{int(device)}", os.O_RDWR | os.O_NONBLOCK)
    try:
        yield fd
    finally:
        os.close(fd)


def _ioctl(fd, number, buf):
    import fcntl  # Linux only; keep macOS imports independent of this interface.
    request = (3 << 30) | (len(buf) << 16) | (ord("V") << 8) | number
    fcntl.ioctl(fd, request, buf, True)
    return buf


def _enumerate(fd, number, size, prefix):
    index = 0
    while True:
        buf = bytearray(size)
        struct.pack_into("=II", buf, 0, index, prefix)
        try:
            _ioctl(fd, number, buf)
        except OSError as exc:
            if exc.errno == errno.EINVAL:
                return
            raise
        yield buf
        index += 1


def capture_sizes(device):
    """Map capture FOURCC names to their supported discrete or maximum sizes."""
    formats = {}
    with device_fd(device) as fd:
        for fmt in _enumerate(fd, 2, 64, 1):  # ENUM_FMT, VIDEO_CAPTURE
            pixel_format = struct.unpack_from("=I", fmt, 44)[0]
            name = pixel_format.to_bytes(4, "little").decode("ascii", errors="replace")
            sizes = []
            for item in _enumerate(fd, 74, 44, pixel_format):  # ENUM_FRAMESIZES
                kind = struct.unpack_from("=I", item, 8)[0]
                if kind == 1:  # DISCRETE
                    sizes.append(struct.unpack_from("=II", item, 12))
                elif kind in (2, 3):  # CONTINUOUS / STEPWISE
                    _, max_w, _, _, max_h, _ = struct.unpack_from("=6I", item, 12)
                    sizes.append((max_w, max_h))
                    break
            formats[name] = sizes
    return formats


def get_control(fd, control_id):
    buf = bytearray(struct.pack("=Ii", control_id, 0))
    _ioctl(fd, 27, buf)  # G_CTRL
    return struct.unpack_from("=i", buf, 4)[0]


def set_control(fd, name, value):
    control_id = CONTROL_IDS[name]
    _ioctl(fd, 28, bytearray(struct.pack("=Ii", control_id, int(value))))  # S_CTRL
    return get_control(fd, control_id)


def control_info(device):
    """Return readable integer controls, with config name, label and default."""
    names = {value: key for key, value in CONTROL_IDS.items()}
    out = {}
    with device_fd(device) as fd:
        control_id = 0
        while True:
            buf = bytearray(68)
            struct.pack_into("=I", buf, 0, control_id | 0x80000000)  # NEXT_CTRL
            try:
                _ioctl(fd, 36, buf)  # QUERYCTRL
            except OSError as exc:
                if exc.errno == errno.EINVAL:
                    break
                raise
            control_id, kind, raw, _, _, _, default, flags, _, _ = struct.unpack(
                "=II32siiiiI2I", buf)
            if flags & 1 or kind not in (1, 2, 3, 9):  # disabled / non-integer
                continue
            label = raw.split(b"\0", 1)[0].decode(errors="replace")
            name = names.get(control_id, re.sub(r"\W+", "_", label.lower()).strip("_"))
            try:
                value = get_control(fd, control_id)
            except OSError:
                continue
            out[name] = {"label": label, "value": value, "default": default}
    return out
