# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Watch the KY-023 button for 20 s and report every transition.

The double-tap record control needs a press->release EDGE. If the value never
changes, no polarity flag can help: --invert-button swaps which level means
"pressed", it cannot manufacture a transition. This tells the two cases apart.

Note OpenRBBus already decodes the switch as active-LOW
(``joy_btn = (raw == 0)``), so ``joy_btn=True`` means "pressed" as far as every
consumer is concerned -- including the preflight line that reads ``btn=pressed``.

    uv run --directory data-collection python scripts/probe_gripper_button.py $PORT
"""
import sys, time
from collections import Counter
from openjaws.dynamixel.openrb import OpenRBBus

dev = sys.argv[1]
bus = OpenRBBus(dev, 115200)
print(f"connecting to {dev} (Arduino reset ~2 s)...")
bus.connect()
print("PRESS AND RELEASE THE BUTTON A FEW TIMES — watching for 20 s\n")

seen, trans, prev, n = Counter(), 0, None, 0
t0 = time.monotonic()
while time.monotonic() - t0 < 20.0:
    s = bus.get_sensor()
    if s is not None:
        n += 1
        v = int(s.joy_btn)
        seen[v] += 1
        if prev is not None and v != prev:
            trans += 1
            print(f"  t={time.monotonic()-t0:5.2f}s  joy_btn {prev} -> {v}"
                  f"   joy=({s.joy_x},{s.joy_y})")
        prev = v
    time.sleep(0.01)

print(f"\nsamples: {n}   joy_btn values seen: {dict(seen)}   transitions: {trans}")
if trans == 0:
    print("STUCK — the button value never changed. No edge means no tap can "
          "ever be detected, whatever --invert-button is set to.")
bus.disconnect()
