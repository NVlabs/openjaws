# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Overlay the UNCUT demos of a session in one common frame.

    PYTHONPATH=$PWD .venv/bin/python \
        scripts/view_uncut_trajectories_viser.py \
        --dataset data/macbook_slam/pnp_macncheese [--limit 20] [--port 8104]

Only demos that `segment_demos_on_jumps.py` did NOT cut -- one segment spanning the
whole take, i.e. `n_jumps == 0`. Those are the takes cuVSLAM tracked end to end, so
they are the cleanest available read on what the task motion actually looks like,
uncontaminated by any coordinate-frame restart.

OVERLAID, not columned (that is `view_operator_trajectories_viser.py`'s job): the
question here is whether the demos agree with each other, and that is only legible
when they share an origin.

Every trajectory is ANCHORED at its own first pose. SLAM world origins are arbitrary
per take, so unanchored they scatter across the scene and the overlay says nothing.
What remains comparable after anchoring is SHAPE and EXTENT -- not absolute placement,
which was never comparable to begin with.

Drawn as straight LINE SEGMENTS between consecutive poses, deliberately not
`add_spline_catmull_rom`: a spline INTERPOLATES, rounding corners and overshooting, so
the drawn curve stops being the data. `dots` overlays the raw samples, whose SPACING
is the signal -- even spacing is steady motion, a cluster is a dwell.

ENV: the OpenJaws environment (viser).
"""
from __future__ import annotations

import argparse
import colorsys
import json
from pathlib import Path

import numpy as np


def distinct_colours(n: int) -> np.ndarray:
    """n maximally-separated hues at fixed S/V, so no demo reads as 'first'."""
    return np.array([[int(255 * c) for c in colorsys.hsv_to_rgb(i / max(n, 1), 0.72, 0.98)]
                     for i in range(n)], np.uint8)


def polyline(pos: np.ndarray) -> np.ndarray:
    """(P,3) path -> (P-1,2,3) segment pairs for add_line_segments."""
    return np.stack([pos[:-1], pos[1:]], axis=1).astype(np.float32)


def main() -> None:
    import viser

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--backend", default="cuvslam")
    ap.add_argument("--limit", type=int, default=20,
                    help="max uncut demos to draw (default 20)")
    ap.add_argument("--port", type=int, default=8104)
    ap.add_argument("--point-size", type=float, default=0.0022)
    a = ap.parse_args()

    ds = a.dataset.resolve()
    segs = json.loads((ds / "_demo_segments.json").read_text())

    # "uncut" == the segmenter found no jump at all, so segments_all is the whole
    # take.  Checking n_jumps rather than len(segments_all) also excludes a demo
    # whose only jump produced a dropped offcut.
    uncut = [d for d in segs["demos"] if d["n_jumps"] == 0]
    n_total = len(uncut)

    trs = []
    for d in uncut[: a.limit]:
        take = d["take"]
        p = ds / f"{take}_rect" / "slam" / a.backend / "poses.npz"
        if not p.exists():
            continue
        z = np.load(p)
        T = z["poses"] if "poses" in z else z[z.files[0]]
        c = (np.linalg.inv(T[0]) @ T)[:, :3, 3].astype(np.float32)
        trs.append({"take": take, "c": c, "n": len(c),
                    "path": float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum()),
                    "extent": float(np.linalg.norm(c.max(0) - c.min(0)))})
    if not trs:
        raise SystemExit(f"no uncut demos with {a.backend} poses under {ds}")

    paths = np.array([t["path"] for t in trs])
    print(f"[uncut] {len(trs)} of {n_total} uncut demo(s) drawn "
          f"({segs['n_demos']} demos in session)")
    print(f"[uncut] path length  median {np.median(paths):.3f} m  "
          f"min {paths.min():.3f}  max {paths.max():.3f}")

    server = viser.ViserServer(port=a.port)
    server.scene.set_up_direction((0.0, 0.0, 1.0))
    cols = distinct_colours(len(trs))

    line_h, dot_h = [], []
    for i, tr in enumerate(trs):
        col = tuple(int(v) for v in cols[i])
        line_h.append(server.scene.add_line_segments(
            f"/t{i:02d}/line", points=polyline(tr["c"]),
            colors=col, line_width=2.5))
        dot_h.append(server.scene.add_point_cloud(
            f"/t{i:02d}/dots", tr["c"],
            np.tile(cols[i][None], (tr["n"], 1)),
            point_size=a.point_size, point_shape="circle", visible=False))
    # Every trajectory is anchored here, so one marker serves all of them.
    server.scene.add_icosphere("/_origin", radius=0.008,
                               color=(1.0, 1.0, 1.0), position=(0.0, 0.0, 0.0))

    with server.gui.add_folder("uncut demos"):
        server.gui.add_markdown(
            f"**{len(trs)} / {n_total}** uncut · **{segs['n_demos']}** demos total\n\n"
            f"median path **{np.median(paths):.3f} m** "
            f"(min {paths.min():.3f}, max {paths.max():.3f})\n\n"
            "anchored at each demo's own first pose")
        g_dots = server.gui.add_checkbox("dots (raw samples)", False)
        g_lines = server.gui.add_checkbox("lines", True)

    @g_dots.on_update
    def _(_) -> None:
        for h in dot_h:
            h.visible = g_dots.value

    @g_lines.on_update
    def _(_) -> None:
        for h in line_h:
            h.visible = g_lines.value

    with server.gui.add_folder("per demo"):
        for i, tr in enumerate(trs):
            cb = server.gui.add_checkbox(
                f"{tr['take'][-6:]}  {tr['path']:.2f} m  {tr['n']}f", True)

            @cb.on_update
            def _(_, i=i, cb=cb) -> None:
                line_h[i].visible = cb.value and g_lines.value
                dot_h[i].visible = cb.value and g_dots.value

    print(f"[uncut] serving on :{a.port}")
    import time
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()
