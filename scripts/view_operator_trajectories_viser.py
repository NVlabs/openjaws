# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare teleoperators: their valid trajectories side by side in one viser scene.

    PYTHONPATH=$PWD .venv/bin/python \
        scripts/view_operator_trajectories_viser.py \
        --datasets data/macbook_slam/blockstacking_ky data/macbook_slam/blockstacking_ad \
        [--per-user 20] [--spacing 1.0] [--port 8101]

One column per operator, offset along x (0 m, 1 m, 2 m, ...). Every trajectory is
ANCHORED at its own first pose, so each column starts at (x_offset, 0, 0) and what
you are comparing is the SHAPE and EXTENT of the motion -- SLAM world origins are
arbitrary per take, so unanchored they would scatter and the comparison would be
meaningless.

Only VALID trajectories: segments kept by `segment_demos_on_jumps.py` MINUS anything
rejected in `_approvals.json`. These are exactly the segments the segment review
ships, so this is a view of the training data, not of the raw captures.

Operator is read from the take name (`blockstacking_karan_*`, `blockstacking_yash_*`,
otherwise the session's own label via --default-user).

ENV: the OpenJaws environment (viser).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

# One hue family per operator; trajectories within a column vary in lightness so
# individual demos stay separable without implying an order between them.
FAMILIES = {
    "karan":   [(120, 200, 255), (0, 138, 222), (0, 95, 160)],
    "yash":    [(160, 235, 60), (118, 185, 0), (75, 120, 0)],
    "adithya": [(255, 190, 120), (235, 130, 40), (165, 85, 20)],
}
FALLBACK = [(200, 200, 210), (150, 150, 160), (110, 110, 120)]


def operator_of(take: str, default: str) -> str:
    low = take.lower()
    for name in ("karan", "yash", "adithya"):
        if name in low:
            return name
    return default


def main() -> None:
    import viser

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", type=Path, nargs="+", required=True)
    ap.add_argument("--backend", default="cuvslam")
    ap.add_argument("--per-user", type=int, default=25,
                    help="max trajectories to draw per operator (default 25)")
    ap.add_argument("--spacing", type=float, default=1.0,
                    help="metres between operator columns (default 1.0)")
    ap.add_argument("--default-user", default="adithya",
                    help="operator for takes whose name carries no operator")
    ap.add_argument("--point-size", type=float, default=0.0022)
    ap.add_argument("--port", type=int, default=8101)
    a = ap.parse_args()

    by_user: dict[str, list] = {}
    for ds in [d.resolve() for d in a.datasets]:
        segs = json.loads((ds / "_demo_segments.json").read_text())
        ap_p = ds / "_approvals.json"
        rejected = set()
        if ap_p.exists():
            rejected = {k for k, v in json.loads(ap_p.read_text())
                        .get("segments", {}).items() if v["status"] == "rejected"}
        for d in segs["demos"]:
            take = d["take"]
            p = ds / f"{take}_rect" / "slam" / a.backend / "poses.npz"
            if not p.exists():
                continue
            T = None
            for si, (s0, e0) in enumerate(d["segments_kept"]):
                if f"{take}|{si}" in rejected:
                    continue
                if T is None:
                    z = np.load(p)
                    T = z["poses"] if "poses" in z else z[z.files[0]]
                seg = T[s0:e0 + 1]
                if len(seg) < 2:
                    continue
                c = (np.linalg.inv(seg[0]) @ seg)[:, :3, 3].astype(np.float32)
                by_user.setdefault(operator_of(take, a.default_user), []).append(
                    {"take": take, "seg": si, "c": c, "n": len(c),
                     "path": float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum())})

    if not by_user:
        raise SystemExit("no valid trajectories found")
    users = sorted(by_user)
    print(f"[ops] {', '.join(f'{u}: {len(by_user[u])} valid' for u in users)}")

    server = viser.ViserServer(port=a.port)
    server.scene.set_up_direction((0.0, 0.0, 1.0))

    rows = ["| operator | valid | shown | median path (m) |", "|---|---:|---:|---:|"]
    for ui, u in enumerate(users):
        trs = by_user[u][: a.per_user]
        off = np.array([a.spacing * ui, 0.0, 0.0], np.float32)
        fam = FAMILIES.get(u, FALLBACK)
        for ti, tr in enumerate(trs):
            col = np.array(fam[ti % len(fam)], np.uint8)
            server.scene.add_point_cloud(
                f"/{u}/{ti:02d}_{tr['take'][-6:]}_s{tr['seg']}",
                tr["c"] + off, np.tile(col[None], (tr["n"], 1)),
                point_size=a.point_size, point_shape="circle")
        # shared start marker for the column
        server.scene.add_point_cloud(f"/{u}/_start", off[None],
                                     np.array([[255, 255, 255]], np.uint8),
                                     point_size=a.point_size * 4, point_shape="circle")
        # name only -- the counts live in the GUI table, and a number floating in
        # the scene just competes with the trajectories for attention
        server.scene.add_label(f"/{u}/_label", u,
                               position=(off[0], 0.0, 0.22))
        med = float(np.median([t["path"] for t in by_user[u]]))
        rows.append(f"| **{u}** | {len(by_user[u])} | {len(trs)} | {med:.3f} |")
        print(f"  x={a.spacing*ui:.1f} m  {u}: showing {len(trs)} of "
              f"{len(by_user[u])}, median path {med:.3f} m")

    server.gui.add_markdown(
        "**Valid trajectories per teleoperator**, one column each, offset "
        f"{a.spacing} m in x. Every trajectory is anchored at its own first pose, "
        "so all start at z=0, y=0 on the column axis and only SHAPE and EXTENT are "
        "being compared.\n\n" + "\n".join(rows) +
        "\n\n*Valid = kept by the jump segmenter, minus anything rejected in review "
        "— i.e. exactly what the segment review ships.*")
    print(f"[ops] open http://localhost:{a.port}")
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()
