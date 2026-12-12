# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Viser viewer for stereo cuVSLAM trajectories and PNG camera frames."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

FRUSTUM_COLOR = (118, 185, 0)   # cuVSLAM green — the current-pose frustum
KEYFRAME_COLOR = (110, 110, 120)  # dark grey: recessive, so the moving frustum reads
                                  # as the subject and the dots as the annotation


def _load_poses(rec: Path, backend: str) -> np.ndarray:
    p = rec / "slam" / backend / "poses.npz"
    if not p.exists():
        avail = sorted(q.parent.name for q in (rec / "slam").glob("*/poses.npz")) \
            if (rec / "slam").is_dir() else []
        raise SystemExit(f"no poses at {p}"
                         + (f"\n  available backends: {', '.join(avail)}" if avail
                            else "\n  run scripts/run_slam_poses.sh first"))
    d = np.load(p)
    key = "poses" if "poses" in d else d.files[0]
    T = d[key]
    if T.ndim != 3 or T.shape[-2:] != (4, 4):
        raise SystemExit(f"{p}: expected (N,4,4), got {T.shape}")
    return T


def _multi(a, recs):
    """All demos at once: every trajectory in one world, one demo highlighted.

    Each take's SLAM world origin is arbitrary and mutually incomparable, so the
    trajectories are ANCHORED at their own first pose before drawing -- otherwise
    they land in unrelated frames and the overlay says nothing. That makes this a
    comparison of SHAPE and EXTENT across demos, which is the question worth asking
    of a 46-take session ("are they all doing roughly the same motion, and did any
    reconstruction blow up?").
    """
    import cv2
    import viser
    import viser.transforms as vtf

    # Verdicts from scripts/filter_demo_step_jumps.py, if it has been run. Read
    # rather than recomputed so the viewer, the filter and the exporter cannot
    # disagree about which demos are in.
    verdict = {}
    for cand in {r.parent / "_demo_filter.json" for r in recs}:
        if cand.exists():
            j = json.loads(cand.read_text())
            for d in j.get("demos", []):
                verdict[d["take"]] = d
            print(f"[view] filter: {j.get('n_accepted')} accepted / "
                  f"{j.get('n_rejected')} rejected  (>{j.get('threshold_m')} m step)")

    demos = {}
    for rec in recs:
        try:
            T = _load_poses(rec, a.backend)
        except SystemExit as e:
            print(f"[view] skip {rec.name}: {e}")
            continue
        A = np.linalg.inv(T[0]) @ T                    # anchor at first pose
        c = A[:, :3, 3]
        step = np.linalg.norm(np.diff(c, axis=0), axis=1) if len(c) > 1 else np.zeros(1)
        v = verdict.get(rec.name[:-len("_rect")] if rec.name.endswith("_rect")
                        else rec.name)
        demos[rec.name] = {
            "rec": rec, "T": T, "c": c.astype(np.float32), "verdict": v,
            "left": sorted((rec / "left").glob("*.png")),
            "right": sorted((rec / "right").glob("*.png")),
            "path": float(step.sum()),
            "extent": float(np.linalg.norm(c - c.mean(0), axis=1).max()),
            "max_step_mm": float(1000 * step.max()),
        }
    if not demos:
        raise SystemExit("no loadable poses")
    names = list(demos)
    print(f"[view] {len(names)} demo(s)")

    server = viser.ViserServer(port=a.port)
    server.scene.set_up_direction((0.0, 0.0, 1.0))
    server.scene.add_frame("/world", axes_length=0.05, axes_radius=0.002)

    # ONE trajectory drawn at a time. Overlaying 40+ anchored trajectories makes a
    # ball of dots in which no individual shape is legible; stepping through them
    # is what actually lets you inspect each demo.
    ACCEPT = (118, 185, 0)      # green
    REJECT = (210, 43, 43)      # red
    UNKNOWN = (140, 140, 150)   # no filter verdict available

    def colour_of(d):
        if d["verdict"] is None:
            return UNKNOWN
        return ACCEPT if d["verdict"]["accepted"] else REJECT

    hi = server.scene.add_point_cloud("/hi", demos[names[0]]["c"],
                                      np.tile(np.array(colour_of(demos[names[0]]),
                                                       np.uint8)[None],
                                              (len(demos[names[0]]["c"]), 1)),
                                      point_size=a.keyframe_size * 1.7,
                                      point_shape="circle")
    start = server.scene.add_point_cloud("/hi_start", demos[names[0]]["c"][:1],
                                         np.array([[255, 90, 90]], np.uint8),
                                         point_size=a.keyframe_size * 3.0,
                                         point_shape="circle")
    with server.gui.add_folder("Demos"):
        g_demo = server.gui.add_dropdown("demo", tuple(names),
                                         initial_value=names[0])
        b_prev = server.gui.add_button("< prev")
        b_next = server.gui.add_button("next >")
        readout = server.gui.add_markdown("")
    with server.gui.add_folder("Playback"):
        play = server.gui.add_checkbox("play", False)
        t_slider = server.gui.add_slider("frame", min=0, max=1, step=1,
                                         initial_value=0)
        speed = server.gui.add_slider("speed", min=0.1, max=4.0, step=0.1,
                                      initial_value=1.0)
    with server.gui.add_folder("Stereo frames"):
        img_l = server.gui.add_image(np.zeros((10, 10, 3), np.uint8), label="left")
        img_r = server.gui.add_image(np.zeros((10, 10, 3), np.uint8), label="right")

    cur = server.scene.add_frame("/cur", axes_length=0.03, axes_radius=0.0018)
    cur_f = server.scene.add_camera_frustum("/cur_frustum", fov=1.0, aspect=4 / 3,
                                            scale=a.frustum_scale, color=(255, 255, 255))

    def _read(paths, k, width=440):
        if k >= len(paths):
            return None
        im = cv2.imread(str(paths[k]))
        if im is None:
            return None
        h = int(im.shape[0] * width / im.shape[1])
        return cv2.cvtColor(cv2.resize(im, (width, h)), cv2.COLOR_BGR2RGB)

    state = {"i": -1}

    def show_frame(i: int) -> None:
        d = demos[g_demo.value]
        n = len(d["c"])
        i = max(0, min(i, n - 1))
        if i == state["i"]:
            return
        state["i"] = i
        R = vtf.SO3.from_matrix(d["T"][i][:3, :3])
        # anchored frame: the drawn cloud is inv(T0) @ T, so the marker must use the
        # same transform or it floats away from its own trajectory
        A = np.linalg.inv(d["T"][0]) @ d["T"][i]
        Ra = vtf.SO3.from_matrix(A[:3, :3])
        cur.wxyz, cur.position = Ra.wxyz, A[:3, 3]
        cur_f.wxyz, cur_f.position = Ra.wxyz, A[:3, 3]
        # poses may be sparser than frames; map proportionally and say so
        L, Rt = d["left"], d["right"]
        k = int(round(i * (len(L) - 1) / max(1, n - 1))) if L else 0
        li, ri = _read(L, k), _read(Rt, k)
        if li is not None:
            img_l.image = li
        if ri is not None:
            img_r.image = ri

    # A blown-up reconstruction is the thing to catch in a batch this size, so the
    # table is sorted by path length with the outliers visible at a glance.
    rows = ["| demo | poses | path (m) | extent (m) | max step (mm) |", "|---|---:|---:|---:|---:|"]
    for nm in sorted(names, key=lambda k: -demos[k]["path"]):
        d = demos[nm]
        rows.append(f"| {nm[-6:]} | {len(d['c'])} | {d['path']:.3f} | "
                    f"{d['extent']:.3f} | {d['max_step_mm']:.0f} |")
    server.gui.add_markdown("\n".join(rows))

    def pick(_=None):
        d = demos[g_demo.value]
        col = colour_of(d)
        hi.points = d["c"]
        hi.colors = np.tile(np.array(col, np.uint8)[None], (len(d["c"]), 1))
        start.points = d["c"][:1]
        i = names.index(g_demo.value)
        v = d["verdict"]
        if v is None:
            head = "### ⚪ NO VERDICT (filter not run)"
        elif v["accepted"]:
            head = "### 🟢 ACCEPTED"
        else:
            head = (f"### 🔴 REJECTED — {v['n_violations']} step(s) over threshold, "
                    f"max {100*v['max_step_m']:.1f} cm")
        readout.content = (
            f"{head}\n\n**{g_demo.value}**  ({i+1}/{len(names)})\n\n"
            f"{len(d['c'])} poses · path {d['path']:.3f} m · "
            f"extent {d['extent']:.3f} m · max step {d['max_step_mm']:.0f} mm"
            + ("" if d["left"] else "\n\n*(no left/ images — poses only)*"))
        t_slider.max = max(1, len(d["c"]) - 1)
        t_slider.value = 0
        state["i"] = -1
        show_frame(0)

    def step(delta: int):
        def _(_evt=None):
            i = (names.index(g_demo.value) + delta) % len(names)
            g_demo.value = names[i]          # fires on_update -> pick()
        return _

    g_demo.on_update(pick)
    b_prev.on_click(step(-1))
    b_next.on_click(step(+1))
    t_slider.on_update(lambda _=None: show_frame(int(t_slider.value)))
    pick()
    print(f"[view] open http://localhost:{a.port}")
    while True:
        if play.value:
            n = len(demos[g_demo.value]["c"])
            t_slider.value = (int(t_slider.value) + 1) % n
        time.sleep(1.0 / max(0.1, a.fps * speed.value))


def main() -> None:
    import cv2
    import viser
    import viser.transforms as vtf

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recording", type=Path, nargs="*", default=[],
                    help="one or more *_rect recordings")
    ap.add_argument("--dataset", type=Path, default=None,
                    help="a session folder; loads every <take>_rect inside it")
    ap.add_argument("--backend", default="cuvslam")
    ap.add_argument("--fps", type=float, default=20.0, help="playback rate")
    ap.add_argument("--img-width", type=int, default=440)
    ap.add_argument("--frustum-scale", type=float, default=0.015,
                    help="size of the current-frame camera frustum (default 0.015)")
    ap.add_argument("--keyframe-size", type=float, default=0.0025,
                    help="radius of the per-pose keyframe dots, metres (default 0.0025)")
    ap.add_argument("--port", type=int, default=8094)
    a = ap.parse_args()

    recs = [r.resolve() for r in a.recording]
    if a.dataset:
        # A leading underscore marks a non-data dir (e.g. _excluded/ holding takes
        # removed for implausible extent). Never walk into one.
        tops = [p for p in a.dataset.iterdir()
                if p.is_dir() and not p.name.startswith("_")]
        recs += sorted(p.resolve() for p in tops if p.name.endswith("_rect")
                       and (p / "slam" / a.backend / "poses.npz").exists())
        # also the <take>_results/<take>_rect layout the eval pipeline writes
        recs += sorted(q.resolve() for p in tops
                       for q in p.glob("*_rect")
                       if (q / "slam" / a.backend / "poses.npz").exists())
    recs = list(dict.fromkeys(recs))
    if not recs:
        raise SystemExit("no recordings (pass --recording or --dataset)")
    if len(recs) > 1:
        return _multi(a, recs)

    rec = recs[0]
    T = _load_poses(rec, a.backend)
    n = len(T)
    lefts = sorted((rec / "left").glob("*.png"))
    rights = sorted((rec / "right").glob("*.png"))
    if not lefts:
        raise SystemExit(f"no images in {rec}/left")
    # Poses can be sparser than image frames. Map pose index
    # -> image index proportionally rather than assuming 1:1, otherwise the replay
    # silently drifts out of sync with the trajectory.
    img_idx = (np.linspace(0, len(lefts) - 1, n).round().astype(int) if n != len(lefts)
               else np.arange(n))
    if n != len(lefts):
        print(f"[view] {n} poses vs {len(lefts)} frames — mapping proportionally")

    calib = json.loads((rec / "calib.json").read_text())
    fx, W, H = calib["fx"], calib["width"], calib["height"]
    fov_y = 2 * np.arctan2(H / 2, fx)
    aspect = W / H

    c = T[:, :3, 3]
    print(f"[view] {rec.name} · {a.backend} · {n} poses · "
          f"path {np.linalg.norm(np.diff(c, axis=0), axis=1).sum():.3f} m")

    server = viser.ViserServer(port=a.port)
    server.scene.set_up_direction((0.0, 0.0, 1.0))
    server.scene.add_frame("/world", axes_length=0.08, axes_radius=0.003)
    # One dot per reconstructed pose -- this IS the trajectory, drawn as discrete
    # samples rather than a fitted curve, preserving the spacing of pose estimates.
    kf = server.scene.add_point_cloud(
        "/keyframes", c.astype(np.float32),
        np.tile(np.array(KEYFRAME_COLOR, np.uint8)[None], (n, 1)),
        point_size=a.keyframe_size, point_shape="circle")
    server.scene.add_point_cloud("/start", c[:1].astype(np.float32),
                                 np.array([[255, 90, 90]], np.uint8),
                                 point_size=a.keyframe_size * 2.4,
                                 point_shape="circle")

    # Only the CURRENT pose gets a frustum. One per pose turns a 300-frame take into
    # a wall of overlapping cones that hides the trajectory it is meant to annotate.
    cur = server.scene.add_frame("/cur", axes_length=0.045, axes_radius=0.0025)
    cur_f = server.scene.add_camera_frustum("/cur_frustum", fov=fov_y, aspect=aspect,
                                            scale=a.frustum_scale, color=FRUSTUM_COLOR)

    with server.gui.add_folder("Playback"):
        play = server.gui.add_checkbox("play", True)
        t_slider = server.gui.add_slider("frame", min=0, max=n - 1, step=1,
                                         initial_value=0)
        speed = server.gui.add_slider("speed", min=0.1, max=4.0, step=0.1,
                                      initial_value=1.0)
        kf_show = server.gui.add_checkbox("keyframes", True)
    with server.gui.add_folder("Stereo frames"):
        img_l = server.gui.add_image(np.zeros((10, 10, 3), np.uint8), label="left")
        img_r = server.gui.add_image(np.zeros((10, 10, 3), np.uint8), label="right")
    info = server.gui.add_markdown("")

    def _read(paths, k):
        if k >= len(paths):
            return None
        im = cv2.imread(str(paths[k]))
        if im is None:
            return None
        h = int(im.shape[0] * a.img_width / im.shape[1])
        return cv2.cvtColor(cv2.resize(im, (a.img_width, h)), cv2.COLOR_BGR2RGB)

    last = {"i": -1}

    def show(i: int) -> None:
        if i == last["i"]:
            return
        last["i"] = i
        R = vtf.SO3.from_matrix(T[i, :3, :3])
        cur.wxyz, cur.position = R.wxyz, T[i, :3, 3]
        cur_f.wxyz, cur_f.position = R.wxyz, T[i, :3, 3]
        k = int(img_idx[i])
        l, r = _read(lefts, k), _read(rights, k)
        if l is not None:
            img_l.image = l
        if r is not None:
            img_r.image = r
        elif rights:
            pass
        d = np.linalg.norm(T[i, :3, 3] - T[i - 1, :3, 3]) if i else 0.0
        info.content = (f"**pose {i+1}/{n}** · image {k+1}/{len(lefts)}\n\n"
                        f"step {1000*d:.1f} mm · "
                        f"pos [{T[i,0,3]:+.3f}, {T[i,1,3]:+.3f}, {T[i,2,3]:+.3f}] m"
                        + ("" if rights else "\n\n*(no right/ directory — left only)*"))

    @kf_show.on_update
    def _(_) -> None:
        kf.visible = kf_show.value

    show(0)
    print(f"[view] open http://localhost:{a.port}")
    i = 0
    while True:
        if play.value:
            i = (i + 1) % n
            t_slider.value = i
        else:
            i = int(t_slider.value)
        show(i)
        time.sleep(1.0 / max(0.1, a.fps * speed.value))


if __name__ == "__main__":
    main()
