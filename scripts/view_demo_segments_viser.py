# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Viser review of continuous trajectory segments and their stereo PNG frames."""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np

# Distinct hues for consecutive segments; dropped segments are always grey.
SEG_COLOURS = [(118, 185, 0), (0, 138, 222), (240, 190, 40),
               (200, 90, 200), (0, 200, 190), (255, 130, 60)]
DROPPED = (90, 90, 96)
SEAM = (225, 45, 45)
APPROVED = (60, 200, 90)
REJECTED = (215, 55, 55)


def seg_key(take: str, seg_index: int) -> str:
    return f"{take}|{seg_index}"


class Approvals:
    """Verdicts for each segment, persisted after every single decision.

    Written atomically (temp + os.replace): a kill mid-write leaves the previous
    complete file, never a truncated one. An hour of reviewing 250 segments is not
    something to hold in memory and flush at exit.
    """

    def __init__(self, path: Path):
        self.path = path
        self.data = {"segments": {}}
        if path.exists():
            try:
                self.data = json.loads(path.read_text())
                self.data.setdefault("segments", {})
            except Exception as e:                       # noqa: BLE001
                print(f"[approve] could not read {path} ({e}); starting fresh")

    def get(self, take, seg_index):
        return self.data["segments"].get(seg_key(take, seg_index))

    def status(self, take, seg_index) -> str:
        """Approved unless explicitly rejected -- only rejections are recorded."""
        d = self.get(take, seg_index)
        return d["status"] if d else "approved"

    def n_rejected(self) -> int:
        return sum(1 for d in self.data["segments"].values()
                   if d["status"] == "rejected")

    def set(self, seg, status, note=""):
        self.data["segments"][seg_key(seg["take"], seg["seg_index"])] = {
            "take": seg["take"], "seg_index": seg["seg_index"],
            "start": seg["s"], "end": seg["e"], "n_frames": seg["e"] - seg["s"] + 1,
            "status": status, "note": note,
            "decided_at": datetime.now().isoformat(timespec="seconds"),
        }
        self.save()

    def save(self):
        self.data["updated"] = datetime.now().isoformat(timespec="seconds")
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, indent=2))
        os.replace(tmp, self.path)


def main() -> None:
    import cv2
    import viser
    import viser.transforms as vtf

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--segments", type=Path, default=None)
    ap.add_argument("--backend", default="cuvslam")
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--img-width", type=int, default=440)
    ap.add_argument("--point-size", type=float, default=0.0026)
    ap.add_argument("--include-dropped", action="store_true",
                    help="also cycle segments dropped for being too short")
    ap.add_argument("--approvals", type=Path, default=None,
                    help="verdict file (default <dataset>/_approvals.json)")
    ap.add_argument("--port", type=int, default=8099)
    a = ap.parse_args()

    ds = a.dataset.resolve()
    sp = a.segments or (ds / "_demo_segments.json")
    if not sp.exists():
        raise SystemExit(f"{sp} not found — run scripts/segment_demos_on_jumps.py")
    J = json.loads(sp.read_text())
    by_take = {d["take"]: d for d in J["demos"]}

    demos, segments = {}, []
    for take, d in by_take.items():
        rec = ds / f"{take}_rect"
        p = rec / "slam" / a.backend / "poses.npz"
        if not p.exists():
            continue
        z = np.load(p)
        T = z["poses"] if "poses" in z else z[z.files[0]]
        c = (np.linalg.inv(T[0]) @ T)[:, :3, 3].astype(np.float32)
        step = np.linalg.norm(np.diff(c, axis=0), axis=1)
        raw = ds / take
        if (rec / "left").is_dir() and any((rec / "left").glob("*.png")):
            src = {"kind": "png",
                   "left": sorted((rec / "left").glob("*.png")),
                   "right": sorted((rec / "right").glob("*.png"))}
        elif (raw / "left").is_dir():
            src = {"kind": "png", "left": sorted((raw / "left").glob("*.png")),
                   "right": sorted((raw / "right").glob("*.png"))}
        else:
            src = {"kind": "none", "left": None, "right": None}
        try:
            _fps = json.loads((raw / "calib.json").read_text()).get("fps", 30.0)
        except Exception:                                    # noqa: BLE001
            _fps = 30.0
        demos[take] = {"rec": rec, "T": T, "c": c, "step": step, "meta": d,
                       "src": src, "fps": float(_fps)}
        kept = {tuple(x) for x in d["segments_kept"]}
        for k, (s0, e0) in enumerate([tuple(x) for x in d["segments_all"]]):
            is_kept = (s0, e0) in kept
            if is_kept or a.include_dropped:
                segments.append({"take": take, "seg_index": k, "s": s0, "e": e0,
                                 "kept": is_kept,
                                 "label": f"{take[-6:]}  seg{k} [{s0}-{e0}]"
                                          + ("" if is_kept else "  (dropped)")})
    if not segments:
        raise SystemExit("no segments found")
    names = [x["label"] for x in segments]
    by_label = {x["label"]: x for x in segments}
    print(f"[seg] {len(segments)} segment(s) from {len(demos)} demo(s) · "
          f"threshold {J['threshold_m']} m · min {J['min_frames']} frames")
    store = Approvals(a.approvals or (ds / "_approvals.json"))
    if store.n_rejected():
        print(f"[approve] {store.n_rejected()} segment(s) already rejected")

    server = viser.ViserServer(port=a.port)
    server.scene.set_up_direction((0.0, 0.0, 1.0))
    server.scene.add_frame("/world", axes_length=0.04, axes_radius=0.002)

    with server.gui.add_folder("Segment"):
        g_demo = server.gui.add_dropdown("segment", tuple(names),
                                         initial_value=names[0])
        b_prev = server.gui.add_button("< prev")
        b_next = server.gui.add_button("next >")
        readout = server.gui.add_markdown("")
    with server.gui.add_folder("Decision"):
        b_no = server.gui.add_button("✗ reject this segment")
        b_clear = server.gui.add_button("un-reject")
        g_note = server.gui.add_text("reason", initial_value="")
        progress = server.gui.add_markdown("")
        b_next_rej = server.gui.add_button("jump to next rejected")
    with server.gui.add_folder("Playback"):
        play = server.gui.add_checkbox("play", False)
        t_slider = server.gui.add_slider("frame", min=0, max=1, step=1, initial_value=0)
        speed = server.gui.add_slider("speed", min=0.1, max=4.0, step=0.1,
                                      initial_value=1.0)
        b_seam = server.gui.add_button("go to segment end (seam)")
    with server.gui.add_folder("Stereo frames"):
        img_l = server.gui.add_image(np.zeros((10, 10, 3), np.uint8), label="left")
        img_r = server.gui.add_image(np.zeros((10, 10, 3), np.uint8), label="right")

    cur = server.scene.add_frame("/cur", axes_length=0.03, axes_radius=0.0018)
    handles: list = []
    state = {"i": -1}

    vids: dict = {}          # (take, side) -> VideoFrames, opened lazily

    def _read(d, side, k):
        src = d["src"]
        im = None
        if src["kind"] == "png":
            paths = src[side]
            if k < len(paths):
                im = cv2.imread(str(paths[k]))
        if im is None:
            return None
        h = int(im.shape[0] * a.img_width / im.shape[1])
        return cv2.cvtColor(cv2.resize(im, (a.img_width, h)), cv2.COLOR_BGR2RGB)

    def show_frame(i: int) -> None:
        """i is LOCAL to the segment: 0 == its first frame."""
        seg = by_label[g_demo.value]
        d = demos[seg["take"]]
        m = seg["e"] - seg["s"] + 1
        i = max(0, min(i, m - 1))
        if i == state["i"]:
            return
        state["i"] = i
        g = seg["s"] + i                       # index within the parent take
        # anchored at the SEGMENT's own first pose, matching how the exporter
        # anchors each episode -- so this is the episode's own frame, not the take's
        A = np.linalg.inv(d["T"][seg["s"]]) @ d["T"][g]
        cur.wxyz = vtf.SO3.from_matrix(A[:3, :3]).wxyz
        cur.position = A[:3, 3]
        li, ri = _read(d, "left", g), _read(d, "right", g)
        if li is not None:
            img_l.image = li
        if ri is not None:
            img_r.image = ri
        stp = d["step"][g - 1] if g else 0.0
        at_seam = g in d["meta"]["jump_steps"]
        readout.content = (
            f"{readout_head(seg, d)}\n\n"
            f"frame **{i}** / {m-1}   (take frame {g})"
            f" · step in {1000*stp:.1f} mm"
            + ("  ← **SEAM**: this is the last frame before the cut" if at_seam else ""))

    def readout_head(seg, d) -> str:
        j = names.index(g_demo.value)
        m = seg["e"] - seg["s"] + 1
        st = store.status(seg["take"], seg["seg_index"])
        verdict = ("### ❌ REJECTED" if st == "rejected"
                   else "### ✅ APPROVED  *(default)*")
        tag = ("🟢 KEPT — eligible trajectory segment" if seg["kept"] else
               "⚪ DROPPED — shorter than the minimum")
        n_sib = len(d["meta"]["segments_all"])
        return (f"{verdict}\n\n{tag}\n\n**{seg['take']}**  ·  segment {seg['seg_index']}"
                f" of {n_sib}\n\nsegment **{j+1}/{len(names)}** in the dataset\n\n"
                f"take frames [{seg['s']}–{seg['e']}] · **{m} frames** · "
                f"parent take has {d['meta']['n_poses']} poses, "
                f"{d['meta']['n_jumps']} jump(s)")

    def pick(_=None) -> None:
        for h in handles:
            h.remove()
        handles.clear()
        seg = by_label[g_demo.value]
        d = demos[seg["take"]]
        # ONLY this segment is drawn, anchored at its own first pose.
        T0 = d["T"][seg["s"]]
        pts = (np.linalg.inv(T0) @ d["T"][seg["s"]:seg["e"] + 1])[:, :3, 3]
        pts = pts.astype(np.float32)
        st = store.status(seg["take"], seg["seg_index"])
        # Verdict wins over the segment's own hue: once you have judged it, the
        # question on screen is "what did I decide", not "which segment index".
        col = (REJECTED if st == "rejected" else
               SEG_COLOURS[seg["seg_index"] % len(SEG_COLOURS)] if seg["kept"]
               else DROPPED)
        handles.append(server.scene.add_point_cloud(
            "/seg", pts, np.tile(np.array(col, np.uint8)[None], (len(pts), 1)),
            point_size=a.point_size, point_shape="circle"))
        handles.append(server.scene.add_point_cloud(
            "/seg_start", pts[:1], np.array([[255, 255, 255]], np.uint8),
            point_size=a.point_size * 3.0, point_shape="circle"))
        # the seam this segment ENDS at, if it was cut rather than ending the take
        if seg["e"] in d["meta"]["jump_steps"]:
            handles.append(server.scene.add_point_cloud(
                "/seg_seam", pts[-1:], np.array([SEAM], np.uint8),
                point_size=a.point_size * 3.2, point_shape="circle"))
        t_slider.max = max(1, seg["e"] - seg["s"])
        t_slider.value = 0
        state["i"] = -1
        show_frame(0)

    def refresh_progress() -> None:
        nr = store.n_rejected()
        progress.content = (f"**{len(names) - nr} approved · {nr} rejected**  "
                            f"of {len(names)}\n\n*approved by default — reject only "
                            f"what is bad*")

    def reject(_e=None):
        seg = by_label[g_demo.value]
        store.set(seg, "rejected", g_note.value)
        g_note.value = ""
        refresh_progress()
        # step on, so a pass moves forward without another click
        g_demo.value = names[(names.index(g_demo.value) + 1) % len(names)]

    def clear_decision(_e=None):
        seg = by_label[g_demo.value]
        store.data["segments"].pop(seg_key(seg["take"], seg["seg_index"]), None)
        store.save()
        refresh_progress()
        pick()

    def goto_next_rejected(_e=None):
        start = names.index(g_demo.value) + 1
        for j in list(range(start, len(names))) + list(range(0, start)):
            sg = by_label[names[j]]
            if store.status(sg["take"], sg["seg_index"]) == "rejected":
                g_demo.value = names[j]
                return

    def step(delta: int):
        def _(_e=None):
            g_demo.value = names[(names.index(g_demo.value) + delta) % len(names)]
        return _

    def next_seam(_e=None):
        """Snap to this segment's last frame -- the seam, when it was cut."""
        seg = by_label[g_demo.value]
        t_slider.value = seg["e"] - seg["s"]

    g_demo.on_update(pick)
    b_prev.on_click(step(-1))
    b_next.on_click(step(+1))
    b_no.on_click(reject)
    b_clear.on_click(clear_decision)
    b_next_rej.on_click(goto_next_rejected)
    b_seam.on_click(next_seam)
    t_slider.on_update(lambda _=None: show_frame(int(t_slider.value)))
    refresh_progress()
    pick()
    print(f"[seg] open http://localhost:{a.port}")
    while True:
        if play.value:
            seg = by_label[g_demo.value]
            n = seg["e"] - seg["s"] + 1
            t_slider.value = (int(t_slider.value) + 1) % n
        time.sleep(1.0 / max(0.1, a.fps * speed.value))


if __name__ == "__main__":
    main()
