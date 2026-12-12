# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Interactive SAM2 annotator for the GRIPPER mask of a rectified recording.

Gripper features move with the camera and can bias localization. Use the Viser
interface to annotate each eye and propagate masks through the recording.

What it does
------------
SAM2's VIDEO predictor, driven from a viser GUI:

  * scrub every frame of a demo (slider + step buttons),
  * click on the image to add foreground / background prompts, or drag a box in two
    clicks, on ANY frame -- corrections are just more clicks on the frame that is
    wrong,
  * propagate the segmentation across the whole take (forward and/or backward),
  * NOTHING is written to disk until "SAVE masks" is pressed,
  * "Rebuild THIS eye" then repaints the ACTIVE eye of <recording>_masked from the
    PRISTINE _rect frames + the saved gripper masks + the fiducial masks, so you
    never have to drop back to make_masked_recording.py by hand.

Output layout is exactly what make_masked_recording.py --mask-dir consumes:

  <out>/mask/{left,right}/NNNNNN.png    255 = mask out (gripper), one per frame
  <out>/prompts.json                    every click, so a session can be resumed

and the rebuild button additionally writes

  <recording>_masked/<side>/NNNNNN.png  gripper + fiducial painted black
  <recording>_masked/masking_provenance.json   PER EYE: what was applied, when.
    Records the mask applied to each eye independently.

Environment: SAM_PYTHON selects an external interpreter with SAM2 and Viser.

Usage:
  "$SAM_PYTHON" scripts/gripper_mask_annotate_viser.py \\
      --recording /path/to/take_rect

then open http://localhost:8080. Annotate `left`, propagate, save; switch the Side
dropdown to `right` and repeat. Feed the result to:

  "$SAM_PYTHON" scripts/make_masked_recording.py \\
      --recording <rec> --mask-dir <rec>/gripper_mask \\
      --fiducial-mask-dir <rec>/fiducial_mask --out <rec>_rect_masked
"""
from __future__ import annotations

import argparse
import json
import shutil
import threading
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
CKPT = _REPO / "ext/checkpoints/sam2.1_hiera_large.pt"
CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"      # hydra name, resolved in-package

SIDES = ("left", "right")
# Per-object overlay tints (BGR). Object 1 is the one most takes will ever need.
OBJ_COLORS = [(0, 0, 255), (0, 200, 255), (255, 128, 0), (255, 0, 200), (0, 255, 128)]


# --------------------------------------------------------------------------- #
# frame prep
# --------------------------------------------------------------------------- #
def jpeg_cache(rec: Path, side: str, cache_root: Path, quality: int) -> tuple[Path, list[Path]]:
    """SAM2's video predictor only accepts a folder of JPEGs named <int>.jpg, so
    transcode the recording's PNGs once and reuse the cache on later sessions.

    Lossy, but SAM2 immediately resizes to 1024x1024 anyway -- the mask is written
    from the ORIGINAL PNGs' geometry, never from these."""
    import cv2

    src = sorted((rec / side).glob("*.png"))
    if not src:
        raise SystemExit(f"no frames in {rec / side}")
    dst_dir = cache_root / side
    dst_dir.mkdir(parents=True, exist_ok=True)
    todo = [p for p in src if not (dst_dir / f"{p.stem}.jpg").exists()]
    if todo:
        print(f"[gripper-annot] transcoding {len(todo)}/{len(src)} {side} frames "
              f"-> {dst_dir} (q={quality})", flush=True)
        for i, p in enumerate(todo):
            cv2.imwrite(str(dst_dir / f"{p.stem}.jpg"), cv2.imread(str(p)),
                        [cv2.IMWRITE_JPEG_QUALITY, quality])
            if (i + 1) % 100 == 0:
                print(f"    {i + 1}/{len(todo)}", flush=True)
    # SAM2 sorts by int(stem); mirror that exactly so our frame indices line up
    # with its frame_idx. A mismatch here would write every mask to the wrong frame.
    order = sorted(src, key=lambda p: int(p.stem))
    return dst_dir, order


# --------------------------------------------------------------------------- #
# per-side annotation state
# --------------------------------------------------------------------------- #
class SideState:
    """Everything SAM2 and the GUI need for one eye. Built lazily -- init_state
    holds the whole take resized to 1024^2 in RAM (~6.5 GB for 516 frames), so we
    pay that only for the eyes actually annotated."""

    def __init__(self, side: str, jpg_dir: Path, frames: list[Path]):
        self.side = side
        self.jpg_dir = jpg_dir
        self.frames = frames                 # original PNG paths, SAM2 frame order
        self.n = len(frames)
        self.inference_state = None
        # prompts[obj_id][frame_idx] = {"points": [[x, y, label], ...], "box": [x0,y0,x1,y1]|None}
        self.prompts: dict[int, dict[int, dict]] = {}
        # masks[obj_id][frame_idx] = PNG-encoded bytes (binary). PNG keeps 516
        # full-res masks at a few KB each instead of ~1 GB of bool arrays.
        self.masks: dict[int, dict[int, bytes]] = {}
        self.propagated = False

    def frame_prompt(self, obj_id: int, idx: int, create: bool = False):
        d = self.prompts.setdefault(obj_id, {}) if create else self.prompts.get(obj_id, {})
        if create:
            return d.setdefault(idx, {"points": [], "box": None})
        return d.get(idx)

    def mask(self, obj_id: int, idx: int):
        import cv2
        blob = self.masks.get(obj_id, {}).get(idx)
        if blob is None:
            return None
        return cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_GRAYSCALE) > 127

    def set_mask(self, obj_id: int, idx: int, m: np.ndarray):
        import cv2
        ok, buf = cv2.imencode(".png", (m.astype(np.uint8) * 255))
        assert ok
        self.masks.setdefault(obj_id, {})[idx] = buf.tobytes()

    def union(self, idx: int):
        out = None
        for obj_id in sorted(self.masks):
            m = self.mask(obj_id, idx)
            if m is None:
                continue
            out = m if out is None else (out | m)
        return out

    def n_masked_frames(self) -> int:
        got = set()
        for per_frame in self.masks.values():
            got |= set(per_frame)
        return len(got)


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #
def render(bgr, st: SideState, idx: int, active_obj: int, alpha: float,
           show_mask: bool, show_prompts: bool, disp_w: int, pending_corner):
    import cv2

    vis = bgr.copy()
    if show_mask:
        for obj_id in sorted(st.masks):
            m = st.mask(obj_id, idx)
            if m is None or not m.any():
                continue
            col = np.array(OBJ_COLORS[(obj_id - 1) % len(OBJ_COLORS)], np.float32)
            vis[m] = ((1.0 - alpha) * vis[m] + alpha * col).astype(np.uint8)
            # Outline makes a thin/partial mask visible even at low alpha.
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, tuple(int(c) for c in col), 3)

    if show_prompts:
        for obj_id, per_frame in st.prompts.items():
            fp = per_frame.get(idx)
            if not fp:
                continue
            thick = 3 if obj_id == active_obj else 2
            if fp["box"] is not None:
                x0, y0, x1, y1 = (int(v) for v in fp["box"])
                cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 255, 0), thick)
            for x, y, lab in fp["points"]:
                c = (0, 255, 0) if lab == 1 else (0, 0, 255)
                cv2.circle(vis, (int(x), int(y)), 11, (255, 255, 255), -1)
                cv2.circle(vis, (int(x), int(y)), 8, c, -1)
                if lab == 0:                       # a bar makes "-" unmistakable
                    cv2.line(vis, (int(x) - 5, int(y)), (int(x) + 5, int(y)),
                             (255, 255, 255), 2)
    if pending_corner is not None:
        cv2.drawMarker(vis, (int(pending_corner[0]), int(pending_corner[1])),
                       (255, 255, 0), cv2.MARKER_CROSS, 40, 3)

    h, w = vis.shape[:2]
    if disp_w and disp_w < w:
        vis = cv2.resize(vis, (disp_w, max(1, int(round(h * disp_w / w)))),
                         interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recording", type=Path, required=True,
                    help="a *_rect recording (left/ right/ of NNNNNN.png)")
    ap.add_argument("--out", type=Path, default=None,
                    help="default <recording>/gripper_mask")
    ap.add_argument("--masked-out", type=Path, default=None,
                    help="masked recording rebuilt by the GUI's 'Rebuild THIS eye' "
                         "button. Default <recording>_masked, i.e. the existing "
                         "*_rect_masked copy the SLAM backends already read.")
    ap.add_argument("--jpeg-cache", type=Path, default=None,
                    help="default <out>/.jpg_cache (SAM2 needs a JPEG folder)")
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--side", choices=SIDES, default="left",
                    help="eye to start on; both are switchable in the GUI")
    ap.add_argument("--display-width", type=int, default=960,
                    help="px width sent to the browser (clicks are mapped back to "
                         "full resolution; masks are always full resolution)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--resume", action="store_true",
                    help="load <out>/prompts.json and re-apply every click")
    ap.add_argument("--flip-u", action="store_true",
                    help="escape hatch: mirror click->column mapping if clicks "
                         "land horizontally mirrored from the cursor")
    ap.add_argument("--flip-v", action="store_true",
                    help="escape hatch: mirror click->row mapping")
    args = ap.parse_args()

    import cv2
    import torch
    import viser
    from sam2.build_sam import build_sam2_video_predictor

    rec = args.recording.resolve()
    out_dir = (args.out or (rec / "gripper_mask")).resolve()
    # "<name>_rect" -> "<name>_rect_masked", the convention every downstream tool
    masked_out = (args.masked_out
                  or rec.parent / f"{rec.name}_masked").resolve()
    cache_root = (args.jpeg_cache or (out_dir / ".jpg_cache")).resolve()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[gripper-annot] loading SAM2 video predictor ({CKPT.name})", flush=True)
    predictor = build_sam2_video_predictor(CFG, str(CKPT), device="cuda")

    states: dict[str, SideState] = {}
    for side in SIDES:
        jpg_dir, frames = jpeg_cache(rec, side, cache_root, args.jpeg_quality)
        states[side] = SideState(side, jpg_dir, frames)
    n_frames = states[args.side].n
    if states["left"].n != states["right"].n:
        # The GUI shares one frame slider across both eyes (viser sliders have no
        # settable max), and every downstream tool pairs left/right by index.
        raise SystemExit(f"left/right frame counts differ: "
                         f"{states['left'].n} vs {states['right'].n}")
    img_h, img_w = cv2.imread(str(states[args.side].frames[0])).shape[:2]
    print(f"[gripper-annot] {n_frames} frames/eye at {img_w}x{img_h}", flush=True)

    lock = threading.RLock()          # SAM2 is not re-entrant across GUI callbacks
    ui = {"side": args.side, "obj": 1, "frame": 0, "pending_corner": None,
          "busy": False}
    frame_cache: dict[tuple[str, int], np.ndarray] = {}

    def read_frame(side: str, idx: int) -> np.ndarray:
        key = (side, idx)
        if key not in frame_cache:
            if len(frame_cache) > 48:
                frame_cache.clear()
            frame_cache[key] = cv2.imread(str(states[side].frames[idx]))
        return frame_cache[key]

    def ensure_state(side: str):
        """init_state is the expensive part (~6.5 GB RAM, ~30 s); do it on demand."""
        st = states[side]
        if st.inference_state is None:
            status(f"building SAM2 state for **{side}** ({st.n} frames)…")
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                st.inference_state = predictor.init_state(
                    str(st.jpg_dir), offload_video_to_cpu=True,
                    offload_state_to_cpu=True)
            status(f"SAM2 state for **{side}** ready")
        return st

    # ---------------------------------------------------------------- viser --
    server = viser.ViserServer(port=args.port)
    server.scene.set_up_direction((0.0, -1.0, 0.0))     # image +Y is DOWN
    server.gui.configure_theme(dark_mode=True)

    # The image is a plane of RENDER_W x RENDER_H at the origin with identity pose.
    # viser renders it so that node-local +X is the image's +column and node-local
    # +Y is the image's +row (ThreeAssets.tsx rotates the plane by pi about X for
    # exactly this), so a click ray hitting z=0 converts to a pixel by a scale and
    # an offset -- see px_from_ray().
    RENDER_H = 1.2
    RENDER_W = RENDER_H * img_w / img_h
    img_node = server.scene.add_image(
        "/frame", np.zeros((8, 8, 3), np.uint8), RENDER_W, RENDER_H, format="jpeg")

    @server.on_client_connect
    def _(client: viser.ClientHandle) -> None:
        client.camera.up_direction = (0.0, -1.0, 0.0)
        client.camera.position = (0.0, 0.0, -1.35)      # +X to screen-right
        client.camera.look_at = (0.0, 0.0, 0.0)

    with server.gui.add_folder("Status"):
        status_md = server.gui.add_markdown("*starting…*")

    def status(msg: str):
        st = states[ui["side"]]
        status_md.content = (
            f"**{rec.name}**  ·  eye **{ui['side']}**  ·  frame "
            f"**{ui['frame']}/{st.n - 1}**\n\n"
            f"masked frames: **{st.n_masked_frames()}/{st.n}**  ·  objects: "
            f"**{sorted(st.masks) or '—'}**  ·  propagated: "
            f"**{'yes' if st.propagated else 'no'}**\n\n{msg}")

    with server.gui.add_folder("Frame"):
        g_side = server.gui.add_dropdown("Side", SIDES, initial_value=args.side)
        g_frame = server.gui.add_slider("Frame", 0, n_frames - 1, 1, 0)
        with server.gui.add_folder("Step"):
            b_m10 = server.gui.add_button("◀◀ 10")
            b_m1 = server.gui.add_button("◀ 1")
            b_p1 = server.gui.add_button("1 ▶")
            b_p10 = server.gui.add_button("10 ▶▶")
        b_next_unmasked = server.gui.add_button("Jump to next EMPTY mask")

    with server.gui.add_folder("Annotate"):
        g_obj = server.gui.add_dropdown("Object", ("1",), initial_value="1")
        b_add_obj = server.gui.add_button("+ new object")
        g_mode = server.gui.add_dropdown(
            "Click adds", ("foreground (+)", "background (−)", "box corner"),
            initial_value="foreground (+)")
        b_undo = server.gui.add_button("Undo last click")
        b_clear_frame = server.gui.add_button("Clear prompts on THIS frame")
        b_clear_obj = server.gui.add_button("Clear object (all frames)")

    with server.gui.add_folder("Propagate"):
        g_prop_from = server.gui.add_dropdown(
            "Start at", ("frame 0", "current frame"), initial_value="frame 0")
        b_prop_fwd = server.gui.add_button("Propagate ▶ forward")
        b_prop_rev = server.gui.add_button("Propagate ◀ backward")

    with server.gui.add_folder("View"):
        g_show_mask = server.gui.add_checkbox("Show mask", True)
        g_show_prompts = server.gui.add_checkbox("Show prompts", True)
        g_alpha = server.gui.add_slider("Mask opacity", 0.0, 1.0, 0.05, 0.5)
        g_disp = server.gui.add_slider("Display width (px)", 480, 1600, 40,
                                       args.display_width)

    with server.gui.add_folder("Save"):
        g_dilate = server.gui.add_slider(
            "Dilate mask (px)", 0, 40, 1, 8)
        g_outdir = server.gui.add_text("Output", str(out_dir), disabled=True)
        b_save_prompts = server.gui.add_button("Save prompts only (no masks)")
        b_save = server.gui.add_button("SAVE masks", icon=viser.Icon.DEVICE_FLOPPY)

    with server.gui.add_folder("Rebuild masked copy"):
        server.gui.add_markdown(
            "Repaints the ACTIVE eye of the masked recording from the **pristine** "
            "`_rect` frames + the saved gripper masks + the fiducial masks. "
            "Overwrites in place; the other eye is left as it was.")
        g_masked_out = server.gui.add_text("Masked copy", str(masked_out),
                                           disabled=True)
        b_rebuild = server.gui.add_button("Rebuild THIS eye",
                                          icon=viser.Icon.REFRESH)

    # ------------------------------------------------------------- refresh --
    def refresh():
        side, idx = ui["side"], ui["frame"]
        st = states[side]
        rgb = render(read_frame(side, idx), st, idx, ui["obj"], g_alpha.value,
                     g_show_mask.value, g_show_prompts.value, int(g_disp.value),
                     ui["pending_corner"])
        img_node.image = rgb

    def set_frame(idx: int):
        st = states[ui["side"]]
        idx = int(np.clip(idx, 0, st.n - 1))
        ui["frame"] = idx
        ui["pending_corner"] = None
        if g_frame.value != idx:
            g_frame.value = idx                # re-enters via the slider callback
        else:
            refresh(); status("")

    # ------------------------------------------------------------- clicks ---
    def px_from_ray(ev) -> tuple[float, float] | None:
        o = np.asarray(ev.ray_origin, float)
        d = np.asarray(ev.ray_direction, float)
        if abs(d[2]) < 1e-9:
            return None
        p = o + d * (-o[2] / d[2])             # intersect the image plane z = 0
        u = (p[0] + RENDER_W / 2.0) / RENDER_W
        v = (p[1] + RENDER_H / 2.0) / RENDER_H
        if args.flip_u:
            u = 1.0 - u
        if args.flip_v:
            v = 1.0 - v
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            return None
        return float(u * img_w), float(v * img_h)

    def apply_prompt(st: SideState, obj_id: int, idx: int):
        """Push this frame's prompts into SAM2 and store the mask it returns."""
        fp = st.frame_prompt(obj_id, idx)
        pts = np.array([[p[0], p[1]] for p in fp["points"]], np.float32) if fp["points"] else None
        labs = np.array([p[2] for p in fp["points"]], np.int32) if fp["points"] else None
        box = np.array(fp["box"], np.float32) if fp["box"] is not None else None
        if pts is None and box is None:
            st.masks.get(obj_id, {}).pop(idx, None)
            return
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, obj_ids, logits = predictor.add_new_points_or_box(
                inference_state=st.inference_state, frame_idx=idx, obj_id=obj_id,
                points=pts, labels=labs, box=box, clear_old_points=True)
        for oid, lg in zip(obj_ids, logits):
            st.set_mask(int(oid), idx, (lg[0] > 0.0).cpu().numpy())

    @img_node.on_click
    def _(ev) -> None:
        if ui["busy"]:
            status("busy — wait for the current operation to finish")
            return
        px = px_from_ray(ev)
        if px is None:
            return
        with lock:
            ui["busy"] = True
            try:
                side, idx, obj_id = ui["side"], ui["frame"], ui["obj"]
                st = ensure_state(side)
                fp = st.frame_prompt(obj_id, idx, create=True)
                mode = g_mode.value
                if mode == "box corner":
                    if ui["pending_corner"] is None:
                        ui["pending_corner"] = px
                        refresh()
                        status("box: click the opposite corner")
                        return
                    x0, y0 = ui["pending_corner"]
                    fp["box"] = [min(x0, px[0]), min(y0, px[1]),
                                 max(x0, px[0]), max(y0, px[1])]
                    ui["pending_corner"] = None
                else:
                    fp["points"].append([px[0], px[1],
                                         1 if mode.startswith("foreground") else 0])
                apply_prompt(st, obj_id, idx)
                st.propagated = False
                refresh()
                status(f"prompt applied on frame {idx} (obj {obj_id}) — "
                       f"**Propagate** to spread it across the take")
            finally:
                ui["busy"] = False

    # --------------------------------------------------------- propagation --
    def propagate(reverse: bool):
        if ui["busy"]:
            status("busy — wait for the current operation to finish")
            return
        side, obj_id = ui["side"], ui["obj"]
        st = states[side]
        if not any(st.prompts.get(o) for o in st.prompts):
            status("nothing to propagate — click on the gripper first")
            return
        start = ui["frame"] if g_prop_from.value == "current frame" else (
            st.n - 1 if reverse else 0)

        def work():
            ui["busy"] = True
            t0 = time.time()
            try:
                with lock, torch.inference_mode(), \
                        torch.autocast("cuda", dtype=torch.bfloat16):
                    ensure_state(side)
                    n = 0
                    for idx, obj_ids, logits in predictor.propagate_in_video(
                            st.inference_state, start_frame_idx=start,
                            reverse=reverse):
                        for oid, lg in zip(obj_ids, logits):
                            st.set_mask(int(oid), int(idx),
                                        (lg[0] > 0.0).cpu().numpy())
                        n += 1
                        if n % 10 == 0:
                            status(f"propagating {'◀' if reverse else '▶'} … "
                                   f"{n} frames ({time.time() - t0:.0f} s)")
                st.propagated = True
                refresh()
                status(f"propagated {'backward' if reverse else 'forward'} over "
                       f"{n} frames in {time.time() - t0:.0f} s — SCRUB through and "
                       f"click to correct any frame that is wrong")
            except Exception as exc:            # keep the GUI alive on OOM etc.
                status(f"**propagation failed:** `{exc}`")
                raise
            finally:
                ui["busy"] = False

        threading.Thread(target=work, daemon=True).start()

    # -------------------------------------------------------------- saving --
    def prompts_payload():
        return {"recording": str(rec), "image_size": [img_w, img_h],
                "sides": {s: {str(o): {str(i): fp for i, fp in per.items()}
                              for o, per in states[s].prompts.items()}
                          for s in SIDES}}

    def save_prompts():
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "prompts.json").write_text(json.dumps(prompts_payload(), indent=2))
        status(f"prompts written to `{out_dir / 'prompts.json'}`")

    def save_masks():
        if ui["busy"]:
            status("busy — wait for the current operation to finish")
            return

        def work():
            ui["busy"] = True
            try:
                side = ui["side"]
                st = states[side]
                if st.n_masked_frames() == 0:
                    status("nothing to save for this eye")
                    return
                # A frame with no mask would be written as all-zeros, i.e. silently
                # UNMASKED. Refuse rather than hand the backends a free look at the
                # gripper on the frames that were never covered.
                unions = [st.union(i) for i in range(st.n)]
                empty = [i for i, u in enumerate(unions)
                         if u is None or not u.any()]
                if empty:
                    status(f"**refusing to save:** {len(empty)} of {st.n} frames "
                           f"have an EMPTY mask (first: {empty[:5]}). Those frames "
                           f"would go to the backends UNMASKED. Propagate over the "
                           f"whole take, or annotate them.")
                    return
                d = int(g_dilate.value)
                k = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1,) * 2)
                     if d else None)
                mdir = out_dir / "mask" / side
                mdir.mkdir(parents=True, exist_ok=True)
                areas = []
                for i in range(st.n):
                    m = unions[i].astype(np.uint8) * 255
                    if k is not None:
                        m = cv2.dilate(m, k)
                    cv2.imwrite(str(mdir / st.frames[i].name), m)
                    areas.append(float((m > 127).mean()))
                    if (i + 1) % 100 == 0:
                        status(f"saving … {i + 1}/{st.n}")
                save_prompts()
                status(f"**saved** {st.n} `{side}` masks -> `{mdir}`  "
                       f"(area median {100 * np.median(areas):.1f}%, "
                       f"max {100 * max(areas):.1f}%, dilate {d} px)")
            except Exception as exc:
                status(f"**save failed:** `{exc}`")
                raise
            finally:
                ui["busy"] = False

        threading.Thread(target=work, daemon=True).start()


    # ------------------------------------------- rebuild the masked copy ----
    # Sidecars ride along untouched: masking blacks out image pixels, it moves
    SIDECARS = ("meta.npz", "gt_poses.npz", "poses.npz", "calib.json",
                "frames_index.json",
                "gt_fiducial.npz", "gt_fiducial.json")

    def rebuild_masked():
        """Repaint ONE eye of <recording>_masked from the pristine _rect frames.

        Deliberately reads the ORIGINAL frames rather than editing the existing
        masked copy in place: the fiducial-masked pixels there are already gone, so
        an in-place pass could only ever grow the mask, and a mask that later
        SHRINKS would silently keep stale black regions. Rebuilding from source
        means the copy is always exactly derivable from (frames, gripper mask,
        fiducial mask)."""
        if ui["busy"]:
            status("busy — wait for the current operation to finish")
            return

        def work():
            ui["busy"] = True
            try:
                side = ui["side"]
                st = states[side]
                gdir, fdir = out_dir / "mask" / side, rec / "fiducial_mask" / side
                if not gdir.is_dir():
                    status(f"**no saved gripper masks** for `{side}` at `{gdir}` — "
                           f"press **SAVE masks** first. Rebuilding from in-memory "
                           f"masks would produce a copy that no artifact on disk "
                           f"explains.")
                    return
                miss_g = [p.name for p in st.frames if not (gdir / p.name).exists()]
                if miss_g:
                    status(f"**refusing:** {len(miss_g)} frames have no gripper mask "
                           f"in `{gdir}` (first: {miss_g[:5]})")
                    return
                miss_f = [p.name for p in st.frames if not (fdir / p.name).exists()]
                if miss_f:
                    # An unmasked fiducial hands the backends ideal features from
                    # the very apparatus measuring them (specs/slam_fiducial.md).
                    status(f"**refusing:** {len(miss_f)} frames have no fiducial mask "
                           f"in `{fdir}` (first: {miss_f[:5]}). Rerun `fiducial_gt.py "
                           f"--write-masks` for this take.")
                    return

                dst = masked_out / side
                dst.mkdir(parents=True, exist_ok=True)
                t0, areas = time.time(), []
                for i, p in enumerate(st.frames):
                    img = cv2.imread(str(p))                  # PRISTINE source
                    gm = cv2.imread(str(gdir / p.name), cv2.IMREAD_GRAYSCALE)
                    fm = cv2.imread(str(fdir / p.name), cv2.IMREAD_GRAYSCALE)
                    for nm, mk in (("gripper", gm), ("fiducial", fm)):
                        if mk.shape != img.shape[:2]:
                            status(f"**refusing:** {nm} mask for {p.name} is "
                                   f"{mk.shape}, image is {img.shape[:2]}")
                            return
                    m = (gm > 127) | (fm > 127)
                    img[m] = 0                                # BLACK, never red
                    cv2.imwrite(str(dst / p.name), img,
                                [cv2.IMWRITE_PNG_COMPRESSION, 1])
                    areas.append(float(m.mean()))
                    if (i + 1) % 100 == 0:
                        status(f"rebuilding `{side}` … {i + 1}/{st.n}")
                for f in SIDECARS:
                    if (rec / f).exists():
                        shutil.copy2(rec / f, masked_out / f)

                # Record each eye independently because the button rebuilds one eye.
                prov_path = masked_out / "masking_provenance.json"
                prov = (json.loads(prov_path.read_text())
                        if prov_path.exists() else {})
                prov[side] = {
                    "rebuilt_by": "scripts/gripper_mask_annotate_viser.py",
                    "source_frames": str(rec / side),
                    "gripper_mask_dir": str(gdir),
                    "fiducial_mask_dir": str(fdir),
                    "n_frames": st.n, "fill": "black",
                    "masked_area_frac": {"median": float(np.median(areas)),
                                         "min": float(min(areas)),
                                         "max": float(max(areas))},
                    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                prov_path.write_text(json.dumps(prov, indent=2))
                other = "right" if side == "left" else "left"
                warn = ("" if other in prov else
                        f"  ⚠ `{other}` in this copy is still whatever it was "
                        f"before — most likely fiducial-only, gripper UNMASKED.")
                status(f"**rebuilt** `{side}`: {st.n} frames -> `{dst}` in "
                       f"{time.time() - t0:.0f} s (masked area median "
                       f"{100 * np.median(areas):.1f}%, max {100 * max(areas):.1f}%)."
                       f"{warn}")
            except Exception as exc:
                status(f"**rebuild failed:** `{exc}`")
                raise
            finally:
                ui["busy"] = False

        threading.Thread(target=work, daemon=True).start()

    # ----------------------------------------------------------- callbacks --
    @g_frame.on_update
    def _(_) -> None:
        ui["frame"] = int(g_frame.value)
        ui["pending_corner"] = None
        refresh(); status("")

    @g_side.on_update
    def _(_) -> None:
        ui["side"] = g_side.value
        set_frame(ui["frame"])
        status(f"switched to **{ui['side']}** (SAM2 state builds on first click)")

    @g_obj.on_update
    def _(_) -> None:
        ui["obj"] = int(g_obj.value); refresh(); status("")

    @b_add_obj.on_click
    def _(_) -> None:
        new = max(int(o) for o in g_obj.options) + 1
        g_obj.options = tuple(list(g_obj.options) + [str(new)])
        g_obj.value = str(new)
        status(f"object {new} added — annotate it like the first one; objects are "
               f"UNIONed when saved")

    for btn, delta in ((b_m10, -10), (b_m1, -1), (b_p1, 1), (b_p10, 10)):
        btn.on_click(lambda _, d=delta: set_frame(ui["frame"] + d))

    @b_next_unmasked.on_click
    def _(_) -> None:
        st = states[ui["side"]]
        for i in range(ui["frame"] + 1, st.n):
            u = st.union(i)
            if u is None or not u.any():
                set_frame(i)
                status(f"frame {i} has no mask")
                return
        status("every frame from here on has a mask")

    @b_undo.on_click
    def _(_) -> None:
        with lock:
            st = states[ui["side"]]
            fp = st.frame_prompt(ui["obj"], ui["frame"])
            if not fp:
                status("no prompts on this frame"); return
            if ui["pending_corner"] is not None:
                ui["pending_corner"] = None
            elif fp["points"]:
                fp["points"].pop()
            elif fp["box"] is not None:
                fp["box"] = None
            else:
                status("no prompts on this frame"); return
            apply_prompt(st, ui["obj"], ui["frame"])
            refresh(); status("undone")

    @b_clear_frame.on_click
    def _(_) -> None:
        with lock:
            st = states[ui["side"]]
            for obj_id in list(st.prompts):
                st.prompts[obj_id].pop(ui["frame"], None)
                st.masks.get(obj_id, {}).pop(ui["frame"], None)
            ui["pending_corner"] = None
            refresh(); status(f"cleared prompts on frame {ui['frame']} "
                              f"(re-propagate to refill the mask)")

    @b_clear_obj.on_click
    def _(_) -> None:
        with lock:
            st = states[ui["side"]]
            obj_id = ui["obj"]
            st.prompts.pop(obj_id, None)
            st.masks.pop(obj_id, None)
            if st.inference_state is not None:
                predictor.remove_object(st.inference_state, obj_id, strict=False)
            st.propagated = False
            refresh(); status(f"object {obj_id} cleared")

    b_prop_fwd.on_click(lambda _: propagate(False))
    b_prop_rev.on_click(lambda _: propagate(True))
    b_save_prompts.on_click(lambda _: save_prompts())
    b_save.on_click(lambda _: save_masks())
    b_rebuild.on_click(lambda _: rebuild_masked())
    for h in (g_show_mask, g_show_prompts, g_alpha, g_disp):
        h.on_update(lambda _: refresh())

    # -------------------------------------------------------------- resume --
    # ALWAYS load the clicks, even without --resume. prompts.json is rewritten
    # wholesale from in-memory state, so a session that annotates only the right
    # eye would otherwise erase the left eye's saved clicks on the first save --
    # silent loss of work that nothing downstream would notice.
    # --resume additionally re-applies them to SAM2 (costly: it builds the
    # inference state for every side that has prompts).
    if (out_dir / "prompts.json").exists():
        payload = json.loads((out_dir / "prompts.json").read_text())
        loaded = {}
        for side, objs in payload.get("sides", {}).items():
            if not objs or side not in states:
                continue
            st = states[side]
            if args.resume:
                ensure_state(side)
            for obj_s, per_frame in objs.items():
                obj_id = int(obj_s)
                for idx_s, fp in per_frame.items():
                    st.prompts.setdefault(obj_id, {})[int(idx_s)] = fp
                    if args.resume:
                        apply_prompt(st, obj_id, int(idx_s))
            loaded[side] = sum(len(v) for v in st.prompts.values())
            n_obj = max(int(o) for o in objs)
            if n_obj > len(g_obj.options):
                g_obj.options = tuple(str(i) for i in range(1, n_obj + 1))
        note = "" if args.resume else ("  (clicks only — pass --resume to rebuild "
                                       "their masks in SAM2)")
        print(f"[gripper-annot] loaded prompts from {out_dir / 'prompts.json'}: "
              f"{loaded or 'none'}{note}")

    set_frame(0)
    status("click on the gripper to start (foreground +), then **Propagate ▶**")
    # viser falls back to the next free port, so report the REAL one.
    print(f"[gripper-annot] open http://localhost:{server.get_port()}", flush=True)
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()
