# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plot recorded gripper measurements and commands against camera time."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Categorical slots 1-3 + 7 from the validated default palette (light mode).
# Slots 1-3 are the documented all-pairs-safe subset; violet is slot 7, used
# only for single-series panels where it never has to separate from a neighbour.
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
SURFACE = "#fcfcfb"
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e3e2df"

GRAVITY = 9.81


def style_axes(ax) -> None:
    """Hairline recessive chrome: solid grid one shade off the surface, no box."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=8, length=3, width=0.8)


MIN_LABEL_GAP_PX = 11


def end_labels(ax, series) -> None:
    """Direct-label each series at its right end -- unless they collide.

    ``series`` is a list of ``(t, y, text, color)``. The dot carries identity
    (the series colour); the text stays in a text token, so a label is never
    colour-alone and never wears the series colour.

    Converging lines are the case direct labels cannot serve: nudging the text
    apart vertically points it at the wrong line, which is worse than no label.
    When any two ends land closer than ``MIN_LABEL_GAP_PX``, the whole panel
    falls back to its legend -- which is always present for >= 2 series anyway.
    """
    series = [(t, y, text, color) for t, y, text, color in series if len(t)]
    if not series:
        return
    ax.figure.canvas.draw()                    # need a real transform first
    ys = sorted(ax.transData.transform((t[-1], y[-1]))[1]
                for t, y, _, _ in series)
    label = all(b - a >= MIN_LABEL_GAP_PX for a, b in zip(ys, ys[1:]))
    for t, y, text, color in series:
        ax.plot(t[-1], y[-1], "o", color=color, markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=2, zorder=5,
                clip_on=False)
        if label:
            ax.annotate(text, (t[-1], y[-1]), textcoords="offset points",
                        xytext=(9, 0), va="center", ha="left",
                        fontsize=8, color=INK_2, annotation_clip=False)


def legend(ax, ncols: int) -> None:
    """Legend on its own row ABOVE the panel.

    Inside the axes it would sit on top of the data -- on a dense trace the
    peaks run straight through the legend text -- and boxing it to fix that
    just adds chrome.
    """
    leg = ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0),
                    borderaxespad=0.0, frameon=False, fontsize=8, ncols=ncols)
    for txt in leg.get_texts():
        txt.set_color(INK_2)


def note(ax, x, y, text, **kw) -> None:
    """An annotation on a surface-coloured pad, so a line underneath it does
    not run through the glyphs."""
    ax.annotate(text, (x, y), textcoords="offset points", xytext=(3, 4),
                fontsize=8, color=INK_2, zorder=6,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.2), **kw)


def load_take(rec: Path):
    meta = np.load(rec / "meta.npz")
    frame_ns = meta["timestamp_ns"].astype(np.int64)
    t0 = int(frame_ns[0])

    grip = None
    if (rec / "gripper.npz").exists():
        g = np.load(rec / "gripper.npz")
        grip = {"t": (g["cam_ts_ns"].astype(np.int64) - t0) / 1e9,
                "pos": g["pos"], "load": g["load"],
                # Takes recorded before the controller published its command
                # have no 'goal' at all -- absent, not NaN.
                "goal": g["goal"] if "goal" in g.files else None}

    index = {}
    if (rec / "frames_index.json").exists():
        index = json.loads((rec / "frames_index.json").read_text())
    return (frame_ns - t0) / 1e9, grip, index


def suptitle(fig, title: str, index: dict, rec: Path) -> None:
    # Placed in figure coords above the tight_layout rect, so the two lines
    # keep their spacing whatever the panel count is.
    fig.suptitle(title, fontsize=12, color=INK, x=0.055, ha="left", y=0.985)
    px = 1.0 / fig.get_size_inches()[1] / fig.dpi
    sub = (f"{rec.name}  ·  {index.get('n_frames', '?')} frames @ "
           f"{index.get('fps', 0):.1f} fps  ·  step={index.get('slam_step', '?')}")
    fig.text(0.055, 0.985 - 22 * px, sub, fontsize=8.5, color=INK_2,
             ha="left", va="top")




def plot_gripper(rec: Path, grip: dict, index: dict) -> Path:
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.0), sharex=True)
    fig.patch.set_facecolor(SURFACE)

    t = grip["t"]
    ax = axes[0]
    labels = []
    if grip["goal"] is not None and np.isfinite(grip["goal"]).any():
        ax.plot(t, grip["goal"], color=BLUE, linewidth=1.6,
                solid_joinstyle="round", solid_capstyle="round",
                label="commanded (goal)")
        labels.append((t, grip["goal"], "commanded", BLUE))
    ax.plot(t, grip["pos"], color=ORANGE, linewidth=1.6,
            solid_joinstyle="round", solid_capstyle="round",
            label="measured (pos)")
    labels.append((t, grip["pos"], "measured", ORANGE))
    end_labels(ax, labels)
    # The travel limits are NOT drawn as reference lines: open is ~700 ticks
    # below anything this take reaches, so including it would compress the
    # commanded/measured gap -- the whole subject of the panel -- into a few
    # pixels. They go in the axis label instead.
    span = (f"  ·  travel {int(index['gripper_open_ticks'])}"
            f"–{int(index['gripper_close_ticks'])}"
            if index.get("gripper_open_ticks") is not None else "")
    ax.set_ylabel(f"Finger position\n(ticks){span}", fontsize=9, color=INK_2)
    legend(ax, ncols=2)
    style_axes(ax)

    ax = axes[1]
    ax.axhline(0.0, color=GRID, linewidth=1.2, zorder=1)
    ax.plot(t, grip["load"], color=VIOLET, linewidth=1.6,
            solid_joinstyle="round", solid_capstyle="round")
    end_labels(ax, [(t, grip["load"], "load", VIOLET)])
    ax.set_ylabel("Motor load\n(signed 0.1% PWM)", fontsize=9, color=INK_2)
    ax.set_xlabel("Time since first frame (s)", fontsize=9, color=INK_2)
    style_axes(ax)

    suptitle(fig, "Gripper: commanded vs measured", index, rec)
    fig.tight_layout(rect=(0.0, 0.0, 0.94, 0.90))
    out = rec / "gripper_plot.png"
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", type=Path, help="a take directory")
    args = ap.parse_args()

    rec = args.recording.expanduser().resolve()
    frames_t, grip, index = load_take(rec)

    if grip is not None:
        print("wrote", plot_gripper(rec, grip, index))
    else:
        print("no gripper.npz — skipping the gripper figure")


if __name__ == "__main__":
    main()
