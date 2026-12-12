# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark report over the TUM metrics: ATE (translation + rotation), RPE
(translation + rotation, averaged over Δ), runtime, and lost-track — per demo and
aggregated.

Metrics are computed by `slam/eval/tum_metrics.py`, following Sturm et al.
(IROS 2012). ATE translation is reported as root-mean-square error.

Outputs under --out:
  metrics.json        per-recording and aggregate statistics
  metrics.md          per-demo and aggregate tables
  README.md           what each metric means and how lost-track is decided
  <demo>.png          six panels per demo
  aggregate.png       the same, averaged over demos that did not lose track

Usage:
  PYTHONPATH=$PWD .venv/bin/python -m slam.eval.tum_report \\
      --recordings /path/to/session/*_rect_masked \\
      --out /path/to/results/tum --deltas 1 5 10
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from slam.eval.evaluation import eval_backend, load_gt
from slam.eval.tum_metrics import ate, rpe_averaged
from slam.result import SlamResult

METHODS = [("cuvslam", "cuVSLAM stereo", "#76B900")]
EXCLUDED = []
COVERAGE_GATE = 0.90
FIGURE_SKIP = set()


def collect(rec: Path, gt_source: str, deltas: list[int]) -> dict:
    gt = load_gt(rec, gt_source)
    fps = json.loads((rec / "calib.json").read_text())["fps"]
    n_gt_valid = int(np.count_nonzero(gt[2]))
    out = {"recording": rec.name, "fps": fps, "n_gt_valid": n_gt_valid, "methods": {}}

    for key, label, _ in METHODS + [(k, l, None) for k, l, _ in EXCLUDED]:
        ev = eval_backend(rec, key, "se3", gt)
        if ev is None:
            continue
        res = SlamResult.load(rec / "slam" / key)
        # Account for subsampling when computing expected trajectory coverage.
        stride = int(res.meta.get("run_params", {}).get("stride", 1) or 1)
        expected = max(1, int(np.ceil(n_gt_valid / stride)))
        cov = ev["n_matched"] / expected

        # Skip non-finite poses so alignment failure cannot abort the report.
        if not (np.isfinite(ev["est"]).all() and np.isfinite(ev["gt"]).all()):
            print(f"[tum] {rec.name}: {key} has non-finite poses — not scored")
            continue
        try:
            a = ate(ev["est"], ev["gt"])
            a_s = ate(ev["est"], ev["gt"], with_scale=True)
        except np.linalg.LinAlgError as e:
            print(f"[tum] {rec.name}: {key} alignment failed ({e}) — not scored")
            continue
        # Compute Sim(3)-aligned metrics on the same matched pairs to diagnose scale.
        ts = (ev["t_rel"] * 1e9).astype(np.int64)
        r = rpe_averaged(ev["est"], ev["gt"], ts, deltas, fps)
        out["methods"][key] = {
            "label": label, "n_matched": int(ev["n_matched"]),
            "expected": expected, "stride": stride, "coverage": float(cov),
            "lost_track": bool(cov < COVERAGE_GATE),
            "runtime_s": float(res.meta.get("runtime_s") or float("nan")),
            # Preserve any runtime components reported by the tracking worker.
            "runtime_breakdown": res.meta.get("runtime_breakdown") or {},
            "sim3_scale": float(ev["sim3_scale"]),
            "ate_trans_mm": {k: 1000 * v for k, v in a["trans_m"].items() if k != "n"},
            "ate_rot_deg": {k: v for k, v in a["rot_deg"].items() if k != "n"},
            "ate_trans_mm_sim3": {k: 1000 * v for k, v in a_s["trans_m"].items() if k != "n"},
            "ate_rot_deg_sim3": {k: v for k, v in a_s["rot_deg"].items() if k != "n"},
            "sensor_offset_deg": a["sensor_offset_deg"],
            "rpe_trans_mm_avg": 1000 * r["avg_trans_rmse_m"],
            "rpe_rot_deg_avg": r["avg_rot_rmse_deg"],
            "rpe_per_delta": {int(d): {"trans_mm": 1000 * v["trans_m"]["rmse"],
                                       "rot_deg": v["rot_deg"]["rmse"],
                                       "n_pairs": v["n_pairs"]}
                              for d, v in r["per_delta"].items()},
        }
    return out


DELTA_LABEL = "?"          # set by main(); only meaningful for the RPE panels


def draw_figure(fig, demo: dict, title: str) -> None:
    """3x2 grid: ATE on the top row, runtime on the centre-left, RPE on the
    bottom row. The centre-right cell is deliberately empty -- runtime is one
    panel and padding it with a second would imply a pairing that is not there.

    There is no lost-track panel: a run that lost track is instead drawn HATCHED
    and faded in every panel, and the counts stay in metrics.md / metrics.json.
    Encoding it on the bars rather than in a separate panel keeps the caveat
    attached to the number it qualifies.
    """
    import matplotlib.pyplot as plt

    keys = [k for k, _, _ in METHODS
            if k in demo["methods"] and k not in FIGURE_SKIP]
    m = [demo["methods"][k] for k in keys]
    labels = [d["label"] for d in m]
    colours = [c for k, _, c in METHODS if k in demo["methods"] and k not in FIGURE_SKIP]
    is_agg = "n_demos_run" in m[0]
    lost = [(d["n_demos_lost"] > 0) if is_agg else d["lost_track"] for d in m]
    x = np.arange(len(keys))

    gs = fig.add_gridspec(3, 2, hspace=0.55, wspace=0.22)
    ax_at, ax_ar = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_rt = fig.add_subplot(gs[1, 0])
    ax_pt, ax_pr = fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])

    def bars(ax, vals, ylab, fmt="{:.1f}"):
        for i, (v, c, l) in enumerate(zip(vals, colours, lost)):
            if not np.isfinite(v):
                ax.text(i, 0, "n/a", ha="center", va="bottom", fontsize=7, color="#888")
                continue
            ax.bar(i, v, color=c, alpha=0.45 if l else 1.0,
                   hatch="//" if l else None, edgecolor="white", linewidth=0.6)
            ax.annotate(fmt.format(v), (i, v), textcoords="offset points",
                        xytext=(0, 2), ha="center", fontsize=7.5)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6.5)
        ax.set_ylabel(ylab, fontsize=9)
        ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    bars(ax_at, [d["ate_trans_mm"]["rmse"] for d in m], "ATE translation RMSE (mm)")
    bars(ax_ar, [d["ate_rot_deg"]["rmse"] for d in m], "ATE rotation RMSE (deg)", "{:.2f}")
    bars(ax_pt, [d["rpe_trans_mm_avg"] for d in m], "RPE translation RMSE (mm)")
    bars(ax_pr, [d["rpe_rot_deg_avg"] for d in m], "RPE rotation RMSE (deg)", "{:.2f}")
    ax_at.set_title(title, fontsize=10, loc="left")
    # Delta is a parameter of RPE ONLY -- ATE is a per-frame absolute residual
    # after one global alignment and has no time interval in its definition. Label
    # it on the RPE panels so the top row cannot be read as Delta-dependent.
    for ax in (ax_pt, ax_pr):
        ax.set_title(f"averaged over Δ = {DELTA_LABEL} frames", fontsize=8,
                     loc="left", color="#555")

    for i, (d, c) in enumerate(zip(m, colours)):
        rt = d["runtime_s"]
        if np.isfinite(rt):
            ax_rt.bar(i, rt, color=c, alpha=0.45 if lost[i] else 1.0)
            ax_rt.annotate(f"{rt:.0f}", (i, rt), ha="center", va="bottom", fontsize=7.5)
    ax_rt.set_xticks(x); ax_rt.set_xticklabels(labels, fontsize=6.5)
    ax_rt.set_ylabel("runtime (s)", fontsize=9)
    ax_rt.grid(axis="y", alpha=0.25); ax_rt.set_axisbelow(True)
    for sp in ("top", "right"):
        ax_rt.spines[sp].set_visible(False)
    note = "hatched + faded = lost track"
    ax_rt.set_title(note, fontsize=7.5, loc="left", color="#555")


def _dataset_title(recordings) -> str:
    """Label the report after the data it was actually run on.

    The longest common prefix of the recording names, trimmed at a separator so a
    partial token never survives.  Falls back to the single recording's name, or
    "TUM" when the names share nothing.
    """
    names = [Path(r).name for r in recordings]
    if len(names) == 1:
        return names[0]
    pre = os.path.commonprefix(names)
    pre = pre[:max((pre.rfind(c) for c in "_-"), default=-1)]
    return pre or "TUM"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recordings", nargs="+", type=Path, required=True)
    ap.add_argument("--gt-source", choices=["fiducial"], default="fiducial")
    ap.add_argument("--deltas", nargs="+", type=int, default=[1, 5, 10])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", default=None,
                    help="dataset label for the figure/markdown headings. Default: "
                         "the longest common prefix of the recording names.")
    args = ap.parse_args()

    title = args.title or _dataset_title(args.recordings)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    global DELTA_LABEL
    DELTA_LABEL = ", ".join(str(x) for x in args.deltas)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    demos = [collect(r.resolve(), args.gt_source, args.deltas) for r in args.recordings]
    for d in demos:
        print(f"[tum] {d['recording']}: {len(d['methods'])} methods", flush=True)

    # ---- aggregate: average only over demos where the method held track --------
    agg = {"recording": "AGGREGATE", "fps": float("nan"),
           "n_gt_valid": sum(d["n_gt_valid"] for d in demos), "methods": {}}
    for key, label, _ in METHODS:
        got = [d["methods"][key] for d in demos if key in d["methods"]]
        if not got:
            continue
        ok = [g for g in got if not g["lost_track"]]
        src = ok or got
        agg["methods"][key] = {
            "label": label,
            "n_demos_run": len(got), "n_demos_scored": len(ok),
            # A per-demo boolean does not aggregate to a boolean. Methods 7 and 8
            # hold track on some demos and lose it on others; collapsing that to
            # "ok" while displaying a sub-gate mean coverage misreports both. Carry
            # the COUNT, and mark the row lost only if it never held track.
            "n_demos_lost": len(got) - len(ok),
            "lost_track": len(ok) == 0,
            "lost_on": [d["recording"] for d in demos
                        if key in d["methods"] and d["methods"][key]["lost_track"]],
            "coverage": float(np.mean([g["coverage"] for g in got])),
            "coverage_scored": (float(np.mean([g["coverage"] for g in ok]))
                                if ok else float("nan")),
            "runtime_s": float(np.mean([g["runtime_s"] for g in got])),
            "runtime_breakdown": {
                k: float(np.mean([g["runtime_breakdown"][k] for g in got
                                  if isinstance(g["runtime_breakdown"].get(k), (int, float))]))
                for k in ("map_s", "track_s")
                if any(isinstance(g["runtime_breakdown"].get(k), (int, float)) for g in got)},
            "n_matched": int(sum(g["n_matched"] for g in got)),
            "expected": int(sum(g["expected"] for g in got)),
            "sim3_scale": float(np.mean([g["sim3_scale"] for g in got])),
            "ate_trans_mm": {"rmse": float(np.mean([g["ate_trans_mm"]["rmse"] for g in src]))},
            "ate_rot_deg": {"rmse": float(np.mean([g["ate_rot_deg"]["rmse"] for g in src]))},
            "ate_trans_mm_sim3": {"rmse": float(np.mean([g["ate_trans_mm_sim3"]["rmse"] for g in src]))},
            "ate_rot_deg_sim3": {"rmse": float(np.mean([g["ate_rot_deg_sim3"]["rmse"] for g in src]))},
            "rpe_trans_mm_avg": float(np.mean([g["rpe_trans_mm_avg"] for g in src])),
            "rpe_rot_deg_avg": float(np.mean([g["rpe_rot_deg_avg"] for g in src])),
        }

    # Record the alignment/scale convention IN the artefact. Without it the numbers
    # cannot be interpreted from the file alone: an ATE at fixed scale 1 and an ATE
    # with the scale freed differ by ~4x on this rig, and nothing else in the JSON
    # says which one these are.
    alignment = {
        "ate": {
            "method": "Umeyama (SVD) on camera centres",
            "scale": "FIXED 1.0 — SE(3); the fitted scale is NOT used",
            "rotation": "constant body-frame (sensor convention) offset removed; "
                        "the raw paper value is in each method's rot_raw_deg",
        },
        "rpe": {
            "method": "none — relative motions only, so alignment-invariant",
            "scale": "none applied; measured on the raw metric estimate",
        },
        "ate_sim3": {
            "fields": "ate_trans_mm_sim3 / ate_rot_deg_sim3",
            "method": "Umeyama (SVD) on camera centres — the SAME matched pairs "
                      "as the SE(3) ATE, realigned with the scale FREED",
            "scale": "FITTED from GT — this is the 'scale with GT to get metric' "
                     "figure. It answers 'how good is the SHAPE', with scale error "
                     "removed.",
            "use": "SECONDARY. ate_trans_mm (SE(3)) remains the headline number. "
                   "Sim(3) alignment removes scale error, so inspect its fitted "
                   "scale alongside the metric accuracy.",
        },
        "sim3_scale_field": "DIAGNOSTIC ONLY — reported, never used to score. The "
                            "SCORED Sim(3) numbers are ate_*_sim3.",
        "caveat": "Translation metrics with scale fixed to one include scale error. "
                  "Sim(3)-aligned translation metrics remove that component and "
                  "must be distinguished from metric tracking accuracy.",
    }
    (out / "metrics.json").write_text(json.dumps(
        {"deltas": args.deltas, "gt_source": args.gt_source,
         "coverage_gate": COVERAGE_GATE, "alignment": alignment,
         "excluded": EXCLUDED, "demos": demos, "aggregate": agg}, indent=2))

    # ---- figures --------------------------------------------------------------
    for d in demos + [agg]:
        fig = plt.figure(figsize=(13, 11))
        draw_figure(fig, d, d["recording"])
        fig.suptitle(f"{title} — TUM metrics vs fiducial GT — {d['recording']}",
                     fontsize=12)
        name = "aggregate.png" if d is agg else f"{d['recording']}.png"
        fig.savefig(out / name, dpi=130)
        plt.close(fig)

    # ---- markdown -------------------------------------------------------------
    md = [f"# {title} — TUM metrics (ATE / RPE / runtime / lost-track)", "",
          f"GT `{args.gt_source}` · Δ = {args.deltas} frames · lost-track gate "
          f"= coverage < {100*COVERAGE_GATE:.0f}% of each method's OWN expected output.",
          "", "ATE and RPE are RMSE (Sturm et al. eq. 2 and 5). RPE columns are the "
          "mean of the per-Δ RMSEs (eq. 3 over the listed Δ).", ""]
    for d in demos + [agg]:
        is_agg = d is agg
        md += [f"## {d['recording']}", ""]
        if is_agg:
            md += ["Metric columns average ONLY the demos where the method held "
                   "track, so rows with `lost on` > 0 are scored on a different "
                   "(easier) subset than rows with 0 — they are not directly "
                   "comparable to each other.", "",
                   "| method | demos scored | lost on | cov (scored) | ATE trans (mm) "
                   "| ATE rot (deg) | ATE trans Sim(3) (mm) | RPE trans (mm) "
                   "| RPE rot (deg) | runtime (s) | Sim(3) scale |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        else:
            md += ["| method | n / expected | cov | lost | ATE trans (mm) "
                   "| ATE rot (deg) | ATE trans Sim(3) (mm) | RPE trans (mm) "
                   "| RPE rot (deg) | runtime (s) | Sim(3) scale |",
                   "|---|---:|---:|:--:|---:|---:|---:|---:|---:|---:|---:|"]
        for key, label, _ in METHODS:
            m = d["methods"].get(key)
            if m is None:
                continue
            lab = label.replace(chr(10), " ")
            tail = (f"{m['ate_trans_mm']['rmse']:.1f} | {m['ate_rot_deg']['rmse']:.2f} | "
                    f"{m['ate_trans_mm_sim3']['rmse']:.1f} | "
                    f"{m['rpe_trans_mm_avg']:.1f} | {m['rpe_rot_deg_avg']:.2f} | "
                    f"{m['runtime_s']:.0f} | {m['sim3_scale']:.3f} |")
            if is_agg:
                cs = m["coverage_scored"]
                md.append(f"| {lab} | {m['n_demos_scored']}/{m['n_demos_run']} | "
                          f"{m['n_demos_lost']} | "
                          f"{'—' if not np.isfinite(cs) else f'{100*cs:.0f}%'} | {tail}")
            else:
                md.append(f"| {lab} | {m['n_matched']}/{m['expected']} | "
                          f"{100*m['coverage']:.0f}% | "
                          f"{'**LOST**' if m['lost_track'] else 'ok'} | {tail}")
        md.append("")
        if d is not agg:
            md += ["Per-Δ RPE translation RMSE (mm):", "",
                   "| method | " + " | ".join(f"Δ={x}" for x in args.deltas) + " |",
                   "|---" * (1 + len(args.deltas)) + "|"]
            for key, label, _ in METHODS:
                m = d["methods"].get(key)
                if m is None:
                    continue
                cells = " | ".join(
                    (f"{m['rpe_per_delta'][d_]['trans_mm']:.1f}"
                     if d_ in m["rpe_per_delta"] else "—") for d_ in args.deltas)
                md.append(f"| {label.replace(chr(10),' ')} | {cells} |")
            md.append("")
    (out / "metrics.md").write_text("\n".join(md) + "\n")

    (out / "README.md").write_text(f"""# {title} — TUM metric report

Computed by `slam/eval/tum_metrics.py`, following Sturm et al.,
*A Benchmark for the Evaluation of RGB-D SLAM Systems* (IROS 2012).

## Metrics

**ATE translation** (eq. 4-5). `F_i := Q_i^-1 S P_i` where `S` is the Umeyama
least-squares alignment with **scale forced to 1**; reported as RMSE of
`||trans(F_i)||`. Because the alignment is global, error at a frame reflects the
whole trajectory, not drift accumulated up to that frame.

**ATE rotation.** Not in the paper (which evaluates translation only). The
rotational analogue: geodesic angle of `rot(F_i)`, after removing the CONSTANT
body-frame offset between the SLAM camera frame and the GT optical frame — a
calibration convention, not tracking error. The raw value is in `metrics.json`
as `rot_raw_deg`.

**RPE** (eq. 1-2). `E_i := (Q_i^-1 Q_i+Δ)^-1 (P_i^-1 P_i+Δ)`, RMSE per Δ, then
averaged over Δ = {args.deltas} (eq. 3 restricted to those Δ). Uses relative
motions only, so it is invariant to the alignment — but NOT to scale. Δ is matched
on TIMESTAMPS, not array index: invalid-GT frames are dropped, so index spacing is
not a reliable proxy for elapsed time.

**Lost track.** Coverage < {100*COVERAGE_GATE:.0f}% of each method's OWN expected
output, accounting for any configured frame stride.

**Runtime.** Wall clock for the SLAM run, from its `meta.json`.

## Reading these numbers

`Sim(3) scale` is a diagnostic of trajectory scale. Metric stereo tracking should
produce a value near one. Scale error affects translation metrics. Fiducial
measurement noise also contributes to RPE, particularly at short frame offsets.

## Files

| file | contents |
|---|---|
| `metrics.json` | per-recording and aggregate statistics |
| `metrics.md` | per-demo and aggregate tables |
| `<demo>.png` | six panels: ATE trans, ATE rot, RPE trans, RPE rot, lost-track, runtime |
| `aggregate.png` | the same, averaged over demos where the method held track |
""")
    print(f"[tum] wrote {out}/metrics.{{json,md}} and {len(demos)+1} figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
