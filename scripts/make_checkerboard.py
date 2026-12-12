# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a printable checkerboard calibration target as a PDF.

Pure Python — no dependencies — writes a minimal but valid PDF with the board
drawn at an EXACT physical size, so it calibrates correctly as long as you print
at 100% scale ("actual size", not "fit to page").

The board is specified in SQUARES (e.g. 10x7); OpenCV detects INNER corners, so a
10x7 board gives a (9, 6) pattern_size — pass that same value to
scripts/calibrate_intrinsics.py via --board-squares 10x7.

A "100 mm reference" line is printed below the board: measure it with a ruler
after printing to confirm your printer didn't rescale. Then measure one square
and pass the measured value as --square-mm.

Example:
    uv run python scripts/make_checkerboard.py \
        --squares 10x7 --square-mm 20 --paper letter \
        --out calibration/checkerboard_10x7_20mm.pdf
"""
from __future__ import annotations

import argparse
from pathlib import Path

PT_PER_MM = 72.0 / 25.4
PAPERS_MM = {"letter": (215.9, 279.4), "a4": (210.0, 297.0)}


def mm(x: float) -> float:
    return x * PT_PER_MM


def build_content(page_w, page_h, nx, ny, sq_pt, board_label):
    """Build the PDF content-stream bytes (board + caption + scale reference).

    ``nx``/``ny`` are the square counts placed along the page x/y axes (the board
    may be rotated 90° from the requested cols x rows to fit — same physical
    target either way)."""
    board_w, board_h = nx * sq_pt, ny * sq_pt
    x0 = (page_w - board_w) / 2.0
    # Center the board, nudged up to leave room for the caption/ruler.
    y0 = (page_h - board_h) / 2.0 + mm(12)

    # Paint the page white first: the "white" checker squares are this
    # background showing through, and it guarantees correct rendering in viewers
    # / print pipelines that treat an unpainted page as transparent (black).
    ops = [f"1 1 1 rg 0 0 {page_w:.3f} {page_h:.3f} re f"]
    ops.append("0 0 0 rg")  # fill black
    for r in range(ny):
        for c in range(nx):
            if (r + c) % 2 == 0:
                x = x0 + c * sq_pt
                y = y0 + r * sq_pt
                ops.append(f"{x:.3f} {y:.3f} {sq_pt:.3f} {sq_pt:.3f} re f")

    # Thin outline around the full board bounding box (helps framing).
    ops.append("0.5 w 0 0 0 RG")
    ops.append(f"{x0:.3f} {y0:.3f} {board_w:.3f} {board_h:.3f} re S")

    # 100 mm reference ruler below the board.
    ruler_y = y0 - mm(16)
    ruler_x0 = x0
    ruler_x1 = x0 + mm(100)
    tick = mm(2.5)
    ops.append("1 w")
    ops.append(f"{ruler_x0:.3f} {ruler_y:.3f} m {ruler_x1:.3f} {ruler_y:.3f} l S")
    ops.append(f"{ruler_x0:.3f} {ruler_y - tick:.3f} m {ruler_x0:.3f} {ruler_y + tick:.3f} l S")
    ops.append(f"{ruler_x1:.3f} {ruler_y - tick:.3f} m {ruler_x1:.3f} {ruler_y + tick:.3f} l S")

    def text(x, y, size, s):
        s = s.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
        ops.append(f"BT /F1 {size} Tf {x:.3f} {y:.3f} Td ({s}) Tj ET")

    text(ruler_x1 + mm(3), ruler_y - 4, 11, "<- 100 mm (measure to verify scale)")
    text(x0, ruler_y - mm(10), 12, board_label)
    text(x0, ruler_y - mm(16), 9,
         "Print at 100% / actual size (NOT 'fit to page'). Mount flat. "
         "Measure one square, pass it as --square-mm.")
    return "\n".join(ops).encode("latin-1")


def write_pdf(path: Path, page_w, page_h, content: bytes):
    """Write a minimal single-page PDF with computed xref offsets."""
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w:.3f} {page_h:.3f}] "
         f"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>").encode(),
        (f"<< /Length {len(content)} >>\nstream\n").encode() + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {len(objs) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out)


def main():
    p = argparse.ArgumentParser(description="Generate a checkerboard PDF.")
    p.add_argument("--squares", default="10x7",
                   help="board size in SQUARES, COLSxROWS (default: 10x7)")
    p.add_argument("--square-mm", type=float, default=20.0,
                   help="size of one square in mm (default: 20)")
    p.add_argument("--paper", choices=sorted(PAPERS_MM), default="letter",
                   help="paper size (default: letter)")
    p.add_argument("--out", default=None,
                   help="output PDF path (default: derived from the params)")
    args = p.parse_args()

    cols, rows = (int(v) for v in args.squares.lower().split("x"))
    if cols < 3 or rows < 3:
        p.error("board must be at least 3x3 squares")
    pw_mm, ph_mm = PAPERS_MM[args.paper]
    sq_pt = mm(args.square_mm)
    page_w, page_h = mm(pw_mm), mm(ph_mm)

    side_margin = 10.0   # mm white quiet-zone left/right
    caption_mm = 42.0    # mm reserved below the board for the ruler + caption
    # Try both orientations (the board may be rotated 90° to fit); prefer the
    # one whose long side runs down the page (portrait paper).
    fits = lambda nx, ny: (nx * args.square_mm <= pw_mm - 2 * side_margin
                           and ny * args.square_mm <= ph_mm - 2 * side_margin - caption_mm)
    if fits(rows, cols):        # longer count vertical
        nx, ny = rows, cols
    elif fits(cols, rows):
        nx, ny = cols, rows
    else:
        p.error(
            f"board {cols}x{rows} squares @ {args.square_mm:g}mm "
            f"({cols * args.square_mm:g}x{rows * args.square_mm:g}mm) does not fit "
            f"on {args.paper} ({pw_mm:g}x{ph_mm:g}mm) in either orientation; "
            "reduce --square-mm or --squares.")

    label = (f"Checkerboard {cols}x{rows} squares  |  {args.square_mm:g} mm  |  "
             f"inner corners {cols - 1}x{rows - 1}  "
             f"(use: --board-squares {cols}x{rows} --square-mm {args.square_mm:g})")
    content = build_content(page_w, page_h, nx, ny, sq_pt, label)

    out = Path(args.out) if args.out else Path(
        f"calibration/checkerboard_{cols}x{rows}_{args.square_mm:g}mm_{args.paper}.pdf")
    write_pdf(out, page_w, page_h, content)
    print(f"wrote {out}")
    print(f"  board: {cols}x{rows} squares = {nx * args.square_mm:g}x"
          f"{ny * args.square_mm:g} mm on page, inner corners "
          f"{cols - 1}x{rows - 1}")
    print(f"  paper: {args.paper} ({pw_mm:g}x{ph_mm:g} mm)")
    print("  PRINT AT 100% / ACTUAL SIZE, then verify the 100 mm reference line.")


if __name__ == "__main__":
    main()
