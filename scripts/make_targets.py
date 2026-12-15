#!/usr/bin/env python3
"""Printable calibration targets at exact scale (PNG with DPI metadata).

    python3 scripts/make_targets.py tag --id 0 --size-mm 120      # tag36h11, black square = 120 mm
    python3 scripts/make_targets.py board --rows 7 --cols 10 --square-mm 25
Print at 100% (no 'fit to page') and measure the result; use the measured size in the profile.
"""
import argparse

import cv2
import numpy as np

import _paths  # noqa: F401
from minicar_core.render import checkerboard_texture
from minicar_core.tags import tag_bits_image

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("kind", choices=["tag", "board"])
ap.add_argument("--id", type=int, default=0)
ap.add_argument("--size-mm", type=float, default=120.0)
ap.add_argument("--rows", type=int, default=7)
ap.add_argument("--cols", type=int, default=10)
ap.add_argument("--square-mm", type=float, default=25.0)
ap.add_argument("--dpi", type=int, default=300)
ap.add_argument("--out", default=None)
a = ap.parse_args()
px_per_mm = a.dpi / 25.4
if a.kind == "tag":
    cell = max(1, int(round(a.size_mm / 8 * px_per_mm)))
    img = tag_bits_image(a.id, cells_px=cell, margin_cells=2)
    out = a.out or f"tag36h11_id{a.id}_{a.size_mm:.0f}mm.png"
    note = f"tag36h11 id {a.id}: black square {8 * cell / px_per_mm:.1f} mm"
else:
    sq = int(round(a.square_mm * px_per_mm))
    img = checkerboard_texture(a.rows, a.cols, square_px=sq, margin_squares=1)
    out = a.out or f"board_{a.rows}x{a.cols}_{a.square_mm:.0f}mm.png"
    note = f"checkerboard {a.rows}x{a.cols} squares of {sq / px_per_mm:.2f} mm"
ok, buf = cv2.imencode(".png", img)
data = bytearray(buf.tobytes())
# Insert a pHYs chunk so printers know the physical scale.
import struct
import zlib

ppm = int(round(a.dpi / 0.0254))
chunk = b"pHYs" + struct.pack(">IIB", ppm, ppm, 1)
phys = struct.pack(">I", 9) + chunk + struct.pack(">I", zlib.crc32(chunk) & 0xFFFFFFFF)
data[33:33] = phys  # right after the IHDR chunk
open(out, "wb").write(bytes(data))
print(f"wrote {out} ({img.shape[1]}x{img.shape[0]} px at {a.dpi} dpi): {note}")
del np
