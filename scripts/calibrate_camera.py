#!/usr/bin/env python3
"""Calibrate camera intrinsics from checkerboard images (real car or synthetic).

    # 1. print the board:     python3 scripts/make_targets.py board
    # 2. capture 20-30 views: ros2 run minicar_bringup calib_capture --ros-args -p mode:=images -p out_dir:=calib_imgs
    # 3. calibrate:
    python3 scripts/calibrate_camera.py calib_imgs --rows 7 --cols 10 --square 0.025 --out camera.yaml
    # --synthetic N renders N views of the simulated camera instead (self-test)
"""
import argparse
import json

import numpy as np

import _paths  # noqa: F401
from minicar_core.calib import BoardSpec, calibrate_intrinsics, load_images, synth_board_views
from minicar_core.camera import CameraModel

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("folder", nargs="?", help="folder of board images (png/jpg)")
ap.add_argument("--rows", type=int, default=7, help="squares per column")
ap.add_argument("--cols", type=int, default=10, help="squares per row")
ap.add_argument("--square", type=float, default=0.025, help="square edge (m), measure the print")
ap.add_argument("--out", default="camera.yaml")
ap.add_argument("--synthetic", type=int, default=0)
args = ap.parse_args()

board = BoardSpec(args.rows, args.cols, args.square)
if args.synthetic:
    true = CameraModel.from_fov(640, 480, 70.0, D=[-0.25, 0.08, 0.001, -0.0005, -0.01])
    images, _ = synth_board_views(true, board, args.synthetic, np.random.default_rng(0))
else:
    if not args.folder:
        ap.error("give an image folder or --synthetic N")
    images = load_images(args.folder)
res = calibrate_intrinsics(images, board)
bad = [i for i, e in zip(res.used_images, res.per_view_rms) if e > 3 * np.median(res.per_view_rms)]
report = {
    "rms_px": res.rms_px, "views_used": len(res.used_images), "views_total": res.image_count,
    "fx": res.camera.K[0, 0], "fy": res.camera.K[1, 1], "cx": res.camera.K[0, 2], "cy": res.camera.K[1, 2],
    "D": res.camera.D.tolist(), "outlier_views": bad,
}
res.camera.save(args.out, extra={"calibration_rms_px": float(res.rms_px), "views_used": len(res.used_images)})
print(json.dumps(report, indent=1))
print(f"wrote {args.out}. Good calibrations have rms < 0.5 px; re-shoot outlier views if any.")
if args.synthetic:
    print("synthetic self-test, true K:\n", true.K, "\nrecovered K:\n", res.camera.K)
