#!/usr/bin/env python3
"""Tag pose accuracy on rendered images with known ground truth. SIMULATION RESULTS.

Random viewpoints of a 0.12 m tag36h11 from the simulated car camera (640x480,
70° HFOV, barrel distortion, sensor noise σ=2 grey levels, blur σ=0.6 px),
binned by camera-to-tag distance.

    python3 scripts/eval_tag_pose.py
"""
import math
import os

import numpy as np

import _paths
from minicar_core.camera import CameraModel
from minicar_core.render import Renderer
from minicar_core.scene import T_tag_ground, default_camera_mount, default_tag
from minicar_core.tags import TagDetector, detect_tag_poses
from minicar_core.transforms import T_to_se2, inv_T, pose_error, se2_to_T, wrap_angle
from minicar_core.trials import write_json

D = [-0.25, 0.08, 0.001, -0.0005, -0.01]
cam = CameraModel.from_fov(640, 480, 70.0, D=D)
tag = default_tag()
mount = default_camera_mount()
r = Renderer(cam)
det = TagDetector()
rng = np.random.default_rng(0)
bins = [(0.3, 0.6), (0.6, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5)]
N = 60
out = {"source": "simulation", "command": "python3 scripts/eval_tag_pose.py", "per_bin": []}
for lo, hi in bins:
    e6, e2, n_det = [], [], 0
    for _ in range(N):
        d = rng.uniform(lo, hi)  # camera-to-tag distance along the floor
        base_d = d + mount[0, 3]
        T_world_base = se2_to_T((base_d, rng.uniform(-0.2, 0.2) * d, math.pi + rng.uniform(-0.25, 0.25)))
        T_world_cam = T_world_base @ mount
        poses = detect_tag_poses(r.render(T_world_cam, [tag.quad()], rng=rng), cam, tag.size, det)
        if not poses:
            continue
        n_det += 1
        dt, dR = pose_error(poses[0].T_cam_tag, inv_T(T_world_cam) @ tag.T_world_tag())
        e6.append((dt * 1e3, math.degrees(dR)))
        est = T_to_se2(mount @ poses[0].T_cam_tag @ T_tag_ground(tag.height))
        true = T_to_se2(inv_T(T_world_base) @ tag.T_world_ground())
        e2.append((math.hypot(*(est[:2] - true[:2])) * 1e3, abs(math.degrees(wrap_angle(est[2] - true[2])))))
    e6, e2 = np.array(e6), np.array(e2)
    row = {
        "range_m": [lo, hi], "views": N, "detected": n_det,
        "trans_mm_median": float(np.median(e6[:, 0])), "trans_mm_p95": float(np.percentile(e6[:, 0], 95)),
        "rot_deg_median": float(np.median(e6[:, 1])), "rot_deg_p95": float(np.percentile(e6[:, 1], 95)),
        "planar_xy_mm_median": float(np.median(e2[:, 0])), "planar_yaw_deg_median": float(np.median(e2[:, 1])),
    }
    out["per_bin"].append(row)
    print(f"[SIMULATION] {lo:.1f}-{hi:.1f} m: detected {n_det}/{N}, 6-DoF translation median {row['trans_mm_median']:.1f} mm "
          f"(p95 {row['trans_mm_p95']:.1f}), rotation median {row['rot_deg_median']:.2f} deg (p95 {row['rot_deg_p95']:.2f})")
os.makedirs(os.path.join(_paths.RESULTS, "sim"), exist_ok=True)
write_json(os.path.join(_paths.RESULTS, "sim", "tag_pose.json"), out)
