"""Car profile: one YAML file with everything car-specific.

Used by the ROS nodes and by the offline scripts, so simulation and the
real car are configured the same way. See ``minicar_bringup/config/*.yaml``.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, fields

import numpy as np
import yaml

from .camera import CameraModel
from .controller import ControllerParams
from .diffdrive import DiffDriveParams
from .localizer import LocalizerParams
from .safety import SafetyLimits
from .scene import TagSpec
from .transforms import make_T, quat_to_R, rpy_to_R


def _fill(cls, d: dict | None):
    d = d or {}
    names = {f.name for f in fields(cls)}
    unknown = set(d) - names
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**d)


@dataclass
class Profile:
    name: str
    drivetrain: DiffDriveParams
    camera: CameraModel
    T_base_cam: np.ndarray
    tags: dict[int, TagSpec]
    controller: ControllerParams = field(default_factory=ControllerParams)
    localizer: LocalizerParams = field(default_factory=LocalizerParams)
    safety: SafetyLimits = field(default_factory=SafetyLimits)
    path: str = ""


def _transform(d: dict) -> np.ndarray:
    xyz = d.get("xyz", [0, 0, 0])
    if "quat_xyzw" in d:
        R = quat_to_R(d["quat_xyzw"])
    elif "rpy_deg" in d:
        R = rpy_to_R(*[math.radians(a) for a in d["rpy_deg"]])
    elif "camera_link_rpy_deg" in d:
        from .scene import R_LINK_OPTICAL

        R = rpy_to_R(*[math.radians(a) for a in d["camera_link_rpy_deg"]]) @ R_LINK_OPTICAL
    else:
        raise ValueError("extrinsics need quat_xyzw, rpy_deg (optical frame) or camera_link_rpy_deg")
    return make_T(R, xyz)


def load_profile(path: str) -> Profile:
    with open(path) as f:
        d = yaml.safe_load(f)
    base = os.path.dirname(os.path.abspath(path))
    cam_d = d["camera"]
    if "calibration_file" in cam_d:
        p = cam_d["calibration_file"]
        cam = CameraModel.load(p if os.path.isabs(p) else os.path.join(base, p))
    else:
        cam = CameraModel.from_fov(cam_d["width"], cam_d["height"], cam_d["hfov_deg"], cam_d.get("D"))
    tags = {}
    for t in d.get("tags", []):
        tags[int(t["id"])] = TagSpec(
            tag_id=int(t["id"]),
            x=float(t.get("x", 0.0)),
            y=float(t.get("y", 0.0)),
            normal_yaw=math.radians(float(t.get("normal_yaw_deg", 0.0))),
            height=float(t["height"]),
            size=float(t["size"]),
        )
    ctrl = dict(d.get("controller", {}))
    if "yaw_tol_deg" in ctrl:
        ctrl["yaw_tol"] = math.radians(ctrl.pop("yaw_tol_deg"))
    return Profile(
        name=d.get("name", os.path.basename(path)),
        drivetrain=_fill(DiffDriveParams, d.get("drivetrain")),
        camera=cam,
        T_base_cam=_transform(d["extrinsics"]),
        tags=tags,
        controller=_fill(ControllerParams, ctrl),
        localizer=_fill(LocalizerParams, d.get("localizer")),
        safety=_fill(SafetyLimits, d.get("safety")),
        path=os.path.abspath(path),
    )
