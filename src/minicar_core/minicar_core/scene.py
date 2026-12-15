"""World layout: tags on walls, the tag ground (goal) frame, camera mounting."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .render import TexturedQuad
from .tags import tag_bits_image
from .transforms import inv_T, make_T, se2_to_T

# Rotation from a tag's ground frame (x = outward normal, z up) to the tag frame
# (x right as seen by a viewer facing the tag, y up, z = outward normal).
R_GROUND_TAG = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

# Rotation from a ROS body-style camera_link (x fwd, y left, z up) to the
# optical frame (x right, y down, z fwd).
R_LINK_OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


@dataclass
class TagSpec:
    tag_id: int
    x: float  # tag centre projected on the floor, world frame
    y: float
    normal_yaw: float  # direction the printed face points to (rad)
    height: float  # tag centre above the floor (m)
    size: float  # black-square edge (m)

    def T_world_ground(self) -> np.ndarray:
        return se2_to_T((self.x, self.y, self.normal_yaw))

    def T_ground_tag(self) -> np.ndarray:
        return T_ground_tag(self.height)

    def T_world_tag(self) -> np.ndarray:
        return self.T_world_ground() @ self.T_ground_tag()

    def quad(self, cells_px: int = 12) -> TexturedQuad:
        tex = tag_bits_image(self.tag_id, cells_px=cells_px, margin_cells=1)
        full = self.size * 10.0 / 8.0  # 8 code cells + 1 white cell each side
        return TexturedQuad(self.T_world_tag(), full, full, tex)


def T_ground_tag(height: float) -> np.ndarray:
    return make_T(R_GROUND_TAG, [0.0, 0.0, height])


def T_tag_ground(height: float) -> np.ndarray:
    return inv_T(T_ground_tag(height))


def camera_mount(x: float, y: float, z: float, pitch_down: float, yaw: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """T_base_optical for a camera at (x, y, z) on the base, pitched down by ``pitch_down`` rad."""
    from .transforms import rpy_to_R

    R_base_link = rpy_to_R(roll, pitch_down, yaw)
    return make_T(R_base_link @ R_LINK_OPTICAL, [x, y, z])


def default_tag(tag_id: int = 0) -> TagSpec:
    """Default sim layout: tag on a wall at x=0 facing +x, centre 0.25 m high."""
    return TagSpec(tag_id=tag_id, x=0.0, y=0.0, normal_yaw=0.0, height=0.25, size=0.12)


def default_camera_mount() -> np.ndarray:
    return camera_mount(0.12, 0.0, 0.20, math.radians(8.0))


__all__ = [
    "TagSpec",
    "T_ground_tag",
    "T_tag_ground",
    "camera_mount",
    "default_tag",
    "default_camera_mount",
    "R_GROUND_TAG",
    "R_LINK_OPTICAL",
]
