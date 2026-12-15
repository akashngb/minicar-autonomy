"""Pinhole camera model with OpenCV (plumb-bob) distortion and ROS YAML I/O."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
import yaml


@dataclass
class CameraModel:
    width: int
    height: int
    K: np.ndarray
    D: np.ndarray = field(default_factory=lambda: np.zeros(5))
    name: str = "camera"

    def __post_init__(self):
        self.K = np.asarray(self.K, dtype=float).reshape(3, 3)
        self.D = np.asarray(self.D, dtype=float).reshape(-1)

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float, D=None, name="camera") -> "CameraModel":
        fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        K = np.array([[fx, 0, (width - 1) / 2.0], [0, fx, (height - 1) / 2.0], [0, 0, 1]])
        return cls(width, height, K, np.zeros(5) if D is None else D, name)

    @property
    def fx(self) -> float:
        return float(self.K[0, 0])

    def project(self, pts_cam: np.ndarray) -> np.ndarray:
        """Project Nx3 points in the optical frame to Nx2 pixels (with distortion)."""
        pts = np.asarray(pts_cam, dtype=np.float64).reshape(-1, 1, 3)
        px, _ = cv2.projectPoints(pts, np.zeros(3), np.zeros(3), self.K, self.D)
        return px.reshape(-1, 2)

    def undistort_pixels(self, px: np.ndarray) -> np.ndarray:
        """Distorted pixels -> ideal (undistorted) pixels in the same K."""
        pts = np.asarray(px, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.undistortPoints(pts, self.K, self.D, P=self.K).reshape(-1, 2)

    def in_image(self, px: np.ndarray, margin: float = 0.0) -> np.ndarray:
        px = np.asarray(px).reshape(-1, 2)
        return (
            (px[:, 0] >= margin)
            & (px[:, 0] <= self.width - 1 - margin)
            & (px[:, 1] >= margin)
            & (px[:, 1] <= self.height - 1 - margin)
        )

    # ------------------------------------------------------------ ROS YAML
    def to_ros_yaml_dict(self) -> dict:
        P = np.hstack([self.K, np.zeros((3, 1))])
        return {
            "image_width": int(self.width),
            "image_height": int(self.height),
            "camera_name": self.name,
            "camera_matrix": {"rows": 3, "cols": 3, "data": [float(v) for v in self.K.ravel()]},
            "distortion_model": "plumb_bob",
            "distortion_coefficients": {"rows": 1, "cols": len(self.D), "data": [float(v) for v in self.D]},
            "rectification_matrix": {"rows": 3, "cols": 3, "data": [float(v) for v in np.eye(3).ravel()]},
            "projection_matrix": {"rows": 3, "cols": 4, "data": [float(v) for v in P.ravel()]},
        }

    @classmethod
    def from_ros_yaml_dict(cls, d: dict) -> "CameraModel":
        return cls(
            int(d["image_width"]),
            int(d["image_height"]),
            np.array(d["camera_matrix"]["data"], dtype=float).reshape(3, 3),
            np.array(d["distortion_coefficients"]["data"], dtype=float),
            d.get("camera_name", "camera"),
        )

    def save(self, path: str, extra: dict | None = None) -> None:
        d = self.to_ros_yaml_dict()
        if extra:
            d.update(extra)
        with open(path, "w") as f:
            yaml.safe_dump(d, f, sort_keys=False)

    @classmethod
    def load(cls, path: str) -> "CameraModel":
        with open(path) as f:
            return cls.from_ros_yaml_dict(yaml.safe_load(f))
