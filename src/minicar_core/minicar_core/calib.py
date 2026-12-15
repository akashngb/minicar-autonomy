"""Camera intrinsic calibration from checkerboard images, plus a synthetic view generator."""
from __future__ import annotations

import glob
import math
import os
from dataclasses import dataclass

import cv2
import numpy as np

from .camera import CameraModel
from .render import Photometric, Renderer, TexturedQuad, checkerboard_texture
from .transforms import inv_T, make_T, rot_x, rpy_to_R


@dataclass
class BoardSpec:
    rows: int = 7  # squares
    cols: int = 10
    square: float = 0.025  # m

    @property
    def pattern(self) -> tuple[int, int]:
        """OpenCV pattern size: inner corners per row, per column."""
        return (self.cols - 1, self.rows - 1)

    def object_points(self) -> np.ndarray:
        """Inner corners on the board plane, row-major, origin at the first corner."""
        nx, ny = self.pattern
        g = np.zeros((nx * ny, 3), np.float32)
        g[:, :2] = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2) * self.square
        return g


@dataclass
class IntrinsicsResult:
    camera: CameraModel
    rms_px: float
    per_view_rms: list[float]
    used_images: list[int]
    image_count: int


def find_board(gray: np.ndarray, board: BoardSpec) -> np.ndarray | None:
    if hasattr(cv2, "findChessboardCornersSB"):
        ok, corners = cv2.findChessboardCornersSB(gray, board.pattern, flags=cv2.CALIB_CB_ACCURACY)
        if ok:
            return corners.reshape(-1, 2).astype(np.float32)
    ok, corners = cv2.findChessboardCorners(gray, board.pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH)
    if not ok:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
    corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), crit)
    return corners.reshape(-1, 2).astype(np.float32)


def calibrate_intrinsics(
    images: list[np.ndarray], board: BoardSpec, k3: bool = True, name: str = "camera"
) -> IntrinsicsResult:
    objp = board.object_points()
    obj_pts, img_pts, used = [], [], []
    h, w = images[0].shape[:2]
    for i, img in enumerate(images):
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        c = find_board(gray, board)
        if c is not None:
            obj_pts.append(objp)
            img_pts.append(c.reshape(-1, 1, 2))
            used.append(i)
    if len(used) < 5:
        raise RuntimeError(f"only {len(used)} usable board views; need >= 5")
    flags = 0 if k3 else cv2.CALIB_FIX_K3
    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, (w, h), None, None, flags=flags)
    per_view = []
    for o, p, r, t in zip(obj_pts, img_pts, rvecs, tvecs):
        proj, _ = cv2.projectPoints(o, r, t, K, D)
        per_view.append(float(np.sqrt(np.mean(np.sum((proj - p) ** 2, axis=2)))))
    cam = CameraModel(w, h, K, D.ravel()[:5], name)
    return IntrinsicsResult(cam, float(rms), per_view, used, len(images))


def load_images(folder: str) -> list[np.ndarray]:
    paths = sorted(
        p for ext in ("png", "jpg", "jpeg", "bmp") for p in glob.glob(os.path.join(folder, f"*.{ext}"))
    )
    return [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in paths]


def synth_board_views(
    cam: CameraModel, board: BoardSpec, n: int, rng: np.random.Generator, photo: Photometric | None = None
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Render ``n`` views of a checkerboard at random poses that fit in the image.

    Returns (images, T_cam_board list). The board frame is the quad frame
    (centre origin, z out of the printed face).
    """
    renderer = Renderer(cam, supersample=2, background_seed=int(rng.integers(1 << 30)))
    margin = 1.0
    tex = checkerboard_texture(board.rows, board.cols, square_px=24, margin_squares=margin)
    bw = (board.cols + 2 * margin) * board.square
    bh = (board.rows + 2 * margin) * board.square
    images, poses = [], []
    corners_q = np.array([[-bw / 2, bh / 2, 0], [bw / 2, bh / 2, 0], [bw / 2, -bh / 2, 0], [-bw / 2, -bh / 2, 0]])
    tries = 0
    while len(images) < n and tries < 50 * n:
        tries += 1
        depth = rng.uniform(0.28, 0.65)
        u = rng.uniform(0.15, 0.85) * cam.width
        v = rng.uniform(0.15, 0.85) * cam.height
        ray = np.linalg.inv(cam.K) @ np.array([u, v, 1.0])
        centre = ray / ray[2] * depth
        R = rot_x(math.pi) @ rpy_to_R(rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(-0.5, 0.5))
        T_cam_board = make_T(R, centre)
        pc = (R @ corners_q.T).T + centre
        if np.any(pc[:, 2] < 0.1):
            continue
        px = cam.project(pc)
        if not np.all(cam.in_image(px, margin=4)):
            continue
        T_world_cam = np.eye(4)
        quad = TexturedQuad(inv_T(T_world_cam) @ T_cam_board, bw, bh, tex)
        images.append(renderer.render(T_world_cam, [quad], photo, rng))
        poses.append(T_cam_board)
    return images, poses
