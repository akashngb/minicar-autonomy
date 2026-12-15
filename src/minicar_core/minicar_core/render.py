"""Minimal pinhole renderer for planar textured quads (tags, calibration boards).

Used to generate synthetic camera images with exact ground truth. Rendering is
done on a padded, supersampled ideal-pinhole canvas, box-filtered (area
sampling), then remapped through the lens distortion model so that the
distorted output is consistent with ``CameraModel.project``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .camera import CameraModel
from .transforms import inv_T


@dataclass
class TexturedQuad:
    """A planar rectangle. Frame: centre origin, x right, y up, z out of the face."""

    T_world_quad: np.ndarray
    width: float  # physical extent of the texture (m)
    height: float
    texture: np.ndarray  # uint8 grayscale, row 0 = top (+y)

    def corners_quad(self) -> np.ndarray:
        w, h = self.width / 2.0, self.height / 2.0
        return np.array([[-w, h, 0.0], [w, h, 0.0], [w, -h, 0.0], [-w, -h, 0.0]])


@dataclass
class Photometric:
    gain: float = 1.0
    offset: float = 0.0
    noise_sigma: float = 2.0  # grey levels
    blur_sigma: float = 0.6  # pixels (optics + motion)
    black: float = 25.0
    white: float = 225.0


class Renderer:
    def __init__(self, cam: CameraModel, supersample: int = 2, background_seed: int = 0, background_level=110.0):
        self.cam = cam
        self.ss = int(supersample)
        W, H = cam.width, cam.height
        # Distorted pixel grid -> ideal pinhole pixels.
        uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        grid = np.stack([uu.ravel(), vv.ravel()], axis=1)
        ideal = cam.undistort_pixels(grid) if np.any(cam.D != 0) else grid
        lo = ideal.min(axis=0)
        hi = ideal.max(axis=0)
        self.pad = int(math.ceil(max(0.0, -lo[0], -lo[1], hi[0] - (W - 1), hi[1] - (H - 1)))) + 2
        M, ss = self.pad, self.ss
        self.canvas_size = ((W + 2 * M) * ss, (H + 2 * M) * ss)
        Kc = cam.K.copy()
        Kc[0, 0] *= ss
        Kc[1, 1] *= ss
        Kc[0, 1] *= ss
        Kc[0, 2] = (cam.K[0, 2] + M) * ss + (ss - 1) / 2.0
        Kc[1, 2] = (cam.K[1, 2] + M) * ss + (ss - 1) / 2.0
        self.Kc = Kc
        # cv2.blur with an even kernel is centred half a canvas pixel early;
        # compensate so the area-sampled canvas is read at the right place.
        shift = ss // 2 - (ss - 1) / 2.0
        cx = (ideal[:, 0] + M) * ss + (ss - 1) / 2.0 + shift
        cy = (ideal[:, 1] + M) * ss + (ss - 1) / 2.0 + shift
        self.mapx = cx.reshape(H, W).astype(np.float32)
        self.mapy = cy.reshape(H, W).astype(np.float32)
        rng = np.random.default_rng(background_seed)
        small = rng.normal(0.0, 1.0, (self.canvas_size[1] // 32 + 2, self.canvas_size[0] // 32 + 2))
        lowfreq = cv2.resize(small, self.canvas_size, interpolation=cv2.INTER_CUBIC)
        fine = cv2.GaussianBlur(rng.normal(0.0, 1.0, (self.canvas_size[1], self.canvas_size[0])), (0, 0), 1.5)
        self.background = (background_level + 18.0 * lowfreq + 10.0 * fine).astype(np.float32)

    def render(
        self,
        T_world_cam: np.ndarray,
        quads: list[TexturedQuad],
        photo: Photometric | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Render a grayscale uint8 image seen from optical frame ``T_world_cam``."""
        photo = photo or Photometric()
        rng = rng or np.random.default_rng()
        canvas = self.background.copy()
        T_cam_world = inv_T(T_world_cam)
        items = []
        for q in quads:
            T_cam_q = T_cam_world @ q.T_world_quad
            pc = (T_cam_q[:3, :3] @ q.corners_quad().T).T + T_cam_q[:3, 3]
            if np.any(pc[:, 2] < 0.05):
                continue
            # Face must point towards the camera.
            if T_cam_q[:3, 2] @ (-T_cam_q[:3, 3]) <= 0:
                continue
            items.append((float(np.mean(pc[:, 2])), q, pc))
        for _, q, pc in sorted(items, key=lambda it: -it[0]):
            p = (self.Kc @ (pc / pc[:, 2:3]).T).T[:, :2].astype(np.float32)
            ht, wt = q.texture.shape[:2]
            src = np.array([[-0.5, -0.5], [wt - 0.5, -0.5], [wt - 0.5, ht - 0.5], [-0.5, ht - 0.5]], np.float32)
            Hm = cv2.getPerspectiveTransform(src, p)
            tex = photo.black + (q.texture.astype(np.float32) / 255.0) * (photo.white - photo.black)
            cv2.warpPerspective(
                tex, Hm, self.canvas_size, dst=canvas, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT
            )
        if self.ss > 1:
            canvas = cv2.blur(canvas, (self.ss, self.ss))
        img = cv2.remap(canvas, self.mapx, self.mapy, cv2.INTER_LINEAR)
        if photo.blur_sigma > 0:
            img = cv2.GaussianBlur(img, (0, 0), photo.blur_sigma)
        img = photo.gain * img + photo.offset
        if photo.noise_sigma > 0:
            img = img + rng.normal(0.0, photo.noise_sigma, img.shape).astype(np.float32)
        return np.clip(img, 0, 255).astype(np.uint8)


def checkerboard_texture(rows: int, cols: int, square_px: int = 20, margin_squares: float = 1.0) -> np.ndarray:
    """Checkerboard with ``rows`` x ``cols`` squares and a white margin."""
    board = np.zeros((rows * square_px, cols * square_px), np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 1:
                board[r * square_px : (r + 1) * square_px, c * square_px : (c + 1) * square_px] = 255
    m = int(round(margin_squares * square_px))
    return cv2.copyMakeBorder(board, m, m, m, m, cv2.BORDER_CONSTANT, value=255)


def checkerboard_inner_corners(rows: int, cols: int, square: float) -> np.ndarray:
    """Inner-corner positions in the board (quad) frame, row-major from top-left.

    Matches the ordering returned by ``cv2.findChessboardCorners`` for a board
    whose top-left square is black, viewed head-on.
    """
    pts = []
    for r in range(1, rows):
        for c in range(1, cols):
            pts.append([-cols * square / 2.0 + c * square, rows * square / 2.0 - r * square, 0.0])
    return np.array(pts)
