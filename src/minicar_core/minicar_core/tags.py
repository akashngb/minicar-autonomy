"""AprilTag (tag36h11) detection and 6-DoF pose estimation.

Detection uses OpenCV's ArUco module with the AprilTag 36h11 dictionary
(identical codes to the reference AprilTag library) and sub-pixel corner
refinement (in the synthetic benchmarks it is as accurate as OpenCV's
AprilTag-style refinement and about 10x faster). Pose uses IPPE for planar squares, which returns both
solutions of the planar ambiguity; the lower-reprojection one is kept and the
ratio between the two is reported so callers can reject ambiguous views.

Tag frame (OpenCV/AprilTag convention): origin at tag centre, x right, y up,
z out of the printed face. ``size`` is the edge of the black square.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .camera import CameraModel
from .transforms import make_T, rodrigues

_ARUCO = cv2.aruco
TAG36H11 = _ARUCO.DICT_APRILTAG_36h11
_HAS_NEW_API = hasattr(_ARUCO, "ArucoDetector")


def tag_object_points(size: float) -> np.ndarray:
    """Corner order matches OpenCV's detector: TL, TR, BR, BL (tag viewed head-on)."""
    h = size / 2.0
    return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])


def tag_bits_image(tag_id: int, cells_px: int = 10, margin_cells: int = 1) -> np.ndarray:
    """Printable grayscale tag: 8x8 black-bordered code plus a white margin."""
    dictionary = _ARUCO.getPredefinedDictionary(TAG36H11)
    side = 8 * cells_px
    if hasattr(_ARUCO, "generateImageMarker"):
        img = _ARUCO.generateImageMarker(dictionary, tag_id, side, borderBits=1)
    else:  # OpenCV < 4.7
        img = _ARUCO.drawMarker(dictionary, tag_id, side, borderBits=1)
    m = margin_cells * cells_px
    return cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_CONSTANT, value=255)


@dataclass
class TagDetection:
    tag_id: int
    corners: np.ndarray  # 4x2 pixels, TL TR BR BL


@dataclass
class TagPose:
    tag_id: int
    T_cam_tag: np.ndarray
    reproj_err_px: float
    ambiguity: float  # err(best) / err(second); near 1 means ambiguous
    corners: np.ndarray

    @property
    def distance(self) -> float:
        return float(np.linalg.norm(self.T_cam_tag[:3, 3]))


class TagDetector:
    def __init__(self, refine: str = "subpix"):
        self.dictionary = _ARUCO.getPredefinedDictionary(TAG36H11)
        if _HAS_NEW_API:
            p = _ARUCO.DetectorParameters()
        else:
            p = _ARUCO.DetectorParameters_create()
        p.cornerRefinementMethod = {
            "none": _ARUCO.CORNER_REFINE_NONE,
            "subpix": _ARUCO.CORNER_REFINE_SUBPIX,
            "apriltag": _ARUCO.CORNER_REFINE_APRILTAG,
        }[refine]
        if refine == "subpix":
            p.cornerRefinementWinSize = 3
        self.params = p
        self._det = _ARUCO.ArucoDetector(self.dictionary, p) if _HAS_NEW_API else None

    def detect(self, image: np.ndarray) -> list[TagDetection]:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if self._det is not None:
            corners, ids, _ = self._det.detectMarkers(gray)
        else:
            corners, ids, _ = _ARUCO.detectMarkers(gray, self.dictionary, parameters=self.params)
        if ids is None:
            return []
        return [TagDetection(int(i), c.reshape(4, 2).astype(np.float64)) for i, c in zip(ids.ravel(), corners)]


def estimate_tag_pose(det: TagDetection, size: float, cam: CameraModel) -> TagPose | None:
    obj = tag_object_points(size)
    img = det.corners.reshape(-1, 1, 2)
    n, rvecs, tvecs, errs = cv2.solvePnPGeneric(
        obj, img, cam.K, cam.D, flags=cv2.SOLVEPNP_IPPE_SQUARE, reprojectionError=None
    )
    if n == 0:
        return None
    errs = np.asarray(errs).ravel()
    order = np.argsort(errs)
    best = order[0]
    rvec, tvec = rvecs[best].reshape(3), tvecs[best].reshape(3)
    if tvec[2] <= 0:
        return None
    # Polish on the full reprojection objective.
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, cam.K, cam.D, rvec.copy(), tvec.copy())
    rvec, tvec = rvec.reshape(3), tvec.reshape(3)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, cam.K, cam.D)
    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - det.corners) ** 2, axis=1))))
    amb = float(errs[best] / errs[order[1]]) if n > 1 and errs[order[1]] > 0 else 0.0
    return TagPose(det.tag_id, make_T(rodrigues(rvec), tvec), err, amb, det.corners)


def detect_tag_poses(
    image: np.ndarray, cam: CameraModel, sizes: dict[int, float] | float, detector: TagDetector | None = None
) -> list[TagPose]:
    detector = detector or TagDetector()
    out = []
    for det in detector.detect(image):
        size = sizes if isinstance(sizes, (int, float)) else sizes.get(det.tag_id)
        if size is None:
            continue
        pose = estimate_tag_pose(det, size, cam)
        if pose is not None:
            out.append(pose)
    return out
