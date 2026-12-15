"""Camera-to-base (eye-in-hand) calibration for a ground vehicle.

The classical hand-eye formulation AX = XB (Tsai, Park, ...) needs rotations
about at least two non-parallel axes. A car on a flat floor only rotates about
the vertical axis, so the camera height (translation along that axis) is
unobservable from motion alone. :func:`classic_handeye` shows this.

:func:`calibrate_base_camera` instead solves AX = YB jointly for
X = T_base_cam and Y = T_odom_tag, minimising tag-corner reprojection error
over all stations. It fixes the gauge with one physical measurement: the tag
centre height above the floor (which the odom frame's z = 0 plane is). Its
residuals:

* ``rms_px``: RMS reprojection error of the tag corners;
* ``consistency_mm`` / ``consistency_deg``: spread of the per-station estimates
  of Y = A_i X B_i⁻¹ around the solution (how well the stations agree);
* ``sigma``: 1-sigma uncertainty of X from the Gauss-Newton covariance.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import least_squares

from .camera import CameraModel
from .tags import tag_object_points
from .transforms import inv_T, log_R, make_T, pose_error, rodrigues


@dataclass
class Station:
    T_odom_base: np.ndarray  # from wheel odometry
    corners: np.ndarray  # 4x2 detected tag corners (px)
    T_cam_tag: np.ndarray | None = None  # PnP estimate (used for init / classic)


@dataclass
class HandEyeResult:
    T_base_cam: np.ndarray
    T_odom_tag: np.ndarray
    rms_px: float
    consistency_mm: float
    consistency_deg: float
    sigma: dict = field(default_factory=dict)  # 1-sigma of X: x,y,z [m], roll,pitch,yaw [rad]
    n_stations: int = 0
    cost_history: list = field(default_factory=list)


def _vec_to_T(v: np.ndarray) -> np.ndarray:
    return make_T(rodrigues(v[:3]), v[3:6])


def _T_to_vec(T: np.ndarray) -> np.ndarray:
    return np.concatenate([log_R(T[:3, :3]), T[:3, 3]])


def calibrate_base_camera(
    stations: list[Station],
    cam: CameraModel,
    tag_size: float,
    tag_height: float,
    T_base_cam_init: np.ndarray,
    sigma_px: float = 0.5,
    odom_sigma_xy: float | None = 0.003,
    odom_sigma_yaw: float | None = np.radians(0.3),
) -> HandEyeResult:
    """Joint estimate of X = T_base_cam and Y = T_odom_tag.

    If ``odom_sigma_*`` are given, station poses are also refined
    (a small bundle adjustment): each consecutive odometry increment becomes a
    factor with that standard deviation, and the first station fixes the
    gauge. With ``None`` the odometry poses are taken as exact.
    """
    from .transforms import se2_relative, se2_to_T, T_to_se2, wrap_angle

    n = len(stations)
    if n < 3:
        raise ValueError("need at least 3 stations")
    if any(s.T_cam_tag is None for s in stations):
        raise ValueError("stations need T_cam_tag for initialisation")
    obj = tag_object_points(tag_size)
    X0 = T_base_cam_init
    s0 = min(stations, key=lambda s: np.linalg.norm(s.T_cam_tag[:3, 3]))
    Y0 = s0.T_odom_base @ X0 @ s0.T_cam_tag
    y0 = _T_to_vec(Y0)
    odom = [T_to_se2(s.T_odom_base) for s in stations]
    refine_poses = odom_sigma_xy is not None and odom_sigma_yaw is not None
    p0 = [_T_to_vec(X0), y0[:5]]
    if refine_poses:
        p0.append(np.concatenate(odom[1:]))
    p0 = np.concatenate(p0)
    meas = np.concatenate([s.corners.reshape(-1) for s in stations])
    odom_inc = [se2_relative(odom[i - 1], odom[i]) for i in range(1, n)]

    def unpack(p):
        X = _vec_to_T(p[:6])
        Y = _vec_to_T(np.concatenate([p[6:11], [tag_height]]))
        poses = [odom[0]] + [p[11 + 3 * i : 14 + 3 * i] for i in range(n - 1)] if refine_poses else odom
        return X, Y, poses

    def residuals(p):
        X, Y, poses = unpack(p)
        Xi = inv_T(X)
        out = []
        for P in poses:
            T_cam_tag = Xi @ inv_T(se2_to_T(P)) @ Y
            px, _ = cv2.projectPoints(obj, log_R(T_cam_tag[:3, :3]), T_cam_tag[:3, 3], cam.K, cam.D)
            out.append(px.reshape(-1))
        r = [(np.concatenate(out) - meas) / sigma_px]
        if refine_poses:
            for i in range(1, n):
                d = se2_relative(poses[i - 1], poses[i]) - odom_inc[i - 1]
                d[2] = wrap_angle(d[2])
                r.append(d / np.array([odom_sigma_xy, odom_sigma_xy, odom_sigma_yaw]))
        return np.concatenate(r)

    sol = least_squares(residuals, p0, method="lm", x_scale="jac", max_nfev=5000)
    X, Y, poses = unpack(sol.x)
    r_px = sol.fun[: meas.size] * sigma_px
    rms = float(np.sqrt(np.mean(np.sum(r_px.reshape(-1, 2) ** 2, axis=1))))

    dof = max(1, sol.fun.size - sol.x.size)
    s2 = float(sol.fun @ sol.fun) / dof
    try:
        cov = np.linalg.inv(sol.jac.T @ sol.jac) * s2
        sd = np.sqrt(np.clip(np.diag(cov)[:6], 0, None))
    except np.linalg.LinAlgError:
        sd = np.full(6, np.nan)
    sigma = {"rx": sd[0], "ry": sd[1], "rz": sd[2], "x": sd[3], "y": sd[4], "z": sd[5]}

    dts, dRs = [], []
    for s, P in zip(stations, poses):
        Yi = se2_to_T(P) @ X @ s.T_cam_tag
        dt, dR = pose_error(Yi, Y)
        dts.append(dt)
        dRs.append(dR)
    return HandEyeResult(
        T_base_cam=X,
        T_odom_tag=Y,
        rms_px=rms,
        consistency_mm=float(np.sqrt(np.mean(np.square(dts))) * 1e3),
        consistency_deg=float(np.degrees(np.sqrt(np.mean(np.square(dRs))))),
        sigma={k: float(v) for k, v in sigma.items()},
        n_stations=n,
    )


def classic_handeye(stations: list[Station], method: int = cv2.CALIB_HAND_EYE_PARK) -> np.ndarray:
    """OpenCV AX = XB solution (T_base_cam). Degenerate for planar motion: see module docstring."""
    Rg, tg, Rt, tt = [], [], [], []
    for s in stations:
        Rg.append(s.T_odom_base[:3, :3])
        tg.append(s.T_odom_base[:3, 3].reshape(3, 1))
        Rt.append(s.T_cam_tag[:3, :3])
        tt.append(s.T_cam_tag[:3, 3].reshape(3, 1))
    R, t = cv2.calibrateHandEye(Rg, tg, Rt, tt, method=method)
    return make_T(R, t.ravel())


def station_pattern(n: int, rng: np.random.Generator, dist=(0.6, 1.3), lateral=0.35, yaw=0.35) -> list[np.ndarray]:
    """Planar base poses (x, y, yaw) in a tag's ground frame for calibration.

    Poses face the tag (yaw ~ pi) with varied distance, lateral offset and
    heading so that the tag is seen across the image.
    """
    out = []
    for _ in range(n):
        out.append(
            np.array([rng.uniform(*dist), rng.uniform(-lateral, lateral), np.pi + rng.uniform(-yaw, yaw)])
        )
    return out


def synthesize_stations(
    cam: CameraModel,
    tag,
    T_base_cam: np.ndarray,
    poses_ground: list[np.ndarray],
    rng: np.random.Generator,
    odom_sigma_xy: float = 0.003,
    odom_sigma_yaw: float = np.radians(0.3),
    renderer=None,
    detector=None,
    photo=None,
    T_odom_world: np.ndarray | None = None,
):
    """Render each station, detect the tag and add odometry noise.

    ``poses_ground`` are true base poses in the tag ground frame. The odom
    frame is placed at the first station (as on the car). Odometry noise is a
    random walk: each station's error accumulates on the previous one's.
    Returns (stations, T_odom_tag_true).
    """
    from .render import Renderer
    from .tags import TagDetector, estimate_tag_pose
    from .transforms import se2_compose, se2_to_T, T_to_se2

    renderer = renderer or Renderer(cam)
    detector = detector or TagDetector()
    T_world_ground = tag.T_world_ground()
    true_world = [T_to_se2(T_world_ground @ se2_to_T(p)) for p in poses_ground]
    T_world_odom = se2_to_T(true_world[0])
    T_odom_world = inv_T(T_world_odom)
    stations = []
    err = np.zeros(3)
    for k, pw in enumerate(true_world):
        T_world_base = se2_to_T(pw)
        img = renderer.render(T_world_base @ T_base_cam, [tag.quad()], photo, rng)
        dets = [d for d in detector.detect(img) if d.tag_id == tag.tag_id]
        if not dets:
            continue
        tp = estimate_tag_pose(dets[0], tag.size, cam)
        if tp is None:
            continue
        if k > 0:
            err = err + np.array(
                [rng.normal(0, odom_sigma_xy), rng.normal(0, odom_sigma_xy), rng.normal(0, odom_sigma_yaw)]
            )
        T_odom_base_true = T_odom_world @ T_world_base
        p_true = T_to_se2(T_odom_base_true)
        p_noisy = se2_compose(p_true, err) if k > 0 else p_true
        stations.append(Station(se2_to_T(p_noisy), dets[0].corners, tp.T_cam_tag))
    return stations, T_odom_world @ tag.T_world_tag()
