"""Lightweight 2D simulator of the car: drivetrain dynamics, encoders and camera.

The model is deliberately imperfect relative to the nominal parameters the
stack uses, so odometry drifts the way it does on a real car:

* motors follow wheel-speed commands through a first-order lag with an
  acceleration limit and a deadband (hub motors stall at low command);
* the true wheel radius and track width differ from the nominal values;
* each wheel slips with random noise proportional to its travel;
* encoders quantise to hall-sensor ticks;
* the camera renders the tags from the true pose. Frames are stamped at
  capture and delivered after a latency.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .camera import CameraModel
from .diffdrive import DiffDriveParams, integrate_arc
from .render import Photometric, Renderer
from .scene import TagSpec, default_camera_mount, default_tag
from .transforms import se2_to_T


@dataclass
class SimParams:
    nominal: DiffDriveParams = field(default_factory=DiffDriveParams)
    radius_scale_l: float = 1.006  # true / nominal
    radius_scale_r: float = 0.997
    track_scale: float = 1.02
    motor_tau: float = 0.10  # s
    max_wheel_accel: float = 40.0  # rad/s^2
    deadband: float = 0.4  # rad/s: commands below this produce no motion
    slip_sigma: float = 0.01  # fractional per-step travel noise (1-sigma)
    physics_dt: float = 0.005
    camera_rate: float = 15.0  # Hz
    camera_latency: float = 0.06  # s
    photometric: Photometric = field(default_factory=Photometric)


@dataclass
class Frame:
    image: np.ndarray
    stamp: float  # capture time
    deliver_at: float


class DiffDriveSim:
    def __init__(
        self,
        params: SimParams | None = None,
        cam: CameraModel | None = None,
        T_base_cam: np.ndarray | None = None,
        tags: list[TagSpec] | None = None,
        seed: int = 0,
        render: bool = True,
    ):
        self.p = params or SimParams()
        self.cam = cam or CameraModel.from_fov(640, 480, 70.0, D=[-0.25, 0.08, 0.001, -0.0005, -0.01])
        self.T_base_cam = default_camera_mount() if T_base_cam is None else T_base_cam
        self.tags = tags or [default_tag()]
        self.rng = np.random.default_rng(seed)
        self.renderer = Renderer(self.cam, background_seed=seed) if render else None
        self._quads = [t.quad() for t in self.tags]
        self.reset(np.zeros(3))

    def reset(self, pose_world) -> None:
        self.pose = np.array(pose_world, dtype=float)
        self.t = 0.0
        self.w_cmd = np.zeros(2)
        self.w_act = np.zeros(2)
        self.ticks_f = np.zeros(2)  # continuous wheel angle in ticks
        self._next_frame = 0.0
        self._pending: list[Frame] = []

    # ---------------------------------------------------------------- I/O
    def set_wheel_command(self, wl: float, wr: float) -> None:
        lim = self.p.nominal.max_wheel_speed
        self.w_cmd = np.clip(np.array([wl, wr], dtype=float), -lim, lim)

    def encoder_ticks(self) -> tuple[int, int]:
        t = np.floor(self.ticks_f).astype(int)
        return int(t[0]), int(t[1])

    def pop_frames(self) -> list[Frame]:
        ready = [f for f in self._pending if f.deliver_at <= self.t + 1e-9]
        self._pending = [f for f in self._pending if f.deliver_at > self.t + 1e-9]
        return ready

    def T_world_base(self) -> np.ndarray:
        return se2_to_T(self.pose)

    # ------------------------------------------------------------- physics
    def step(self, duration: float) -> None:
        n = max(1, int(round(duration / self.p.physics_dt)))
        dt = duration / n
        nom = self.p.nominal
        r_true = np.array([nom.wheel_radius * self.p.radius_scale_l, nom.wheel_radius * self.p.radius_scale_r])
        b_true = nom.track_width * self.p.track_scale
        for _ in range(n):
            target = np.where(np.abs(self.w_cmd) < self.p.deadband, 0.0, self.w_cmd)
            dw = (target - self.w_act) * (dt / self.p.motor_tau) if self.p.motor_tau > 0 else target - self.w_act
            dw = np.clip(dw, -self.p.max_wheel_accel * dt, self.p.max_wheel_accel * dt)
            self.w_act = self.w_act + dw
            dphi = self.w_act * dt  # wheel rotation (rad)
            self.ticks_f += dphi / nom.rad_per_tick
            travel = dphi * r_true
            travel = travel * (1.0 + self.rng.normal(0.0, self.p.slip_sigma, 2))
            ds = (travel[0] + travel[1]) / 2.0
            dth = (travel[1] - travel[0]) / b_true
            self.pose = integrate_arc(self.pose, ds, dth)
            self.t += dt
            if self.renderer is not None and self.t + 1e-9 >= self._next_frame:
                self._capture()
                self._next_frame += 1.0 / self.p.camera_rate

    def render_now(self) -> np.ndarray:
        return self.renderer.render(self.T_world_base() @ self.T_base_cam, self._quads, self.p.photometric, self.rng)

    def _capture(self) -> None:
        img = self.render_now()
        self._pending.append(Frame(img, self.t, self.t + self.p.camera_latency))
