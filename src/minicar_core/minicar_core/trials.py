"""Closed-loop episodes in the batch simulator and per-trial metrics.

One episode wires the same components the ROS graph uses:

    sim camera → tag detector → localiser ─┐
    sim encoders → wheel odometry ─────────┴→ proposer (controller | policy)
        → safety filter → wheel commands → sim drivetrain

Final error is measured against simulator ground truth after the car has
stopped. The stack's own estimate of that error is logged next to it, the
same quantity the real-car trial runner can log without external ground
truth.
"""
from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .controller import ControllerParams, ControlOutput, DriveToPoseController
from .diffdrive import WheelOdometry, twist_to_wheels
from .localizer import LocalizerParams, OdomHistory, TagGoalLocalizer
from .safety import SafetyFilter, SafetyLimits
from .sim import DiffDriveSim
from .tags import TagDetector, estimate_tag_pose
from .transforms import T_to_se2, inv_T, se2_compose, se2_relative, se2_to_T, wrap_angle


@dataclass
class Observation:
    t: float
    odom_pose: np.ndarray  # robot in odom
    goal_odom: np.ndarray  # goal in odom
    v_meas: float
    w_meas: float


class ControllerProposer:
    name = "controller"

    def __init__(self, params: ControllerParams | None = None):
        self.ctrl = DriveToPoseController(params)

    @property
    def params(self) -> ControllerParams:
        return self.ctrl.p

    def reset(self):
        self.ctrl.reset()

    def propose(self, obs: Observation) -> ControlOutput:
        return self.ctrl.update(obs.odom_pose, obs.goal_odom, obs.t)


@dataclass
class EpisodeConfig:
    goal: tuple = (0.5, 0.0, math.pi)  # in the tag ground frame
    tag_id: int = 0
    timeout: float = 40.0
    control_dt: float = 0.05
    settle: float = 0.5  # s after "done" before measuring
    search_w: float = 0.4  # rad/s turn while the tag has not been seen
    controller: ControllerParams = field(default_factory=ControllerParams)
    safety: SafetyLimits = field(default_factory=SafetyLimits)
    localizer: LocalizerParams = field(default_factory=LocalizerParams)


@dataclass
class EpisodeResult:
    trial: int
    mode: str
    success: bool  # declared done within timeout
    within_tolerance: bool  # true final error inside the tolerance
    reason: str
    duration_s: float
    start_x: float
    start_y: float
    start_yaw_deg: float
    goal_x: float
    goal_y: float
    goal_yaw_deg: float
    final_x: float
    final_y: float
    final_yaw_deg: float
    pos_err_mm: float
    yaw_err_deg: float
    along_err_mm: float  # error along the goal heading
    lateral_err_mm: float
    est_pos_err_mm: float  # the stack's own estimate (what the real car can log)
    est_yaw_err_deg: float
    tag_updates: int
    tag_rejects: int
    safety_interventions: int
    max_speed: float
    max_accel: float
    wall_time_s: float


def sample_start(rng: np.random.Generator, x=(0.9, 1.8), y=(-0.45, 0.45), yaw_dev=0.35) -> np.ndarray:
    """Random start in the tag ground frame, facing roughly towards the tag."""
    sx, sy = rng.uniform(*x), rng.uniform(*y)
    bearing = math.atan2(-sy, -sx)  # towards the tag
    return np.array([sx, sy, wrap_angle(bearing + rng.uniform(-yaw_dev, yaw_dev))])


def run_episode(
    sim: DiffDriveSim,
    proposer,
    start_ground,
    cfg: EpisodeConfig | None = None,
    trial: int = 0,
    detector: TagDetector | None = None,
    log: list | None = None,
    T_base_cam_stack: np.ndarray | None = None,
) -> EpisodeResult:
    """Run one trial. ``T_base_cam_stack`` lets the stack use a (mis)calibrated
    extrinsic while the simulator renders with the true one."""
    cfg = cfg or EpisodeConfig()
    wall0 = time.time()
    tag = next(t for t in sim.tags if t.tag_id == cfg.tag_id)
    T_world_ground = tag.T_world_ground()
    start_world = T_to_se2(T_world_ground @ se2_to_T(start_ground))
    sim.reset(start_world)
    nominal = sim.p.nominal
    odom = WheelOdometry(nominal)
    hist = OdomHistory()
    T_bc = sim.T_base_cam if T_base_cam_stack is None else T_base_cam_stack
    loc = TagGoalLocalizer(T_bc, tag.height, cfg.localizer)
    safety = SafetyFilter(cfg.safety)
    proposer.reset()
    detector = detector or TagDetector()
    goal = np.array(cfg.goal, dtype=float)

    t = 0.0
    done = False
    reason = "timeout"
    v_prev = 0.0
    max_speed = 0.0
    max_accel = 0.0
    tl, tr = sim.encoder_ticks()
    odom.update(tl, tr, 0.0)
    hist.add(0.0, odom.pose)
    while t < cfg.timeout:
        sim.step(cfg.control_dt)
        t = sim.t
        tl, tr = sim.encoder_ticks()
        odom.update(tl, tr, t)
        hist.add(t, odom.pose)
        loc.predict(odom.distance, odom.rotation)
        for frame in sim.pop_frames():
            for det in detector.detect(frame.image):
                if det.tag_id != cfg.tag_id:
                    continue
                tp = estimate_tag_pose(det, tag.size, sim.cam)
                if tp is not None:
                    loc.update(tp.T_cam_tag, hist.at(frame.stamp), frame.stamp, tp.reproj_err_px)
        recent = loc.last_seen is not None and t - loc.last_seen < 0.5
        rng_m = loc.last_range if recent else float("nan")
        if not loc.initialised:
            safety.propose(0.0, cfg.search_w, t)
        else:
            obs = Observation(t, odom.pose.copy(), loc.goal_in_odom(goal), odom.v, odom.w)
            out = proposer.propose(obs)
            if out.done:
                done, reason = True, "reached"
                break
            safety.propose(out.v, out.w, t)
        v, w = safety.update(t, rng_m)
        wl, wr = twist_to_wheels(v, w, nominal)
        sim.set_wheel_command(wl, wr)
        max_speed = max(max_speed, abs(v))
        max_accel = max(max_accel, abs(v - v_prev) / cfg.control_dt)
        v_prev = v
        if log is not None:
            gt = T_to_se2(inv_T(T_world_ground) @ sim.T_world_base())
            log.append({"t": t, "v": v, "w": w, "x": gt[0], "y": gt[1], "yaw": gt[2]})

    # Stop and let the car come to rest before measuring.
    sim.set_wheel_command(0.0, 0.0)
    sim.step(cfg.settle)
    tl, tr = sim.encoder_ticks()
    odom.update(tl, tr, sim.t)
    final = T_to_se2(inv_T(T_world_ground) @ sim.T_world_base())
    err = se2_relative(goal, final)  # final pose in the goal frame
    pos_err = math.hypot(err[0], err[1])
    yaw_err = abs(wrap_angle(final[2] - goal[2]))
    est = loc.pose_in_ground(odom.pose)
    if est is not None:
        e2 = se2_relative(goal, est)
        est_pos, est_yaw = math.hypot(e2[0], e2[1]), abs(wrap_angle(est[2] - goal[2]))
    else:
        est_pos = est_yaw = float("nan")
    tol = proposer.params
    return EpisodeResult(
        trial=trial,
        mode=proposer.name,
        success=done,
        within_tolerance=bool(pos_err <= tol.pos_tol and yaw_err <= tol.yaw_tol),
        reason=reason,
        duration_s=round(t, 3),
        start_x=float(start_ground[0]),
        start_y=float(start_ground[1]),
        start_yaw_deg=math.degrees(start_ground[2]),
        goal_x=float(goal[0]),
        goal_y=float(goal[1]),
        goal_yaw_deg=math.degrees(goal[2]),
        final_x=float(final[0]),
        final_y=float(final[1]),
        final_yaw_deg=math.degrees(final[2]),
        pos_err_mm=pos_err * 1e3,
        yaw_err_deg=math.degrees(yaw_err),
        along_err_mm=err[0] * 1e3,
        lateral_err_mm=err[1] * 1e3,
        est_pos_err_mm=est_pos * 1e3,
        est_yaw_err_deg=math.degrees(est_yaw),
        tag_updates=loc.n_accepted,
        tag_rejects=loc.n_rejected,
        safety_interventions=safety.interventions,
        max_speed=max_speed,
        max_accel=max_accel,
        wall_time_s=time.time() - wall0,
    )


# ------------------------------------------------------------------ metrics

def summarize(results: list, tol_mm: float, tol_deg: float) -> dict:
    """Aggregate a list of EpisodeResult (or dicts with the same keys)."""
    rows = [asdict(r) if not isinstance(r, dict) else r for r in results]
    if not rows:
        return {"n": 0}
    pe = np.array([r["pos_err_mm"] for r in rows], dtype=float)
    ye = np.array([r["yaw_err_deg"] for r in rows], dtype=float)
    ok = np.array([bool(r["success"]) for r in rows])
    within = (pe <= tol_mm) & (ye <= tol_deg)

    def stats(a):
        a = a[np.isfinite(a)]
        if a.size == 0:
            return {}
        return {
            "mean": float(np.mean(a)),
            "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)),
            "max": float(np.max(a)),
        }

    return {
        "n": len(rows),
        "declared_success_rate": float(ok.mean()),
        "within_tolerance_rate": float(within.mean()),
        "tolerance_mm": tol_mm,
        "tolerance_deg": tol_deg,
        "pos_err_mm": stats(pe),
        "yaw_err_deg": stats(ye),
        "duration_s": stats(np.array([r["duration_s"] for r in rows], dtype=float)),
    }


def write_csv(path: str, results: list) -> None:
    rows = [asdict(r) if not isinstance(r, dict) else r for r in results]
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_json(path: str, obj) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)
