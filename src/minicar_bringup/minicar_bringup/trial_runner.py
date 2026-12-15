"""Trial runner: N drive-to-tag trials, one CSV row per trial, plus a summary.

Simulation (backend:=sim): each trial teleports the car to a random start,
clears the tag anchors, sends the goal, and scores the final pose against
simulator ground truth.

Real car (backend:=real): the car has no external ground truth. Each row
logs the stack's own estimate of the final error (from the tag) and,
with measure:=manual, the operator's tape-measured offsets. Starts are either
driven to automatically (placement:=auto: the car drives itself to a random
start pose first) or set by hand (placement:=manual: press Enter when placed).

Outputs in ``out_dir``: trials.csv, summary.json. Every row and the summary
carry ``source`` = "simulation" or "real".
"""
from __future__ import annotations

import csv
import datetime
import json
import math
import os
import sys
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from minicar_core.transforms import T_to_se2, inv_T, se2_relative, se2_to_T, wrap_angle
from minicar_core.trials import sample_start
from minicar_interfaces.action import DriveToTag
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_srvs.srv import Trigger

from .ros_utils import quat_yaw, resolve_profile, yaw_quat

FIELDS = [
    "source", "trial", "mode", "success", "reason", "duration_s",
    "goal_x", "goal_y", "goal_yaw_deg", "start_x", "start_y", "start_yaw_deg",
    "est_pos_err_mm", "est_yaw_err_deg", "est_along_mm", "est_lateral_mm",
    "true_pos_err_mm", "true_yaw_err_deg", "true_along_mm", "true_lateral_mm",
    "meas_pos_err_mm", "meas_yaw_err_deg", "meas_along_mm", "meas_lateral_mm",
]


class TrialRunner(Node):
    def __init__(self):
        super().__init__("trial_runner")
        d = self.declare_parameter
        self.profile = resolve_profile(d("profile", "").value)
        self.backend = d("backend", "sim").value
        self.n = d("n_trials", 10).value
        self.mode = d("mode", "controller").value
        self.tag_id = d("tag_id", 0).value
        self.goal = (d("goal_x", 0.5).value, d("goal_y", 0.0).value, math.radians(d("goal_yaw_deg", 180.0).value))
        self.pos_tol = d("pos_tol", self.profile.controller.pos_tol).value
        self.yaw_tol = math.radians(d("yaw_tol_deg", math.degrees(self.profile.controller.yaw_tol)).value)
        self.timeout = d("timeout", 60.0).value
        self.seed = d("seed", 0).value
        self.placement = d("placement", "auto").value
        self.measure = d("measure", "none").value
        out = d("out_dir", "").value
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.out_dir = out or os.path.join(os.getcwd(), "trials_out", f"{stamp}_{self.backend}_{self.mode}")
        self.source = "simulation" if self.backend == "sim" else "real"
        self.client = ActionClient(self, DriveToTag, "/drive_to_tag")
        self.reset_cli = self.create_client(Trigger, "/tags/reset")
        self.pub_reset = self.create_publisher(PoseStamped, "/sim/reset", 10)
        self.gt = None
        if self.backend == "sim":
            self.create_subscription(Odometry, "/sim/ground_truth", self._on_gt, 10)

    def _on_gt(self, m: Odometry):
        p = m.pose.pose
        self.gt = np.array([p.position.x, p.position.y, quat_yaw(p.orientation)])

    # ---------------------------------------------------------------- helpers
    def _wait(self, fut, timeout):
        t0 = time.monotonic()
        while not fut.done():
            if time.monotonic() - t0 > timeout:
                return None
            time.sleep(0.02)
        return fut.result()

    def _drive(self, x, y, yaw, pos_tol, yaw_tol, mode):
        g = DriveToTag.Goal()
        g.tag_id, g.x, g.y, g.yaw = int(self.tag_id), float(x), float(y), float(yaw)
        g.pos_tolerance, g.yaw_tolerance, g.timeout, g.mode = float(pos_tol), float(yaw_tol), float(self.timeout), mode
        gh = self._wait(self.client.send_goal_async(g), 10.0)
        if gh is None or not gh.accepted:
            raise RuntimeError("goal rejected")
        res = self._wait(gh.get_result_async(), self.timeout + 15.0)
        return None if res is None else res.result

    def _reset_tags(self):
        if self.reset_cli.wait_for_service(timeout_sec=5.0):
            self._wait(self.reset_cli.call_async(Trigger.Request()), 5.0)

    def _ask_float(self, prompt):
        while True:
            s = input(prompt).strip()
            if s == "":
                return float("nan")
            try:
                return float(s)
            except ValueError:
                print("  a number please (or Enter to skip)")

    # ------------------------------------------------------------------ main
    def run(self):
        if not self.client.wait_for_server(timeout_sec=30.0):
            raise RuntimeError("/drive_to_tag action server not available")
        os.makedirs(self.out_dir, exist_ok=True)
        rng = np.random.default_rng(self.seed)
        tag = self.profile.tags[self.tag_id]
        rows = []
        csv_path = os.path.join(self.out_dir, "trials.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            for k in range(self.n):
                start = sample_start(rng, x=(0.9, 1.5), y=(-0.3, 0.3), yaw_dev=0.3)
                if self.backend == "sim":
                    ps = PoseStamped()
                    ps.header.frame_id = f"tag_{self.tag_id}_ground"
                    ps.pose.position.x, ps.pose.position.y = float(start[0]), float(start[1])
                    ps.pose.orientation = yaw_quat(float(start[2]))
                    self.pub_reset.publish(ps)
                    time.sleep(0.5)
                    self._reset_tags()
                    time.sleep(0.3)
                elif self.placement == "manual":
                    input(f"[trial {k + 1}/{self.n}] place the car at the start, then press Enter ")
                    self._reset_tags()
                    time.sleep(0.5)
                    start = np.full(3, np.nan)
                else:
                    self.get_logger().info(f"[trial {k + 1}/{self.n}] repositioning to start {np.round(start, 2)}")
                    r0 = self._drive(*start, 0.05, math.radians(5), "controller")
                    if r0 is None or not r0.success:
                        self.get_logger().warn("could not reach the start pose; running the trial from here")
                        start = np.full(3, np.nan)
                    time.sleep(0.5)

                self.get_logger().info(f"[trial {k + 1}/{self.n}] driving to goal ({self.mode})")
                res = self._drive(*self.goal, self.pos_tol, self.yaw_tol, self.mode)
                time.sleep(0.8)  # let the car come to rest
                row = dict.fromkeys(FIELDS, "")
                row.update(
                    source=self.source, trial=k, mode=self.mode,
                    success=bool(res and res.success), reason=res.reason if res else "no_result",
                    duration_s=round(res.duration, 3) if res else "",
                    goal_x=self.goal[0], goal_y=self.goal[1], goal_yaw_deg=math.degrees(self.goal[2]),
                    start_x=start[0], start_y=start[1], start_yaw_deg=math.degrees(start[2]),
                )
                if res is not None:
                    row.update(
                        est_pos_err_mm=res.est_pos_error * 1e3, est_yaw_err_deg=math.degrees(res.est_yaw_error),
                        est_along_mm=res.est_along_error * 1e3, est_lateral_mm=res.est_lateral_error * 1e3,
                    )
                if self.backend == "sim" and self.gt is not None:
                    final = T_to_se2(inv_T(tag.T_world_ground()) @ se2_to_T(self.gt))
                    e = se2_relative(np.array(self.goal), final)
                    row.update(
                        true_pos_err_mm=math.hypot(e[0], e[1]) * 1e3,
                        true_yaw_err_deg=abs(math.degrees(wrap_angle(final[2] - self.goal[2]))),
                        true_along_mm=e[0] * 1e3, true_lateral_mm=e[1] * 1e3,
                    )
                if self.measure == "manual":
                    print(f"[trial {k + 1}] measure the axle centre against the goal mark (Enter to skip):")
                    a = self._ask_float("  along error, mm (+ = past the mark, towards the tag): ")
                    lat = self._ask_float("  lateral error, mm (+ = to the car's left): ")
                    yw = self._ask_float("  heading error, deg (+ = turned left / CCW): ")
                    row.update(meas_along_mm=a, meas_lateral_mm=lat, meas_yaw_err_deg=abs(yw),
                               meas_pos_err_mm=math.hypot(a, lat))
                w.writerow(row)
                f.flush()
                rows.append(row)
                self.get_logger().info(
                    f"[trial {k + 1}/{self.n}] {row['reason']}: est {row['est_pos_err_mm'] or float('nan'):.1f} mm"
                    + (f", true {row['true_pos_err_mm']:.1f} mm {row['true_yaw_err_deg']:.2f} deg"
                       if row["true_pos_err_mm"] != "" else "")
                )
        summary = summarize_rows(rows, self.pos_tol * 1e3, math.degrees(self.yaw_tol))
        summary.update(source=self.source, backend=self.backend, mode=self.mode, goal=list(self.goal),
                       profile=self.profile.path, csv=csv_path)
        with open(os.path.join(self.out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        self.get_logger().info(f"wrote {csv_path}\n{json.dumps(summary, indent=1)}")
        return summary


def _stats(vals):
    a = np.array([v for v in vals if v != "" and np.isfinite(float(v))], dtype=float)
    if a.size == 0:
        return None
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "max": float(a.max())}


def summarize_rows(rows, tol_mm, tol_deg):
    out = {"n": len(rows), "declared_success_rate": float(np.mean([r["success"] for r in rows])) if rows else 0.0,
           "tolerance_mm": tol_mm, "tolerance_deg": tol_deg}
    for key in ("true", "meas", "est"):
        pe = _stats([r[f"{key}_pos_err_mm"] for r in rows])
        ye = _stats([r[f"{key}_yaw_err_deg"] for r in rows])
        if pe:
            out[f"{key}_pos_err_mm"] = pe
            out[f"{key}_yaw_err_deg"] = ye
            ok = [float(r[f"{key}_pos_err_mm"]) <= tol_mm and float(r[f"{key}_yaw_err_deg"]) <= tol_deg
                  for r in rows if r[f"{key}_pos_err_mm"] != "" and np.isfinite(float(r[f"{key}_pos_err_mm"]))]
            out[f"{key}_within_tolerance_rate"] = float(np.mean(ok)) if ok else None
    return out


def main():
    rclpy.init()
    node = TrialRunner()
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()
    code = 0
    try:
        node.run()
    except Exception as e:  # report and exit non-zero so launch shuts down
        node.get_logger().error(str(e))
        code = 1
    finally:
        ex.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
