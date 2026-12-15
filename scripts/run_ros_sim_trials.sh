#!/usr/bin/env bash
# End-to-end trials through the real ROS 2 launch graph against the simulator. SIMULATION RESULTS.
# Needs a built and sourced workspace (see README). Usage:
#   scripts/run_ros_sim_trials.sh [n_trials] [mode] [seed]
set -euo pipefail
N=${1:-10}
MODE=${2:-controller}
SEED=${3:-0}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT="$ROOT/results/sim/ros_trials_${MODE}"
rm -rf "$OUT"
ros2 launch minicar_bringup trials.launch.py backend:=sim n_trials:="$N" mode:="$MODE" seed:="$SEED" out_dir:="$OUT"
python3 - "$OUT" "$N" "$MODE" "$SEED" <<'PY'
import json, sys
out, n, mode, seed = sys.argv[1:]
s = json.load(open(f"{out}/summary.json"))
s["command"] = f"scripts/run_ros_sim_trials.sh {n} {mode} {seed}"
s.pop("profile", None)
s["csv"] = f"results/sim/ros_trials_{mode}/trials.csv"
json.dump(s, open(f"{out}/summary.json", "w"), indent=2)
print(f"[SIMULATION, ROS graph] {mode}: n={s['n']} declared success {100*s['declared_success_rate']:.0f}% "
      f"true pos err median {s['true_pos_err_mm']['median']:.1f} mm max {s['true_pos_err_mm']['max']:.1f} mm, "
      f"yaw median {s['true_yaw_err_deg']['median']:.2f} deg")
PY
