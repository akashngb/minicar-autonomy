#!/usr/bin/env bash
# Real-car trials with one command. Results are REAL-CAR results; nothing here touches the README
# until you run scripts/update_readme.py --real <out_dir>/trials.csv.
#
#   scripts/run_real_trials.sh [--n 10] [--mode controller|policy] [--placement auto|manual] \
#       [--measure manual|none] [--profile car.yaml] [--port /dev/ttyUSB0] [--camera /dev/video0]
#
# Starts robot.launch.py in the background, runs the trial runner in this terminal (so it
# can prompt you), and stops everything on exit. Ctrl-C at any time stops the car.
set -euo pipefail
N=10; MODE=controller; PLACEMENT=auto; MEASURE=manual; PROFILE=car.yaml; PORT=/dev/ttyUSB0; CAM=/dev/video0
GOAL_X=0.5; GOAL_Y=0.0; GOAL_YAW=180.0
while [[ $# -gt 0 ]]; do
  case $1 in
    --n) N=$2; shift 2;; --mode) MODE=$2; shift 2;; --placement) PLACEMENT=$2; shift 2;;
    --measure) MEASURE=$2; shift 2;; --profile) PROFILE=$2; shift 2;; --port) PORT=$2; shift 2;;
    --camera) CAM=$2; shift 2;; --goal-x) GOAL_X=$2; shift 2;; --goal-y) GOAL_Y=$2; shift 2;;
    --goal-yaw-deg) GOAL_YAW=$2; shift 2;;
    *) echo "unknown option $1"; exit 2;;
  esac
done
OUT="$PWD/trials_out/$(date +%Y%m%d_%H%M%S)_real_${MODE}"
mkdir -p "$OUT"
ros2 launch minicar_bringup robot.launch.py profile:="$PROFILE" mode:="$MODE" port:="$PORT" camera_device:="$CAM" \
  > "$OUT/stack.log" 2>&1 &
STACK=$!
cleanup() {
  ros2 topic pub --once /safety/estop std_msgs/msg/Bool "{data: true}" > /dev/null 2>&1 || true
  kill -INT $STACK 2>/dev/null || true; wait $STACK 2>/dev/null || true
}
trap cleanup EXIT
echo "stack starting (log: $OUT/stack.log)"; sleep 5
ros2 run minicar_bringup trial_runner --ros-args -p backend:=real -p profile:="$PROFILE" -p n_trials:="$N" \
  -p mode:="$MODE" -p placement:="$PLACEMENT" -p measure:="$MEASURE" -p out_dir:="$OUT" \
  -p goal_x:="$GOAL_X" -p goal_y:="$GOAL_Y" -p goal_yaw_deg:="$GOAL_YAW"
echo "results: $OUT/trials.csv and $OUT/summary.json"
echo "to put them in the README: python3 scripts/update_readme.py --real $OUT/trials.csv"
