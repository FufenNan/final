#!/usr/bin/env bash
set -euo pipefail

MODEL="${TURTLEBOT3_MODEL:-waffle_pi}"
PROJECT_ROOT="/home/ubuntu/final_Siqi_Zhang_ws/src/final_proj"
REF_MODE="${REF_MODE:-patrol}"
XY_MIN="${XY_MIN:--4.0}"
XY_MAX="${XY_MAX:-4.0}"
MIN_GOAL_DIST="${MIN_GOAL_DIST:-1.2}"
MAX_GOAL_DIST="${MAX_GOAL_DIST:-4.5}"
OUTPUT_CSV="${OUTPUT_CSV:-$PROJECT_ROOT/models/datasets/empty_world_mpc.csv}"
LOG_DIR="$PROJECT_ROOT/logs/mpc_collect_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"

PIDS=()

start_bg() {
  local name="$1"
  local cmd="$2"
  local log_file="$LOG_DIR/${name}.log"

  echo "[START] $name"
  bash -lc "
    set -e
    source /opt/ros/noetic/setup.bash
    source /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash
    export ROS_MASTER_URI=http://localhost:11311
    export ROS_HOSTNAME=localhost
    export TURTLEBOT3_MODEL='$MODEL'
    $cmd
  " >"$log_file" 2>&1 &

  local pid=$!
  PIDS+=("$pid")
  echo "  pid=$pid log=$log_file"
}

cleanup() {
  echo
  echo "[STOP] Shutting down launched processes..."
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "$pid" >/dev/null 2>&1; then
      kill "$pid" >/dev/null 2>&1 || true
    fi
  done

  sleep 1
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "$pid" >/dev/null 2>&1; then
      kill -9 "$pid" >/dev/null 2>&1 || true
    fi
  done

  echo "[DONE] Logs are in: $LOG_DIR"
}
trap cleanup EXIT INT TERM

echo "[INFO] Model: $MODEL"
echo "[INFO] Ref mode: $REF_MODE"
echo "[INFO] Goal bounds: [$XY_MIN, $XY_MAX], dist=[$MIN_GOAL_DIST, $MAX_GOAL_DIST]"
echo "[INFO] Output CSV: $OUTPUT_CSV"
echo "[INFO] Logs : $LOG_DIR"

start_bg "01_gazebo_empty" "roslaunch turtlebot3_gazebo turtlebot3_empty_world.launch"
sleep 6
start_bg "02_reference" "python3 $PROJECT_ROOT/scripts/mpc_reference_generator.py _mode:=$REF_MODE _xy_min:=$XY_MIN _xy_max:=$XY_MAX _min_goal_dist:=$MIN_GOAL_DIST _max_goal_dist:=$MAX_GOAL_DIST"
sleep 1
start_bg "03_mpc_controller" "python3 $PROJECT_ROOT/scripts/mpc_tracking_controller.py _v_min:=0.0 _v_max:=0.22 _w_min:=-1.4 _w_max:=1.4 _horizon_steps:=16 _w_pos:=4.0 _w_yaw:=0.35"
sleep 1
start_bg "04_collector" "python3 $PROJECT_ROOT/scripts/collect_mpc_data_empty_world.py _output_csv:=$OUTPUT_CSV _cmd_topic:=/mpc_cmd_vel _ref_topic:=/reference_pose _odom_topic:=/odom"

# Quick health check so failures are visible immediately.
bash -lc "
  source /opt/ros/noetic/setup.bash
  source /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash
  echo '[CHECK] waiting for /reference_pose and /mpc_cmd_vel ...'
  timeout 8 rostopic echo -n 1 /reference_pose >/dev/null 2>&1 || { echo '[CHECK] /reference_pose missing'; exit 1; }
  timeout 8 rostopic echo -n 1 /mpc_cmd_vel >/dev/null 2>&1 || { echo '[CHECK] /mpc_cmd_vel missing'; exit 1; }
  echo '[CHECK] topics are alive.'
" || {
  echo "[ERROR] MPC stack started but required topics are missing. Check logs in $LOG_DIR"
  exit 1
}

echo
echo "[RUNNING] MPC data collection stack is up. Press Ctrl+C to stop."
echo "[TIP] Dataset path: $OUTPUT_CSV"

while true; do
  sleep 2
  for pid in "${PIDS[@]}"; do
    if ! kill -0 "$pid" >/dev/null 2>&1; then
      echo "[WARN] A process exited early (pid=$pid). Check logs in $LOG_DIR"
      exit 1
    fi
  done
done
