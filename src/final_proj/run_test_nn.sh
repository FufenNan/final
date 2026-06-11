#!/usr/bin/env bash
set -euo pipefail

# Launcher for test_ref_manager_nn.launch (new pipeline) with log saving.
# Usage:
#   ./run_test_nn.sh [world] [model_name] [gui_mode]
#   ./run_test_nn.sh house combined gui
#   ./run_test_nn.sh house combined headless
#   ./run_test_nn.sh house ros gui

WORLD="${1:-house}"
MODEL_NAME="${2:-ros}"
GUI_MODE="${3:-${GAZEBO_GUI:-gui}}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${TURTLEBOT3_MODEL:-waffle_pi}"

case "$GUI_MODE" in
  true|1|yes|gui) GAZEBO_GUI="true" ;;
  false|0|no|headless) GAZEBO_GUI="false" ;;
  *) echo "[ERROR] Invalid GUI mode: $GUI_MODE (expected: gui | headless)"; exit 1 ;;
esac

LOG_DIR="$PROJECT_ROOT/logs/run_$(date +%Y%m%d_%H%M%S)_${WORLD}_nn"
mkdir -p "$LOG_DIR"

PIDS=()

cleanup() {
  echo
  echo "[STOP] Shutting down..."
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

echo "[INFO] World      : $WORLD"
echo "[INFO] Model name : $MODEL_NAME"
echo "[INFO] GUI        : $GAZEBO_GUI"
echo "[INFO] Logs       : $LOG_DIR"

# 1. Gazebo
echo "[START] 01_gazebo"
bash -lc "
  set -e
  source /opt/ros/noetic/setup.bash
  if [[ -f /home/ubuntu/catkin_ws/devel/setup.bash ]]; then
    source /home/ubuntu/catkin_ws/devel/setup.bash
  fi
  if [[ -f /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash ]]; then
    source /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash
  fi
  export TURTLEBOT3_MODEL='$MODEL'
  export LIBGL_ALWAYS_SOFTWARE=1
  export SVGA_VGPU10=0
  roslaunch $PROJECT_ROOT/launch/turtlebot3_house_headless.launch gui:=$GAZEBO_GUI
" >"$LOG_DIR/01_gazebo.log" 2>&1 &
PIDS+=($!)
echo "  pid=$! log=$LOG_DIR/01_gazebo.log"
sleep 6

# Wait for /odom and /scan
bash -lc "
  set -e
  source /opt/ros/noetic/setup.bash
  timeout 25 rostopic echo -n 1 /odom >/dev/null 2>&1
  timeout 25 rostopic echo -n 1 /scan >/dev/null 2>&1
" || {
  echo "[ERROR] Gazebo did not publish /odom or /scan. Check: $LOG_DIR/01_gazebo.log"
  exit 1
}

# 2. Hector SLAM
echo "[START] 02_slam"
bash -lc "
  set -e
  source /opt/ros/noetic/setup.bash
  if [[ -f /home/ubuntu/catkin_ws/devel/setup.bash ]]; then
    source /home/ubuntu/catkin_ws/devel/setup.bash
  fi
  if [[ -f /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash ]]; then
    source /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash
  fi
  roslaunch turtlebot3_slam turtlebot3_hector.launch
" >"$LOG_DIR/02_slam.log" 2>&1 &
PIDS+=($!)
echo "  pid=$! log=$LOG_DIR/02_slam.log"
sleep 5

# Wait for /map and TF
bash -lc "
  set -e
  source /opt/ros/noetic/setup.bash
  timeout 25 rostopic echo -n 1 /map >/dev/null 2>&1
" || {
  echo "[ERROR] Hector SLAM did not publish /map. Check: $LOG_DIR/02_slam.log"
  exit 1
}

# 3. final_project_manager (RRT + frontier + waypoint)
echo "[START] 05_manager (final_project_manager)"
bash -lc "
  set -e
  source /opt/ros/noetic/setup.bash
  if [[ -f /home/ubuntu/catkin_ws/devel/setup.bash ]]; then
    source /home/ubuntu/catkin_ws/devel/setup.bash
  fi
  if [[ -f /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash ]]; then
    source /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash
  fi
  export TURTLEBOT3_MODEL='$MODEL'
  rosrun final_proj final_project_manager.py _global_frame:=map _base_frame:=base_footprint _robot_radius:=0.18 _goal_tolerance:=0.35 _goal_timeout:=25.0 _seed:=42 _min_frontier_distance:=0.0 _max_frontier_distance:=99.0
" >"$LOG_DIR/05_manager.log" 2>&1 &
PIDS+=($!)
echo "  pid=$! log=$LOG_DIR/05_manager.log"
sleep 2

# 4. NN controller
echo "[START] 06_controller (nn_controller, model=$MODEL_NAME)"
bash -lc "
  set -e
  source /opt/ros/noetic/setup.bash
  if [[ -f /home/ubuntu/catkin_ws/devel/setup.bash ]]; then
    source /home/ubuntu/catkin_ws/devel/setup.bash
  fi
  if [[ -f /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash ]]; then
    source /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash
  fi
  export TURTLEBOT3_MODEL='$MODEL'
  rosrun final_proj nn_controller.py _model_name:=$MODEL_NAME
" >"$LOG_DIR/06_controller.log" 2>&1 &
PIDS+=($!)
echo "  pid=$! log=$LOG_DIR/06_controller.log"

echo
echo "[RUNNING] Stack is up. Press Ctrl+C to stop."
echo "[TIP] Tail: tail -f $LOG_DIR/05_manager.log"

while true; do
  sleep 2
  for pid in "${PIDS[@]}"; do
    if ! kill -0 "$pid" >/dev/null 2>&1; then
      echo "[WARN] A process exited early (pid=$pid). Check logs in $LOG_DIR"
      exit 1
    fi
  done
done
