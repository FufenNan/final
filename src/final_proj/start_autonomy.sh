#!/usr/bin/env bash
set -euo pipefail

# One-click launcher for autonomous exploration stack.
# Usage:
#   ./start_autonomy.sh house
#   ./start_autonomy.sh world
#   ./start_autonomy.sh empty
#   ./start_autonomy.sh house pid
#   ./start_autonomy.sh world nn
#   ./start_autonomy.sh house pid gui
#   ./start_autonomy.sh house pid headless

WORLD="${1:-house}"
CONTROLLER="${2:-nn}"
MODEL="${TURTLEBOT3_MODEL:-waffle_pi}"
GUI_MODE="${3:-${GAZEBO_GUI:-gui}}"
MANAGER_ARGS="${MANAGER_ARGS:-}"
RRT_ARGS="${RRT_ARGS:-}"
CONTROLLER_ARGS="${CONTROLLER_ARGS:-}"
SPAWN_X="${SPAWN_X:--3.0}"
SPAWN_Y="${SPAWN_Y:-1.0}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

case "$GUI_MODE" in
  true|1|yes|gui)
    GAZEBO_GUI="true"
    ;;
  false|0|no|headless)
    GAZEBO_GUI="false"
    ;;
  *)
    echo "[ERROR] Invalid GUI mode: $GUI_MODE (expected: gui | headless | true | false)"
    exit 1
    ;;
esac

case "$WORLD" in
  house)
    GAZEBO_LAUNCH_CMD="roslaunch $PROJECT_ROOT/launch/turtlebot3_house_headless.launch gui:=$GAZEBO_GUI x_pos:=$SPAWN_X y_pos:=$SPAWN_Y"
    ;;
  world)
    GAZEBO_LAUNCH_CMD="roslaunch turtlebot3_gazebo turtlebot3_world.launch gui:=$GAZEBO_GUI"
    ;;
  empty)
    GAZEBO_LAUNCH_CMD="roslaunch turtlebot3_gazebo turtlebot3_empty_world.launch gui:=$GAZEBO_GUI"
    ;;
  *)
    echo "[ERROR] Invalid world: $WORLD (expected: house | world | empty)"
    exit 1
    ;;
esac

MODEL_MANIFEST="$PROJECT_ROOT/models/model_manifest.txt"

case "$CONTROLLER" in
  nn)
    CONTROLLER_CMD="python3 $PROJECT_ROOT/scripts/nn_controller.py $CONTROLLER_ARGS"

    if [[ ! -f "$PROJECT_ROOT/models/trained_model_ros.h5" && ! -f "$PROJECT_ROOT/models/trained_model_ros.npz" ]]; then
      echo "[ERROR] Missing NN model. Expected one of:"
      echo "        $PROJECT_ROOT/models/trained_model_ros.h5"
      echo "        $PROJECT_ROOT/models/trained_model_ros.npz"
      exit 1
    fi

    if [[ ! -f "$MODEL_MANIFEST" ]]; then
      echo "[ERROR] Missing model manifest: $MODEL_MANIFEST"
      echo "        Create it with data_world=empty.world and label_source=tracking_mpc"
      exit 1
    fi

    if ! grep -q '^data_world=empty.world$' "$MODEL_MANIFEST"; then
      echo "[ERROR] Model manifest requirement failed: data must be collected in empty.world"
      exit 1
    fi

    if ! grep -q '^label_source=tracking_mpc$' "$MODEL_MANIFEST"; then
      echo "[ERROR] Model manifest requirement failed: labels must come from tracking MPC"
      exit 1
    fi

    if ! grep -q '^feature_type=relative_body_goal_v1$' "$MODEL_MANIFEST"; then
      echo "[ERROR] Model manifest requirement failed: expected feature_type=relative_body_goal_v1"
      echo "        Retrain with: python3 $PROJECT_ROOT/scripts/train_nn_from_mpc_csv.py"
      exit 1
    fi
    ;;
  pid)
    CONTROLLER_CMD="python3 $PROJECT_ROOT/scripts/pidcontroller.py"
    ;;
  *)
    echo "[ERROR] Invalid controller: $CONTROLLER (expected: nn | pid)"
    exit 1
    ;;
esac

LOG_DIR="$PROJECT_ROOT/logs/run_$(date +%Y%m%d_%H%M%S)_${WORLD}_${CONTROLLER}"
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
    if [[ -f /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash ]]; then
      source /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash
    elif [[ -f /home/ubuntu/catkin_ws/devel/setup.bash ]]; then
      source /home/ubuntu/catkin_ws/devel/setup.bash
    fi
    export TURTLEBOT3_MODEL='$MODEL'
    export AUTONOMY_WORLD='$WORLD'
    export LIBGL_ALWAYS_SOFTWARE=1
    export SVGA_VGPU10=0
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

  # Give processes a moment, then force kill if needed.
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
echo "[INFO] Gazebo cmd : $GAZEBO_LAUNCH_CMD"
echo "[INFO] Gazebo GUI : $GAZEBO_GUI"
echo "[INFO] Controller : $CONTROLLER"
echo "[INFO] Model      : $MODEL"
echo "[INFO] Spawn      : x=$SPAWN_X y=$SPAWN_Y"
echo "[INFO] Manager args: ${MANAGER_ARGS:-<none>}"
echo "[INFO] RRT args    : ${RRT_ARGS:-<none>}"
echo "[INFO] Ctrl args   : ${CONTROLLER_ARGS:-<none>}"
echo "[INFO] Logs       : $LOG_DIR"
echo "[INFO] Stack      : Hector SLAM + RRT + Motion Planner + ${CONTROLLER^^} Controller"

start_bg "01_gazebo" "$GAZEBO_LAUNCH_CMD"
sleep 6

bash -lc "
  set -e
  source /opt/ros/noetic/setup.bash
  if [[ -f /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash ]]; then
    source /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash
  fi
  timeout 25 rostopic echo -n 1 /odom >/dev/null 2>&1
  timeout 25 rostopic echo -n 1 /scan >/dev/null 2>&1
" || {
  echo "[ERROR] Gazebo did not publish /odom or /scan. Check: $LOG_DIR/01_gazebo.log"
  echo "        In a VM, try headless first: ./start_autonomy.sh $WORLD $CONTROLLER headless"
  exit 1
}

bash -lc "
  source /opt/ros/noetic/setup.bash
  if [[ -f /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash ]]; then
    source /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash
  fi
  timeout 8 rosrun tf tf_echo base_footprint base_scan >/dev/null 2>&1
" || {
  echo "[WARN] base_footprint->base_scan TF was not observed yet; continuing because robot_state_publisher may still be warming up."
}

start_bg "02_slam" "roslaunch turtlebot3_slam turtlebot3_hector.launch"
sleep 5

bash -lc "
  set -e
  source /opt/ros/noetic/setup.bash
  if [[ -f /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash ]]; then
    source /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash
  fi
  timeout 25 rostopic echo -n 1 /map >/dev/null 2>&1
" || {
  echo "[ERROR] Hector SLAM did not publish /map. Check: $LOG_DIR/02_slam.log"
  exit 1
}

bash -lc "
  source /opt/ros/noetic/setup.bash
  if [[ -f /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash ]]; then
    source /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash
  fi
  timeout 8 rosrun tf tf_echo map base_footprint >/dev/null 2>&1
" || {
  echo "[WARN] map->base_footprint TF was not observed yet; continuing, but check RViz TF if mapping looks wrong."
}

start_bg "04_rrt" "python3 $PROJECT_ROOT/scripts/RRT_node.py $RRT_ARGS"
sleep 2

start_bg "05_manager" "python3 $PROJECT_ROOT/scripts/Motion_Planner.py $MANAGER_ARGS"
sleep 2

start_bg "06_controller" "$CONTROLLER_CMD"

echo
echo "[RUNNING] Stack is up. Press Ctrl+C to stop all launched processes."
echo "[TIP] Tail logs with: tail -f $LOG_DIR/05_manager.log"

# Keep script alive while children run.
while true; do
  sleep 2
  for pid in "${PIDS[@]}"; do
    if ! kill -0 "$pid" >/dev/null 2>&1; then
      echo "[WARN] A process exited early (pid=$pid). Check logs in $LOG_DIR"
      exit 1
    fi
  done
done
