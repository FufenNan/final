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
#   ./start_autonomy.sh house nn rviz
#   ./start_autonomy.sh house nn gui rviz

WORLD="${1:-house}"
CONTROLLER="${2:-nn}"
MODEL="${TURTLEBOT3_MODEL:-waffle_pi}"
GUI_MODE="${GAZEBO_GUI:-gui}"
RVIZ_MODE="${RVIZ:-false}"
MANAGER_ARGS="${MANAGER_ARGS:-}"
RRT_ARGS="${RRT_ARGS:-}"
CONTROLLER_ARGS="${CONTROLLER_ARGS:-}"
SCAN_FILTER_ARGS="${SCAN_FILTER_ARGS:-}"
MAP_FILTER_ARGS="${MAP_FILTER_ARGS:-}"
SPAWN_X="${SPAWN_X:-}"
SPAWN_Y="${SPAWN_Y:-}"
NETWORK_TYPE="${NETWORK_TYPE:-relative}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -z "$MANAGER_ARGS" ]]; then
  MANAGER_ARGS="_robot_radius:=0.22 _footprint_padding:=0.10 _frontier_standoff:=0.42 _lookahead_distance:=0.30 _tracking_lookahead_distance:=0.0 _tracking_lookahead_max_turn:=0.22 _drop_start_waypoint_dist:=0.30 _replan_period:=1.20 _shortcut_paths:=false _min_goal_clearance:=0.22 _min_frontier_cluster_size:=8 _min_frontier_goal_dist:=0.50 _max_frontier_goal_dist:=1.8 _max_local_path_execution_length:=0.95 _waypoint_tol_mid:=0.10 _waypoint_tol_final:=0.16 _blacklist_radius:=0.50 _recent_goal_radius:=0.50 _reachable_obstacle_inflation_cells:=1 _max_consecutive_stalls:=1"
fi

if [[ -z "$RRT_ARGS" ]]; then
  RRT_ARGS="_planner_mode:=astar _robot_radius:=0.22 _footprint_padding:=0.10 _smooth_grid_path:=false _inflation_radius:=0.22 _narrow_passage_extra_inflation_radii:=0.16 _narrow_passage_inflation_radius:=0.12 _waypoint_spacing:=0.10"
fi

if [[ -z "$SCAN_FILTER_ARGS" ]]; then
  SCAN_FILTER_ARGS="_max_range_margin:=0.18"
fi

if [[ "$CONTROLLER" == "nn" && -z "$CONTROLLER_ARGS" ]]; then
  CONTROLLER_ARGS="_max_angular_speed:=0.75 _front_stop_dist:=0.30 _side_stop_dist:=0.13 _side_scrape_dist:=0.10 _side_slow_dist:=0.24 _side_steer_gain:=0.18 _slow_dist:=0.58 _use_geometric_tracking:=true _use_progress_assist:=false _goal_tolerance:=0.07 _geometric_blend:=1.0 _geometric_max_linear:=0.18 _geometric_min_linear:=0.05 _geometric_linear_gain:=0.60 _geometric_angular_gain:=1.25 _geometric_heading_deadband:=0.035 _angular_smoothing:=0.35 _stuck_timeout:=2.8 _stuck_move_epsilon:=0.045 _recovery_back_duration:=1.45 _recovery_turn_duration:=1.0"
fi

# Append network_type if using raw_state (train_ros_nn.py model)
if [[ "$CONTROLLER" == "nn" && "$NETWORK_TYPE" == "raw_state" ]]; then
  CONTROLLER_ARGS="$CONTROLLER_ARGS _network_type:=raw_state"
fi

if [[ -z "$MAP_FILTER_ARGS" ]]; then
  MAP_FILTER_ARGS="_small_component_cells:=1 _obstacle_inflation_cells:=0"
fi

for arg in "${@:3}"; do
  case "$arg" in
    true|1|yes|gui|headless|false|0|no)
      GUI_MODE="$arg"
      ;;
    rviz|with-rviz)
      RVIZ_MODE="true"
      ;;
    no-rviz|without-rviz)
      RVIZ_MODE="false"
      ;;
    *)
      echo "[ERROR] Invalid optional argument: $arg (expected: gui | headless | rviz | no-rviz)"
      exit 1
      ;;
  esac
done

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

case "$RVIZ_MODE" in
  true|1|yes|rviz|with-rviz)
    RVIZ_MODE="true"
    ;;
  false|0|no|no-rviz|without-rviz)
    RVIZ_MODE="false"
    ;;
  *)
    echo "[ERROR] Invalid RViz mode: $RVIZ_MODE (expected: true | false | rviz | no-rviz)"
    exit 1
    ;;
esac

case "$WORLD" in
  house)
    SPAWN_X="${SPAWN_X:--3.0}"
    SPAWN_Y="${SPAWN_Y:-1.0}"
    GAZEBO_LAUNCH_CMD="roslaunch $PROJECT_ROOT/launch/turtlebot3_house_headless.launch gui:=$GAZEBO_GUI x_pos:=$SPAWN_X y_pos:=$SPAWN_Y"
    ;;
  world)
    SPAWN_X="${SPAWN_X:-0.0}"
    SPAWN_Y="${SPAWN_Y:-0.0}"
    GAZEBO_LAUNCH_CMD="roslaunch $PROJECT_ROOT/launch/turtlebot3_world_with_state.launch gui:=$GAZEBO_GUI x_pos:=$SPAWN_X y_pos:=$SPAWN_Y"
    ;;
  empty)
    SPAWN_X="${SPAWN_X:-0.0}"
    SPAWN_Y="${SPAWN_Y:-0.0}"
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

    if [[ "$NETWORK_TYPE" == "raw_state" ]]; then
      # raw_state model files live in scripts/ (from train_ros_nn.py)
      if [[ ! -f "$PROJECT_ROOT/scripts/trained_model_ros.h5" && ! -f "$PROJECT_ROOT/scripts/trained_model_ros.npz" ]]; then
        echo "[ERROR] Missing raw_state NN model. Expected one of:"
        echo "        $PROJECT_ROOT/scripts/trained_model_ros.h5"
        echo "        $PROJECT_ROOT/scripts/trained_model_ros.npz"
        exit 1
      fi
      # skip manifest checks — raw_state model is trained by train_ros_nn.py,
      # not the MPC-tracking pipeline
    else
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
    if [[ -f /home/ubuntu/catkin_ws/devel/setup.bash ]]; then
      source /home/ubuntu/catkin_ws/devel/setup.bash
    fi
    if [[ -f /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash ]]; then
      source /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash
    fi
    export ROS_PACKAGE_PATH=/home/ubuntu/final_Siqi_Zhang_ws/src:/home/ubuntu/catkin_ws/src:\${ROS_PACKAGE_PATH:-/opt/ros/noetic/share}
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
echo "[INFO] RViz       : $RVIZ_MODE"
echo "[INFO] Controller : $CONTROLLER"
echo "[INFO] Network type: $NETWORK_TYPE"
echo "[INFO] Model      : $MODEL"
echo "[INFO] Spawn      : x=$SPAWN_X y=$SPAWN_Y"
echo "[INFO] Manager args: ${MANAGER_ARGS:-<none>}"
echo "[INFO] RRT args    : ${RRT_ARGS:-<none>}"
echo "[INFO] Ctrl args   : ${CONTROLLER_ARGS:-<none>}"
echo "[INFO] Scan filter : ${SCAN_FILTER_ARGS:-<default>}"
echo "[INFO] Map filter  : ${MAP_FILTER_ARGS:-<default>}"
echo "[INFO] Logs       : $LOG_DIR"
echo "[INFO] Stack      : Hector SLAM + RRT + Motion Planner + ${CONTROLLER^^} Controller"

bash -lc "
  source /opt/ros/noetic/setup.bash
  if [[ -f /home/ubuntu/catkin_ws/devel/setup.bash ]]; then
    source /home/ubuntu/catkin_ws/devel/setup.bash
  fi
  if [[ -f /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash ]]; then
    source /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash
  fi
  existing=\$(rosnode list 2>/dev/null | grep -E '^/(gazebo|gazebo_gui|hector_mapping|map_filter_node|scan_filter_node|RRT_node|Motion_Planner|nncontroller|pidcontroller)(\$|_)' || true)
  if [[ -n \"\$existing\" ]]; then
    echo '[ERROR] Existing autonomy/Gazebo nodes are still running:'
    echo \"\$existing\"
    echo '        Stop the previous run with Ctrl+C, or close stale nodes before starting again.'
    exit 2
  fi
"

start_bg "01_gazebo" "$GAZEBO_LAUNCH_CMD"
sleep 6

bash -lc "
  set -e
  source /opt/ros/noetic/setup.bash
  if [[ -f /home/ubuntu/catkin_ws/devel/setup.bash ]]; then
    source /home/ubuntu/catkin_ws/devel/setup.bash
  fi
  if [[ -f /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash ]]; then
    source /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash
  fi
  export ROS_PACKAGE_PATH=/home/ubuntu/final_Siqi_Zhang_ws/src:/home/ubuntu/catkin_ws/src:\${ROS_PACKAGE_PATH:-/opt/ros/noetic/share}
  timeout 25 rostopic echo -n 1 /odom >/dev/null 2>&1
  timeout 25 rostopic echo -n 1 /scan >/dev/null 2>&1
" || {
  echo "[ERROR] Gazebo did not publish /odom or /scan. Check: $LOG_DIR/01_gazebo.log"
  echo "        In a VM, try headless first: ./start_autonomy.sh $WORLD $CONTROLLER headless"
  exit 1
}

bash -lc "
  source /opt/ros/noetic/setup.bash
  if [[ -f /home/ubuntu/catkin_ws/devel/setup.bash ]]; then
    source /home/ubuntu/catkin_ws/devel/setup.bash
  fi
  if [[ -f /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash ]]; then
    source /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash
  fi
  export ROS_PACKAGE_PATH=/home/ubuntu/final_Siqi_Zhang_ws/src:/home/ubuntu/catkin_ws/src:\${ROS_PACKAGE_PATH:-/opt/ros/noetic/share}
  timeout 8 rosrun tf tf_echo base_footprint base_scan >/dev/null 2>&1
" || {
  echo "[WARN] base_footprint->base_scan TF was not observed yet; continuing because robot_state_publisher may still be warming up."
}

start_bg "02_scan_filter" "python3 $PROJECT_ROOT/scripts/scan_filter_node.py $SCAN_FILTER_ARGS"
sleep 1

start_bg "03_slam" "roslaunch $PROJECT_ROOT/launch/turtlebot3_hector_tuned.launch scan_topic:=/scan_filtered"
sleep 5

start_bg "04_map_filter" "python3 $PROJECT_ROOT/scripts/map_filter_node.py $MAP_FILTER_ARGS"
sleep 1

bash -lc "
  set -e
  source /opt/ros/noetic/setup.bash
  if [[ -f /home/ubuntu/catkin_ws/devel/setup.bash ]]; then
    source /home/ubuntu/catkin_ws/devel/setup.bash
  fi
  if [[ -f /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash ]]; then
    source /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash
  fi
  export ROS_PACKAGE_PATH=/home/ubuntu/final_Siqi_Zhang_ws/src:/home/ubuntu/catkin_ws/src:\${ROS_PACKAGE_PATH:-/opt/ros/noetic/share}
  timeout 25 rostopic echo -n 1 /map_filtered >/dev/null 2>&1
" || {
  echo "[ERROR] Filtered map was not published. Check: $LOG_DIR/03_slam.log and $LOG_DIR/04_map_filter.log"
  exit 1
}

if [[ "$RVIZ_MODE" == "true" ]]; then
  start_bg "05_rviz" "rviz -d $PROJECT_ROOT/launch/exploration_tracking.rviz"
  sleep 2
fi

bash -lc "
  source /opt/ros/noetic/setup.bash
  if [[ -f /home/ubuntu/catkin_ws/devel/setup.bash ]]; then
    source /home/ubuntu/catkin_ws/devel/setup.bash
  fi
  if [[ -f /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash ]]; then
    source /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash
  fi
  export ROS_PACKAGE_PATH=/home/ubuntu/final_Siqi_Zhang_ws/src:/home/ubuntu/catkin_ws/src:\${ROS_PACKAGE_PATH:-/opt/ros/noetic/share}
  timeout 8 rosrun tf tf_echo map base_footprint >/dev/null 2>&1
" || {
  echo "[WARN] map->base_footprint TF was not observed yet; continuing, but check RViz TF if mapping looks wrong."
}

start_bg "06_rrt" "python3 $PROJECT_ROOT/scripts/RRT_node.py $RRT_ARGS"
sleep 2

start_bg "07_manager" "python3 $PROJECT_ROOT/scripts/Motion_Planner.py $MANAGER_ARGS"
sleep 2

start_bg "08_controller" "$CONTROLLER_CMD"
sleep 2

bash -lc "
  source /opt/ros/noetic/setup.bash
  if [[ -f /home/ubuntu/catkin_ws/devel/setup.bash ]]; then
    source /home/ubuntu/catkin_ws/devel/setup.bash
  fi
  if [[ -f /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash ]]; then
    source /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash
  fi
  export ROS_PACKAGE_PATH=/home/ubuntu/final_Siqi_Zhang_ws/src:/home/ubuntu/catkin_ws/src:\${ROS_PACKAGE_PATH:-/opt/ros/noetic/share}
  info=\$(rostopic info /cmd_vel 2>/dev/null || true)
  echo \"[CHECK] /cmd_vel publishers:\"
  echo \"\$info\" | sed -n '/Publishers:/,/Subscribers:/p'
  count=\$(echo \"\$info\" | awk '/^ \\* / && in_pub {n++} /^Publishers:/ {in_pub=1} /^Subscribers:/ {in_pub=0} END {print n+0}')
  if [[ \"\$count\" != \"1\" ]]; then
    echo \"[WARN] Expected exactly 1 /cmd_vel publisher, found \$count. Multiple publishers can make the robot jitter and corrupt SLAM.\"
  fi
"

echo
echo "[RUNNING] Stack is up. Press Ctrl+C to stop all launched processes."
echo "[TIP] Tail logs with: tail -f $LOG_DIR/07_manager.log"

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
