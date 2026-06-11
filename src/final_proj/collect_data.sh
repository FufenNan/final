#!/usr/bin/env bash
# ============================================================================
# MPC data collection for NN training.
#
# Usage:
#   ./collect_data.sh house [minutes]
#   ./collect_data.sh world [minutes]
#   ./collect_data.sh house 30   # collect for 30 minutes (default 60)
# ============================================================================
set -euo pipefail

WORLD="${1:-house}"
MINUTES="${2:-60}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

case "$WORLD" in
  house)
    LAUNCH_FILE="mpc_data_collection_house.launch"
    ;;
  world)
    LAUNCH_FILE="mpc_data_collection_world.launch"
    ;;
  *)
    echo "Usage: $0 <house|world> [minutes]"
    exit 1
    ;;
esac

echo "============================================================"
echo " MPC Data Collection — $WORLD.world"
echo " Duration: $MINUTES minutes"
echo " Output:   $PROJECT_ROOT/models/datasets/${WORLD}_world_mpc.csv"
echo "============================================================"

bash -lc "
  set -e
  source /opt/ros/noetic/setup.bash
  source /home/ubuntu/final_Siqi_Zhang_ws/devel/setup.bash
  export TURTLEBOT3_MODEL=waffle_pi
  export LIBGL_ALWAYS_SOFTWARE=1
  export SVGA_VGPU10=0

  roslaunch final_proj $LAUNCH_FILE &
  LAUNCH_PID=\$!

  # Wait for Gazebo + MPC to initialize
  sleep 25

  # Run for specified duration
  SECONDS=\$(($MINUTES * 60))
  echo \"[collect] Recording for \${SECONDS}s ...\"
  sleep \$SECONDS

  echo \"[collect] Done. Shutting down...\"
  kill \$LAUNCH_PID 2>/dev/null || true
  sleep 3
  kill -9 \$LAUNCH_PID 2>/dev/null || true

  echo \"[collect] Data saved.\"
"
