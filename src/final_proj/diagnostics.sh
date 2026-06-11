#!/usr/bin/env bash
# ============================================================================
# Integration diagnostic — checks every link in the autonomous stack pipeline.
#
# Usage:
#   1. Start the full stack:   ./start_autonomy.sh house nn headless
#   2. In another terminal:    bash diagnostics.sh
#
# What it checks (each builds on the previous):
#   1. Gazebo       — /odom, /scan
#   2. Hector SLAM  — /map, TF map->base_footprint
#   3. RRT_node     — /start_goal → /trajectory round-trip
#   4. Motion_Planner — /reference_pose
#   5. nn_controller — /cmd_vel
# ============================================================================
set -euo pipefail

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

pass_cnt=0
fail_cnt=0
warn_cnt=0

pass() { echo -e "  ${GREEN}[PASS]${NC} $1"; pass_cnt=$((pass_cnt + 1)); }
fail() { echo -e "  ${RED}[FAIL]${NC} $1"; fail_cnt=$((fail_cnt + 1)); }
warn() { echo -e "  ${YELLOW}[WARN]${NC} $1"; warn_cnt=$((warn_cnt + 1)); }
topic_ready() { timeout 5 rostopic echo -n 1 "$1" >/dev/null 2>&1; }
count_subs() { rostopic info "$1" 2>/dev/null | grep -c "Subscribers:" || echo 0; }

echo "============================================================"
echo " Autonomous Stack — Integration Diagnostic"
echo "============================================================"
echo ""

# ---- 1. Gazebo -----------------------------------------------------------
echo "── 1. Gazebo ──────────────────────────────────────────────"

if topic_ready /odom; then
    pass "/odom is publishing"
else
    fail "/odom is NOT publishing — Gazebo may not be running"
fi

if topic_ready /scan; then
    pass "/scan is publishing"
else
    fail "/scan is NOT publishing — robot may not have a laser or Gazebo is down"
fi

echo ""

# ---- 2. Hector SLAM ------------------------------------------------------
echo "── 2. Hector SLAM ─────────────────────────────────────────"

if topic_ready /map; then
    pass "/map is publishing"
else
    fail "/map is NOT publishing — Hector SLAM may not be running"
fi

# Check TF map->base_footprint
if timeout 5 rosrun tf tf_echo map base_footprint >/dev/null 2>&1; then
    pass "TF map->base_footprint is available"
else
    fail "TF map->base_footprint is NOT available — nn_controller and Motion_Planner need this for pose"
    echo "       → Check: roslaunch turtlebot3_slam turtlebot3_hector.launch"
fi

echo ""

# ---- 3. RRT_node ---------------------------------------------------------
echo "── 3. RRT_node ────────────────────────────────────────────"

START_GOAL_SUBS=$(count_subs /start_goal)
if [ "$START_GOAL_SUBS" -gt 0 ]; then
    pass "/start_goal has $START_GOAL_SUBS subscriber(s) → RRT_node is listening"
else
    fail "/start_goal has 0 subscribers → RRT_node is NOT running"
fi

TRAJ_SUBS=$(count_subs /trajectory)
if [ "$TRAJ_SUBS" -gt 0 ]; then
    pass "/trajectory has $TRAJ_SUBS subscriber(s) → Motion_Planner is listening"
else
    fail "/trajectory has 0 subscribers → Motion_Planner is NOT listening"
fi

echo ""

# ---- 4. Motion_Planner ---------------------------------------------------
echo "── 4. Motion_Planner ──────────────────────────────────────"

REF_SUBS=$(count_subs /reference_pose)
if [ "$REF_SUBS" -gt 0 ]; then
    pass "/reference_pose has $REF_SUBS subscriber(s) → nn_controller is listening"
else
    fail "/reference_pose has 0 subscribers → nn_controller is NOT listening for goals"
fi

# Try to capture the latest reference_pose
REF_MSG=$(timeout 8 rostopic echo -n 1 /reference_pose 2>/dev/null || true)
if [ -n "$REF_MSG" ]; then
    pass "/reference_pose is publishing data"
    echo "       Last msg: $REF_MSG"
else
    fail "/reference_pose is NOT publishing — Motion_Planner may be stuck waiting for /map or RRT"
    echo "       Possible causes:"
    echo "         - Motion_Planner waiting for /map and /odom"
    echo "         - No frontiers found (exploration complete or SLAM not running)"
    echo "         - RRT planning failing repeatedly"
fi

echo ""

# ---- 5. nn_controller → /cmd_vel -----------------------------------------
echo "── 5. nn_controller → /cmd_vel ────────────────────────────"

CMD_SUBS=$(count_subs /cmd_vel)
if [ "$CMD_SUBS" -gt 0 ]; then
    pass "/cmd_vel has $CMD_SUBS subscriber(s) → Gazebo is listening"
else
    fail "/cmd_vel has 0 subscribers → Gazebo robot is NOT listening for velocity commands"
fi

CMD_MSG=$(timeout 8 rostopic echo -n 1 /cmd_vel 2>/dev/null || true)
if [ -n "$CMD_MSG" ]; then
    # Check if cmd_vel is non-zero
    if echo "$CMD_MSG" | grep -q "linear"; then
        VX=$(echo "$CMD_MSG" | grep "x:" | head -1 | sed 's/.*x: //')
        AZ=$(echo "$CMD_MSG" | grep "z:" | head -2 | tail -1 | sed 's/.*z: //')
        VX_VAL=$(echo "$VX" | tr -d ' ')
        AZ_VAL=$(echo "$AZ" | tr -d ' ')
        if [ "$VX_VAL" = "0.0" ] && [ "$AZ_VAL" = "0.0" ]; then
            warn "/cmd_vel is publishing but v=0.0, w=0.0 — nn_controller is sending STOP"
            echo "       → nn_controller thinks goal is reached or can't get valid pose/goal"
        else
            pass "/cmd_vel is publishing non-zero: v=$VX_VAL, w=$AZ_VAL → robot SHOULD be moving"
        fi
    fi
else
    fail "/cmd_vel is NOT publishing — nn_controller is not running or stuck"
    echo "       Check: python3 scripts/nn_controller.py"
fi

echo ""

# ---- Summary -------------------------------------------------------------
echo "============================================================"
printf "Results: ${GREEN}%d passed${NC}, ${YELLOW}%d warnings${NC}, ${RED}%d failed${NC}\n" $pass_cnt $warn_cnt $fail_cnt

if [ "$fail_cnt" -eq 0 ] && [ "$warn_cnt" -eq 0 ]; then
    echo "✓ All checks passed — the full pipeline is healthy."
elif [ "$fail_cnt" -eq 0 ]; then
    echo "✓ No hard failures, but check warnings above."
else
    echo "✗ Failures detected. The FIRST failure in the chain is the root cause."
    echo "  Fix that and re-run this diagnostic."
fi
echo "============================================================"
