#!/usr/bin/env python3
import math
import os
import rospy
import numpy as np
from collections import deque
import tf2_ros
from geometry_msgs.msg import Point, PointStamped
from std_msgs.msg import Float64MultiArray
from nav_msgs.msg import Odometry, OccupancyGrid
from tf.transformations import euler_from_quaternion
from visualization_msgs.msg import Marker, MarkerArray

received_trajectory = False
trajectory_points = []

current_x = 0.0
current_y = 0.0
current_yaw = 0.0
odom_ready = False

map_grid = None
map_resolution = None
map_origin_x = None
map_origin_y = None
map_width = None
map_height = None
map_ready = False

tf_buffer = None
frontier_marker_pub = None
selected_goal_marker_pub = None

blacklisted_goals = []
recent_reached_goals = deque(maxlen=200)

use_goal_bounds = False
goal_min_x = -float("inf")
goal_max_x = float("inf")
goal_min_y = -float("inf")
goal_max_y = float("inf")
clicked_region_points = []


def wrap_to_pi(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def odom_callback(msg):
    global odom_ready
    odom_ready = True


def update_robot_pose_from_tf():
    """Update robot pose in map frame from TF (map -> base_footprint)."""
    global current_x, current_y, current_yaw, tf_buffer

    if tf_buffer is None:
        return False

    try:
        t = tf_buffer.lookup_transform("map", "base_footprint", rospy.Time(0), rospy.Duration(0.15))
    except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
        return False

    current_x = t.transform.translation.x
    current_y = t.transform.translation.y

    q = t.transform.rotation
    _, _, current_yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
    return True


def map_callback(msg):
    global map_grid, map_resolution, map_origin_x, map_origin_y
    global map_width, map_height, map_ready

    map_resolution = msg.info.resolution
    map_origin_x = msg.info.origin.position.x
    map_origin_y = msg.info.origin.position.y
    map_width = msg.info.width
    map_height = msg.info.height
    map_grid = np.array(msg.data, dtype=np.int16).reshape((map_height, map_width))
    map_ready = True


def clicked_point_callback(msg):
    """Optional RViz compatibility: four Publish Points define goal bounds.

    Older RRT explorer workflows ask users to click four rectangle corners and
    then a start point.  This manager does not need a manual start point, but
    accepting the same sequence makes RViz usage familiar while preserving the
    autonomous frontier-selection logic.
    """
    global clicked_region_points, use_goal_bounds
    global goal_min_x, goal_max_x, goal_min_y, goal_max_y, blacklisted_goals

    clicked_region_points.append((msg.point.x, msg.point.y))
    n = len(clicked_region_points)

    if n <= 4:
        rospy.loginfo(
            "RViz region point %d/4 received: (%.2f, %.2f)",
            n, msg.point.x, msg.point.y
        )

    if n == 4:
        xs = [p[0] for p in clicked_region_points[:4]]
        ys = [p[1] for p in clicked_region_points[:4]]
        goal_min_x = min(xs)
        goal_max_x = max(xs)
        goal_min_y = min(ys)
        goal_max_y = max(ys)
        use_goal_bounds = True
        blacklisted_goals = []
        rospy.loginfo(
            "RViz exploration bounds set: x=[%.2f, %.2f], y=[%.2f, %.2f]",
            goal_min_x, goal_max_x, goal_min_y, goal_max_y
        )

    if n >= 5:
        rospy.loginfo(
            "RViz start point received: (%.2f, %.2f). Keeping autonomous SLAM pose as start.",
            msg.point.x, msg.point.y
        )
        clicked_region_points = []


def trajectory_callback(msg):
    global received_trajectory, trajectory_points

    data = list(msg.data)

    if len(data) % 2 != 0:
        rospy.logwarn("Trajectory data length is not even.")
        return

    trajectory_points = []
    for i in range(0, len(data), 2):
        x = data[i]
        y = data[i + 1]
        trajectory_points.append((x, y))

    received_trajectory = True
    rospy.loginfo("Trajectory received with %d waypoints.", len(trajectory_points))

    print("\nTrajectory points (world coordinates):")
    for i, (x, y) in enumerate(trajectory_points):
        print("Point {}: ({:.3f}, {:.3f})".format(i + 1, x, y))


def world_to_grid(x, y):
    if not map_ready:
        return None

    mx = int((x - map_origin_x) / map_resolution)
    my = int((y - map_origin_y) / map_resolution)
    if mx < 0 or mx >= map_width or my < 0 or my >= map_height:
        return None
    return mx, my


def grid_to_world(mx, my):
    wx = map_origin_x + (mx + 0.5) * map_resolution
    wy = map_origin_y + (my + 0.5) * map_resolution
    return wx, wy


def prune_blacklisted_goals(ttl_s=50.0):
    global blacklisted_goals
    now = rospy.Time.now().to_sec()
    kept = []
    for item in blacklisted_goals:
        if len(item) >= 3:
            if now - item[2] <= ttl_s:
                kept.append(item)
        else:
            kept.append(item)
    blacklisted_goals = kept


def remember_blacklisted_goal(x, y):
    blacklisted_goals.append((x, y, rospy.Time.now().to_sec()))
    if len(blacklisted_goals) > 100:
        del blacklisted_goals[:-100]


def is_near_blacklisted(x, y, threshold=0.30):
    for item in blacklisted_goals:
        bx, by = item[0], item[1]
        if math.hypot(x - bx, y - by) < threshold:
            return True
    return False


def prune_recent_goals(cooldown_s=25.0):
    now = rospy.Time.now().to_sec()
    while recent_reached_goals and (now - recent_reached_goals[0][2]) > cooldown_s:
        recent_reached_goals.popleft()


def is_near_recent_goal(x, y, threshold=0.35):
    for gx, gy, _ in recent_reached_goals:
        if math.hypot(x - gx, y - gy) < threshold:
            return True
    return False


def in_goal_bounds(x, y):
    if not use_goal_bounds:
        return True
    return (goal_min_x <= x <= goal_max_x) and (goal_min_y <= y <= goal_max_y)


def remember_reached_goal(x, y):
    recent_reached_goals.append((x, y, rospy.Time.now().to_sec()))


def make_marker(marker_id, ns, marker_type, color, scale):
    marker = Marker()
    marker.header.frame_id = "map"
    marker.header.stamp = rospy.Time.now()
    marker.ns = ns
    marker.id = marker_id
    marker.type = marker_type
    marker.action = Marker.ADD
    marker.pose.orientation.w = 1.0
    marker.scale.x = scale[0]
    marker.scale.y = scale[1]
    marker.scale.z = scale[2]
    marker.color.r = color[0]
    marker.color.g = color[1]
    marker.color.b = color[2]
    marker.color.a = color[3]
    marker.lifetime = rospy.Duration(2.0)
    return marker


def publish_frontier_markers(candidates, selected=None):
    if frontier_marker_pub is None:
        return

    clear = Marker()
    clear.header.frame_id = "map"
    clear.header.stamp = rospy.Time.now()
    clear.action = Marker.DELETEALL

    marker_array = MarkerArray()
    marker_array.markers.append(clear)

    points = make_marker(
        0, "frontier_candidates", Marker.SPHERE_LIST,
        (0.1, 0.8, 1.0, 0.85), (0.12, 0.12, 0.12)
    )
    for _, gx, gy, _, _ in candidates[:80]:
        p = Point()
        p.x = gx
        p.y = gy
        p.z = 0.05
        points.points.append(p)
    marker_array.markers.append(points)
    frontier_marker_pub.publish(marker_array)

    if selected_goal_marker_pub is not None and selected is not None:
        gx, gy = selected
        selected_marker = make_marker(
            0, "selected_frontier", Marker.SPHERE,
            (1.0, 0.35, 0.05, 1.0), (0.28, 0.28, 0.28)
        )
        selected_marker.pose.position.x = gx
        selected_marker.pose.position.y = gy
        selected_marker.pose.position.z = 0.08
        selected_goal_marker_pub.publish(selected_marker)


def build_frontier_mask():
    if not map_ready:
        return None

    free = (map_grid == 0)
    unknown = (map_grid == -1)

    frontier = np.zeros_like(free, dtype=bool)
    if map_height < 3 or map_width < 3:
        return frontier

    for y in range(1, map_height - 1):
        for x in range(1, map_width - 1):
            if not free[y, x]:
                continue
            if np.any(unknown[y - 1:y + 2, x - 1:x + 2]):
                frontier[y, x] = True
    return frontier


def cluster_frontiers(frontier_mask, min_cluster_size=3):
    visited = np.zeros_like(frontier_mask, dtype=bool)
    clusters = []
    neighbors = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    ]

    for y in range(map_height):
        for x in range(map_width):
            if not frontier_mask[y, x] or visited[y, x]:
                continue

            q = deque([(x, y)])
            visited[y, x] = True
            cells = []

            while q:
                cx, cy = q.popleft()
                cells.append((cx, cy))
                for dx, dy in neighbors:
                    nx, ny = cx + dx, cy + dy
                    if nx < 0 or nx >= map_width or ny < 0 or ny >= map_height:
                        continue
                    if visited[ny, nx] or not frontier_mask[ny, nx]:
                        continue
                    visited[ny, nx] = True
                    q.append((nx, ny))

            if len(cells) >= min_cluster_size:
                clusters.append(cells)

    return clusters


def pick_frontier_goal():
    frontier_mask = build_frontier_mask()
    if frontier_mask is None:
        return None

    prune_recent_goals(cooldown_s=45.0)
    prune_blacklisted_goals(ttl_s=50.0)

    clusters = cluster_frontiers(frontier_mask)
    if not clusters:
        return None

    min_goal_dist = 0.45
    candidates = []

    for cells in clusters:
        xs = [c[0] for c in cells]
        ys = [c[1] for c in cells]
        cx = int(round(sum(xs) / float(len(xs))))
        cy = int(round(sum(ys) / float(len(ys))))

        # Cluster centroids can fall into an unknown/occupied cell for curved
        # frontiers.  Pick an actual frontier free cell nearest the centroid.
        gx_cell, gy_cell = min(
            cells,
            key=lambda c: (c[0] - cx) ** 2 + (c[1] - cy) ** 2
        )

        gx, gy = grid_to_world(gx_cell, gy_cell)
        if not in_goal_bounds(gx, gy):
            continue
        if is_near_blacklisted(gx, gy):
            continue

        dist = math.hypot(gx - current_x, gy - current_y)
        info_gain = float(len(cells))

        # Lower score is better. Keep distance relevant, but give meaningful
        # preference to larger frontier clusters so the robot leaves a room
        # instead of repeatedly cleaning up tiny nearby boundary fragments.
        score = dist - 0.008 * info_gain
        candidates.append((score, gx, gy, info_gain, dist))

    if not candidates:
        rospy.logwarn_throttle(
            5.0,
            "Frontier clusters found (%d), but all were filtered by bounds/blacklist.",
            len(clusters)
        )
        publish_frontier_markers([])
        return None

    candidates.sort(key=lambda item: item[0])

    for _, gx, gy, info_gain, dist in candidates:
        if dist < min_goal_dist:
            continue
        if is_near_recent_goal(gx, gy):
            continue
        publish_frontier_markers(candidates, selected=(gx, gy))
        return (gx, gy, info_gain, dist)

    for _, gx, gy, info_gain, dist in candidates:
        if is_near_recent_goal(gx, gy):
            continue
        publish_frontier_markers(candidates, selected=(gx, gy))
        return (gx, gy, info_gain, dist)

    # Last resort when every candidate is in cooldown radius.
    _, gx, gy, info_gain, dist = candidates[0]
    publish_frontier_markers(candidates, selected=(gx, gy))
    return (gx, gy, info_gain, dist)


def distance_to_point(x, y):
    return math.sqrt((current_x - x) ** 2 + (current_y - y) ** 2)


def publish_reference(ref_pub, x_ref, y_ref, theta_ref, mode):
    msg = Float64MultiArray()
    msg.data = [x_ref, y_ref, theta_ref, mode]
    ref_pub.publish(msg)


def publish_hold_reference(ref_pub):
    """Hold the robot at its current SLAM pose when no frontier is available."""
    if not update_robot_pose_from_tf():
        return

    publish_reference(ref_pub, current_x, current_y, current_yaw, mode=1)


def compute_waypoint_theta(index):
    """Use segment direction as reference heading for each waypoint."""
    if len(trajectory_points) <= 1:
        return current_yaw

    if index < len(trajectory_points) - 1:
        x0, y0 = trajectory_points[index]
        x1, y1 = trajectory_points[index + 1]
    else:
        x0, y0 = trajectory_points[index - 1]
        x1, y1 = trajectory_points[index]

    return math.atan2(y1 - y0, x1 - x0)


def follow_trajectory(ref_pub):
    global trajectory_points

    if len(trajectory_points) == 0:
        rospy.logwarn("No trajectory points to follow.")
        return False

    # Keep intermediate waypoint tolerance slightly relaxed to avoid
    # oscillation/stalling on dense paths, while preserving tighter final goal
    # convergence for the last point.
    waypoint_tol_mid = 0.24
    waypoint_tol_final = 0.35
    progress_eps = 0.03
    no_progress_timeout_mid = 6.0
    no_progress_timeout_final = 8.0
    rate = rospy.Rate(10)
    n = len(trajectory_points)
    consecutive_stalls = 0
    final_reached = False

    for i, (wx, wy) in enumerate(trajectory_points):
        is_last = (i == n - 1)
        # mode 0 (TURN→GO→TURN_TO_FINAL) only at the final goal so the robot
        # aligns its heading.  mode 1 (simultaneous steer+drive, stop at
        # position) is used for all intermediate waypoints to avoid the robot
        # spinning in place at every step.
        wp_mode = 1

        rospy.loginfo("Heading to waypoint %d/%d: (%.3f, %.3f) mode=%d",
                      i + 1, n, wx, wy, wp_mode)

        start_time = rospy.Time.now().to_sec()
        best_dist = float("inf")
        last_progress_time = start_time
        stalled = False
        while not rospy.is_shutdown():
            # Keep control loop state in map frame to match planner/reference.
            update_robot_pose_from_tf()
            now = rospy.Time.now().to_sec()
            dist = distance_to_point(wx, wy)
            rospy.loginfo("dist to wp %d: %.3f", i + 1, dist)

            theta_ref = compute_waypoint_theta(i)
            publish_reference(ref_pub, wx, wy, theta_ref, mode=wp_mode)
            waypoint_tol = waypoint_tol_final if is_last else waypoint_tol_mid
            if dist < waypoint_tol:
                rospy.loginfo("Reached waypoint %d", i + 1)
                consecutive_stalls = 0
                if is_last:
                    final_reached = True
                rospy.sleep(0.2)
                break

            if dist < (best_dist - progress_eps):
                best_dist = dist
                last_progress_time = now
            no_progress_timeout = no_progress_timeout_final if is_last else no_progress_timeout_mid
            if now - last_progress_time > no_progress_timeout:
                rospy.logwarn("No progress at waypoint %d for %.1fs (dist=%.3f). Skipping.",
                              i + 1, now - last_progress_time, dist)
                stalled = True
                break

            rate.sleep()
            if rospy.Time.now().to_sec() - start_time > 16.0:
                rospy.logwarn("Timeout at waypoint %d (dist=%.3f), skipping to next",
                              i + 1, dist)
                stalled = True
                break

        if stalled:
            consecutive_stalls += 1
            if consecutive_stalls >= 3:
                rospy.logwarn("Detected %d consecutive stalled waypoints. Aborting this trajectory for replanning.",
                              consecutive_stalls)
                break

    rospy.loginfo("Path execution finished (all waypoints processed or timed out).")
    return final_reached


def request_rrt_path(start_goal_pub, x_goal, y_goal):
    global received_trajectory, trajectory_points

    received_trajectory = False
    trajectory_points = []

    if not update_robot_pose_from_tf():
        rospy.logwarn("TF map->base_footprint unavailable. Cannot request RRT path yet.")
        return False

    msg = Float64MultiArray()
    msg.data = [current_x, current_y, x_goal, y_goal]

    rospy.loginfo("Requesting RRT path start=(%.2f, %.2f) goal=(%.2f, %.2f)",
                  current_x, current_y, x_goal, y_goal)
    start_goal_pub.publish(msg)

    timeout_s = 12.0
    t0 = rospy.Time.now().to_sec()
    rate = rospy.Rate(10)
    while not rospy.is_shutdown():
        if received_trajectory and len(trajectory_points) >= 2:
            return True
        if received_trajectory and len(trajectory_points) < 2:
            rospy.logwarn("Received degenerate trajectory with fewer than 2 waypoints")
            return False
        if rospy.Time.now().to_sec() - t0 > timeout_s:
            rospy.logwarn("Timed out waiting for /trajectory")
            return False
        rate.sleep()


def main():
    global blacklisted_goals, tf_buffer, frontier_marker_pub, selected_goal_marker_pub
    global use_goal_bounds, goal_min_x, goal_max_x, goal_min_y, goal_max_y

    rospy.init_node("Motion_Planner", anonymous=False)

    start_goal_pub = rospy.Publisher("/start_goal", Float64MultiArray, queue_size=10)
    ref_pub = rospy.Publisher("/reference_pose", Float64MultiArray, queue_size=10)
    frontier_marker_pub = rospy.Publisher("/frontier_markers", MarkerArray, queue_size=2)
    selected_goal_marker_pub = rospy.Publisher("/selected_frontier", Marker, queue_size=2)

    tf_buffer = tf2_ros.Buffer()
    tf2_ros.TransformListener(tf_buffer)

    rospy.Subscriber("/trajectory", Float64MultiArray, trajectory_callback)
    rospy.Subscriber("/odom", Odometry, odom_callback)
    rospy.Subscriber("/map", OccupancyGrid, map_callback)
    if rospy.get_param("~use_rviz_region", False):
        rospy.Subscriber("/clicked_point", PointStamped, clicked_point_callback)
        rospy.loginfo("RViz Publish Point exploration-region input enabled")

    world_hint = os.environ.get("AUTONOMY_WORLD", "").strip().lower()
    default_use_bounds = False
    use_goal_bounds = rospy.get_param("~use_goal_bounds", default_use_bounds)
    goal_min_x = rospy.get_param("~goal_min_x", -3.0)
    goal_max_x = rospy.get_param("~goal_max_x", 1.9)
    goal_min_y = rospy.get_param("~goal_min_y", -2.0)
    goal_max_y = rospy.get_param("~goal_max_y", 1.9)

    if use_goal_bounds:
        rospy.loginfo(
            "Goal bounds enabled: x=[%.2f, %.2f], y=[%.2f, %.2f]",
            goal_min_x, goal_max_x, goal_min_y, goal_max_y
        )
    else:
        rospy.loginfo("Goal bounds disabled")

    rospy.sleep(1.0)

    while not rospy.is_shutdown():
        rospy.loginfo("Waiting for /odom and /map ...")
        while not rospy.is_shutdown() and (not odom_ready or not map_ready):
            rospy.sleep(0.1)

        if not update_robot_pose_from_tf():
            rospy.logwarn_throttle(2.0, "Waiting for TF map->base_footprint ...")
            rospy.sleep(0.2)
            continue

        goal = pick_frontier_goal()
        if goal is None:
            rospy.logwarn_throttle(5.0, "No valid frontiers found. Exploration may be complete.")
            publish_hold_reference(ref_pub)
            rospy.sleep(0.2)
            continue

        x_goal, y_goal, info_gain, dist = goal
        rospy.loginfo("Selected frontier goal=(%.2f, %.2f), dist=%.2f, info_gain=%.0f",
                      x_goal, y_goal, dist, info_gain)

        if dist < 0.35:
            rospy.loginfo("Goal is already very close (dist=%.2f). Marking as reached and reselecting.", dist)
            remember_reached_goal(x_goal, y_goal)
            rospy.sleep(0.2)
            continue

        planned = request_rrt_path(start_goal_pub, x_goal, y_goal)
        if not planned:
            rospy.logwarn("Path planning failed for frontier goal; blacklisting it.")
            remember_blacklisted_goal(x_goal, y_goal)
            rospy.sleep(0.5)
            continue

        final_reached = follow_trajectory(ref_pub)

        update_robot_pose_from_tf()
        final_dist = math.hypot(current_x - x_goal, current_y - y_goal)
        if (not final_reached) or final_dist > 0.6:
            rospy.logwarn(
                "Could not approach frontier closely (final_reached=%s, final_dist=%.2f). Blacklisting.",
                final_reached,
                final_dist,
            )
            remember_blacklisted_goal(x_goal, y_goal)
        else:
            remember_reached_goal(x_goal, y_goal)
            rospy.loginfo("Frontier reached successfully. Selecting next frontier.")

        rospy.sleep(0.3)


if __name__ == "__main__":
    main()
