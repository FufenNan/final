#!/usr/bin/env python3
import math
import os
import rospy
import numpy as np
from collections import deque
import tf2_ros
from geometry_msgs.msg import Point, PointStamped
from std_msgs.msg import Float32, Float64MultiArray
from nav_msgs.msg import Odometry, OccupancyGrid
from tf.transformations import euler_from_quaternion
from visualization_msgs.msg import Marker, MarkerArray

try:
    import cv2
except ImportError:
    cv2 = None

received_trajectory = False
trajectory_points = []
trajectory_truncated = False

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
exploration_status_pub = None
exploration_percent_pub = None

blacklisted_goals = []
recent_reached_goals = deque(maxlen=200)

use_goal_bounds = False
goal_min_x = -float("inf")
goal_max_x = float("inf")
goal_min_y = -float("inf")
goal_max_y = float("inf")
clicked_region_points = []
last_coverage_stats = None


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
    publish_exploration_status()


def coverage_window_slices():
    if not map_ready:
        return None

    if not rospy.get_param("~coverage_use_goal_bounds", True) or not use_goal_bounds:
        return slice(0, map_height), slice(0, map_width), "map"

    min_x = min(goal_min_x, goal_max_x)
    max_x = max(goal_min_x, goal_max_x)
    min_y = min(goal_min_y, goal_max_y)
    max_y = max(goal_min_y, goal_max_y)

    x0 = int(math.floor((min_x - map_origin_x) / map_resolution))
    x1 = int(math.ceil((max_x - map_origin_x) / map_resolution))
    y0 = int(math.floor((min_y - map_origin_y) / map_resolution))
    y1 = int(math.ceil((max_y - map_origin_y) / map_resolution))

    x0 = max(0, min(map_width, x0))
    x1 = max(0, min(map_width, x1))
    y0 = max(0, min(map_height, y0))
    y1 = max(0, min(map_height, y1))

    if x1 <= x0 or y1 <= y0:
        return slice(0, map_height), slice(0, map_width), "map"
    return slice(y0, y1), slice(x0, x1), "bounds"


def compute_exploration_coverage():
    if not map_ready or map_grid is None:
        return None

    slices = coverage_window_slices()
    if slices is None:
        return None

    y_slice, x_slice, scope = slices
    roi = map_grid[y_slice, x_slice]
    total = int(roi.size)
    if total == 0:
        return None

    known = int(np.count_nonzero(roi >= 0))
    free = int(np.count_nonzero(roi == 0))
    occupied = int(np.count_nonzero(roi > 0))
    unknown = total - known
    cell_area = map_resolution * map_resolution
    percent = 100.0 * known / float(total)

    return {
        "scope": scope,
        "percent": percent,
        "total_cells": total,
        "known_cells": known,
        "free_cells": free,
        "occupied_cells": occupied,
        "unknown_cells": unknown,
        "known_area": known * cell_area,
        "free_area": free * cell_area,
        "occupied_area": occupied * cell_area,
        "unknown_area": unknown * cell_area,
        "total_area": total * cell_area,
    }


def publish_exploration_status():
    global last_coverage_stats

    stats = compute_exploration_coverage()
    if stats is None:
        return
    last_coverage_stats = stats

    if exploration_percent_pub is not None:
        exploration_percent_pub.publish(Float32(data=stats["percent"]))

    if exploration_status_pub is None:
        return

    marker = make_marker(
        0, "exploration_status", Marker.TEXT_VIEW_FACING,
        (1.0, 1.0, 1.0, 1.0), (0.0, 0.0, 0.28)
    )
    marker.lifetime = rospy.Duration(1.5)

    if update_robot_pose_from_tf():
        marker.pose.position.x = current_x
        marker.pose.position.y = current_y + 0.65
    else:
        marker.pose.position.x = map_origin_x + 0.5 * map_width * map_resolution
        marker.pose.position.y = map_origin_y + 0.5 * map_height * map_resolution
    marker.pose.position.z = 0.35

    marker.text = (
        "Explored: {percent:.1f}% ({scope})\n"
        "Known: {known_area:.1f}/{total_area:.1f} m^2\n"
        "Free: {free_area:.1f}  Occupied: {occupied_area:.1f}"
    ).format(**stats)
    exploration_status_pub.publish(marker)

    rospy.loginfo_throttle(
        5.0,
        "Exploration coverage: %.1f%% (%s, known %.1f / %.1f m^2)",
        stats["percent"],
        stats["scope"],
        stats["known_area"],
        stats["total_area"],
    )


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
        publish_exploration_status()

    if n >= 5:
        rospy.loginfo(
            "RViz start point received: (%.2f, %.2f). Keeping autonomous SLAM pose as start.",
            msg.point.x, msg.point.y
        )
        clicked_region_points = []


def trajectory_callback(msg):
    global received_trajectory, trajectory_points, trajectory_truncated

    data = list(msg.data)

    if len(data) % 2 != 0:
        rospy.logwarn("Trajectory data length is not even.")
        return

    trajectory_points = []
    trajectory_truncated = False
    for i in range(0, len(data), 2):
        x = data[i]
        y = data[i + 1]
        trajectory_points.append((x, y))

    received_trajectory = True
    rospy.loginfo("Trajectory received with %d waypoints.", len(trajectory_points))

    print("\nTrajectory points (world coordinates):")
    for i, (x, y) in enumerate(trajectory_points):
        print("Point {}: ({:.3f}, {:.3f})".format(i + 1, x, y))


def trajectory_length(points):
    if len(points) < 2:
        return 0.0

    total = 0.0
    for i in range(1, len(points)):
        total += math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1])
    return total


def truncate_trajectory_to_horizon(max_length):
    global trajectory_points, trajectory_truncated

    if max_length <= 0.0 or len(trajectory_points) < 2:
        trajectory_truncated = False
        return

    total_length = trajectory_length(trajectory_points)
    if total_length <= max_length:
        trajectory_truncated = False
        return

    truncated = [trajectory_points[0]]
    travelled = 0.0

    for i in range(1, len(trajectory_points)):
        x0, y0 = trajectory_points[i - 1]
        x1, y1 = trajectory_points[i]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len < 1e-6:
            continue

        if travelled + seg_len >= max_length:
            ratio = (max_length - travelled) / seg_len
            ratio = max(0.0, min(1.0, ratio))
            truncated.append((x0 + ratio * (x1 - x0), y0 + ratio * (y1 - y0)))
            break

        truncated.append((x1, y1))
        travelled += seg_len

    if len(truncated) < 2:
        truncated = trajectory_points[:2]

    trajectory_points = truncated
    trajectory_truncated = True
    rospy.loginfo(
        "Trajectory truncated to local %.2fm horizon (%d waypoints kept, original length %.2fm).",
        max_length,
        len(trajectory_points),
        total_length,
    )


def drop_planner_start_waypoint(max_start_dist):
    global trajectory_points

    if len(trajectory_points) < 2:
        return
    if not update_robot_pose_from_tf():
        return

    sx, sy = trajectory_points[0]
    start_dist = math.hypot(current_x - sx, current_y - sy)
    if start_dist <= max_start_dist:
        dropped = trajectory_points.pop(0)
        rospy.loginfo(
            "Dropping planner start waypoint (%.3f, %.3f), dist from robot %.3f.",
            dropped[0],
            dropped[1],
            start_dist,
        )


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


def is_near_blacklisted(x, y, threshold=None):
    if threshold is None:
        threshold = rospy.get_param("~blacklist_radius", 0.45)
    for item in blacklisted_goals:
        bx, by = item[0], item[1]
        if math.hypot(x - bx, y - by) < threshold:
            return True
    return False


def prune_recent_goals(cooldown_s=25.0):
    now = rospy.Time.now().to_sec()
    while recent_reached_goals and (now - recent_reached_goals[0][2]) > cooldown_s:
        recent_reached_goals.popleft()


def is_near_recent_goal(x, y, threshold=None):
    if threshold is None:
        threshold = rospy.get_param("~recent_goal_radius", 0.45)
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


def obstacle_clearance_map():
    if not map_ready:
        return None

    if cv2 is None:
        rospy.logwarn_throttle(
            10.0,
            "OpenCV is unavailable; frontier obstacle-clearance filtering is disabled.",
        )
        return None

    occupied = (map_grid > 0)

    known_obstacle_free = np.ones((map_height, map_width), dtype=np.uint8)
    known_obstacle_free[occupied] = 0
    return cv2.distanceTransform(known_obstacle_free, cv2.DIST_L2, 5) * map_resolution


def nearest_reachable_seed(free_mask, start_cell, max_radius=12):
    if start_cell is None:
        return None

    sx, sy = start_cell
    if 0 <= sx < map_width and 0 <= sy < map_height and free_mask[sy, sx]:
        return sx, sy

    for radius in range(1, max_radius + 1):
        x0 = max(0, sx - radius)
        x1 = min(map_width - 1, sx + radius)
        y0 = max(0, sy - radius)
        y1 = min(map_height - 1, sy + radius)
        best = None
        best_d2 = float("inf")

        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                if x not in (x0, x1) and y not in (y0, y1):
                    continue
                if not free_mask[y, x]:
                    continue
                d2 = (x - sx) ** 2 + (y - sy) ** 2
                if d2 < best_d2:
                    best = (x, y)
                    best_d2 = d2
        if best is not None:
            return best

    return None


def reachable_free_mask():
    if not map_ready:
        return None

    free = (map_grid == 0)

    inflation_cells = rospy.get_param("~reachable_obstacle_inflation_cells", 1)
    if cv2 is not None and inflation_cells > 0:
        kernel_size = 2 * int(inflation_cells) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        inflated_occupied = cv2.dilate((map_grid > 0).astype(np.uint8), kernel).astype(bool)
        free = free & (~inflated_occupied)

    seed = nearest_reachable_seed(free, world_to_grid(current_x, current_y))
    if seed is None:
        rospy.logwarn_throttle(
            5.0,
            "Could not find a reachable free seed near robot; frontier reachability filter disabled.",
        )
        return None

    reachable = np.zeros((map_height, map_width), dtype=bool)
    q = deque([seed])
    reachable[seed[1], seed[0]] = True
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while q:
        cx, cy = q.popleft()
        for dx, dy in neighbors:
            nx = cx + dx
            ny = cy + dy
            if nx < 0 or nx >= map_width or ny < 0 or ny >= map_height:
                continue
            if reachable[ny, nx] or not free[ny, nx]:
                continue
            reachable[ny, nx] = True
            q.append((nx, ny))

    return reachable


def pick_frontier_goal():
    frontier_mask = build_frontier_mask()
    if frontier_mask is None:
        return None

    reachable = reachable_free_mask()
    if reachable is not None:
        frontier_mask = frontier_mask & reachable

    prune_recent_goals(cooldown_s=45.0)
    prune_blacklisted_goals(ttl_s=50.0)

    min_cluster_size = rospy.get_param("~min_frontier_cluster_size", 8)
    min_goal_clearance = rospy.get_param("~min_goal_clearance", 0.32)
    clusters = cluster_frontiers(frontier_mask, min_cluster_size=min_cluster_size)
    if not clusters:
        return None

    clearance = obstacle_clearance_map()

    min_goal_dist = rospy.get_param("~min_frontier_goal_dist", 0.45)
    max_goal_dist = rospy.get_param("~max_frontier_goal_dist", 1.8)
    candidates = []

    for cells in clusters:
        xs = [c[0] for c in cells]
        ys = [c[1] for c in cells]
        cx = int(round(sum(xs) / float(len(xs))))
        cy = int(round(sum(ys) / float(len(ys))))

        usable_cells = []
        for cell in cells:
            gx_cell, gy_cell = cell
            if reachable is not None and not reachable[gy_cell, gx_cell]:
                continue
            cell_clearance = float(clearance[gy_cell, gx_cell]) if clearance is not None else min_goal_clearance
            if cell_clearance >= min_goal_clearance:
                usable_cells.append((cell, cell_clearance))

        if not usable_cells:
            continue

        # Cluster centroids can fall into an unknown/occupied cell for curved
        # frontiers. Pick a frontier cell with enough obstacle clearance while
        # staying close to the cluster center.
        (gx_cell, gy_cell), cell_clearance = min(
            usable_cells,
            key=lambda item: (
                (item[0][0] - cx) ** 2 + (item[0][1] - cy) ** 2
                - 16.0 * (item[1] / max(map_resolution, 1e-6))
            )
        )

        gx, gy = grid_to_world(gx_cell, gy_cell)
        if not in_goal_bounds(gx, gy):
            continue
        if is_near_blacklisted(gx, gy):
            continue

        dist = math.hypot(gx - current_x, gy - current_y)
        if dist < min_goal_dist:
            continue

        info_gain = float(len(cells))

        # Lower score is better. Keep distance relevant, but give meaningful
        # preference to larger frontier clusters so the robot leaves a room
        # instead of repeatedly cleaning up tiny nearby boundary fragments.
        clearance_bonus = min(cell_clearance, 0.8)
        score = 1.6 * dist - 0.003 * info_gain - 0.25 * clearance_bonus
        candidates.append((score, gx, gy, info_gain, dist))

    if not candidates:
        rospy.logwarn_throttle(
            5.0,
            "Frontier clusters found (%d), but all were filtered by bounds/blacklist.",
            len(clusters)
        )
        publish_frontier_markers([])
        return None

    local_candidates = [item for item in candidates if item[4] <= max_goal_dist]
    if local_candidates:
        candidates = local_candidates
    else:
        rospy.logwarn_throttle(
            5.0,
            "No frontier within %.1fm; falling back to nearest reachable frontier.",
            max_goal_dist,
        )
        candidates.sort(key=lambda item: item[4])
        candidates = candidates[:8]

    candidates.sort(key=lambda item: item[0])

    for _, gx, gy, info_gain, dist in candidates:
        if is_near_recent_goal(gx, gy):
            continue
        publish_frontier_markers(candidates, selected=(gx, gy))
        return (gx, gy, info_gain, dist)

    rospy.logwarn_throttle(
        5.0,
        "All reachable frontier candidates are in cooldown/blacklist; holding position briefly.",
    )
    publish_frontier_markers(candidates)
    return None


def distance_to_point(x, y):
    return math.sqrt((current_x - x) ** 2 + (current_y - y) ** 2)


def should_advance_past_waypoint(index, dist, waypoint_tol):
    if dist < waypoint_tol:
        return True
    if index >= len(trajectory_points) - 1:
        return False

    wx, wy = trajectory_points[index]
    nx, ny = trajectory_points[index + 1]
    seg_x = nx - wx
    seg_y = ny - wy
    seg_len_sq = seg_x * seg_x + seg_y * seg_y
    if seg_len_sq < 1e-8:
        return True

    # If the robot has crossed the plane through this waypoint perpendicular to
    # the next path segment, this dense intermediate point is behind us.  Do not
    # turn back just to hit a 10cm grid waypoint.
    progress = ((current_x - wx) * seg_x + (current_y - wy) * seg_y) / seg_len_sq
    next_dist = math.hypot(current_x - nx, current_y - ny)
    if progress > 0.25 and next_dist + 0.03 < dist:
        return True

    return False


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


def lookahead_waypoint_index(start_index, lookahead_distance, max_turn_angle):
    if lookahead_distance <= 0.0 or start_index >= len(trajectory_points) - 1:
        return start_index

    travelled = 0.0
    last_x, last_y = trajectory_points[start_index]
    base_heading = compute_waypoint_theta(start_index)
    for idx in range(start_index + 1, len(trajectory_points)):
        x, y = trajectory_points[idx]
        segment_heading = math.atan2(y - last_y, x - last_x)
        if abs(wrap_to_pi(segment_heading - base_heading)) > max_turn_angle:
            return max(start_index, idx - 1)
        travelled += math.hypot(x - last_x, y - last_y)
        if travelled >= lookahead_distance:
            return idx
        last_x, last_y = x, y

    return len(trajectory_points) - 1


def follow_trajectory(ref_pub):
    global trajectory_points

    if len(trajectory_points) == 0:
        rospy.logwarn("No trajectory points to follow.")
        return False

    # Keep intermediate waypoint tolerance slightly relaxed to avoid
    # oscillation/stalling on dense paths, while preserving tighter final goal
    # convergence for the last point.
    waypoint_tol_mid = rospy.get_param("~waypoint_tol_mid", 0.18)
    waypoint_tol_final = rospy.get_param("~waypoint_tol_final", 0.25)
    progress_eps = 0.03
    no_progress_timeout_mid = 6.0
    no_progress_timeout_final = 8.0
    max_consecutive_stalls = rospy.get_param("~max_consecutive_stalls", 2)
    tracking_lookahead = rospy.get_param("~tracking_lookahead_distance", 0.0)
    tracking_lookahead_max_turn = rospy.get_param("~tracking_lookahead_max_turn", 0.22)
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
            target_index = lookahead_waypoint_index(
                i,
                tracking_lookahead if not is_last else 0.0,
                tracking_lookahead_max_turn,
            )
            tx, ty = trajectory_points[target_index]
            rospy.loginfo("dist to wp %d: %.3f target=%d", i + 1, dist, target_index + 1)

            theta_ref = compute_waypoint_theta(target_index)
            publish_reference(ref_pub, tx, ty, theta_ref, mode=wp_mode)
            waypoint_tol = waypoint_tol_final if is_last else waypoint_tol_mid
            if should_advance_past_waypoint(i, dist, waypoint_tol):
                rospy.loginfo("Reached/skipped waypoint %d", i + 1)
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

            try:
                rate.sleep()
            except rospy.exceptions.ROSTimeMovedBackwardsException:
                rospy.logwarn("ROS time moved backwards while following trajectory; aborting this trajectory.")
                stalled = True
                break
            if rospy.Time.now().to_sec() - start_time > 16.0:
                rospy.logwarn("Timeout at waypoint %d (dist=%.3f), skipping to next",
                              i + 1, dist)
                stalled = True
                break

        if stalled:
            consecutive_stalls += 1
            if consecutive_stalls >= max_consecutive_stalls:
                rospy.logwarn("Detected %d consecutive stalled waypoints. Aborting this trajectory for replanning.",
                              consecutive_stalls)
                break

    rospy.loginfo("Path execution finished (all waypoints processed or timed out).")
    return final_reached


def request_rrt_path(start_goal_pub, x_goal, y_goal):
    global received_trajectory, trajectory_points, trajectory_truncated

    received_trajectory = False
    trajectory_points = []
    trajectory_truncated = False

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
            drop_planner_start_waypoint(rospy.get_param("~drop_start_waypoint_dist", 0.30))
            max_exec_len = rospy.get_param("~max_local_path_execution_length", 0.9)
            truncate_trajectory_to_horizon(max_exec_len)
            return True
        if received_trajectory and len(trajectory_points) == 1:
            return True
        if received_trajectory and len(trajectory_points) < 1:
            rospy.logwarn("Received empty trajectory")
            return False
        if rospy.Time.now().to_sec() - t0 > timeout_s:
            rospy.logwarn("Timed out waiting for /trajectory")
            return False
        try:
            rate.sleep()
        except rospy.exceptions.ROSTimeMovedBackwardsException:
            rospy.logwarn("ROS time moved backwards while waiting for /trajectory")
            return False


def main():
    global blacklisted_goals, tf_buffer, frontier_marker_pub, selected_goal_marker_pub
    global use_goal_bounds, goal_min_x, goal_max_x, goal_min_y, goal_max_y
    global exploration_status_pub, exploration_percent_pub, trajectory_truncated

    rospy.init_node("Motion_Planner", anonymous=False)

    start_goal_pub = rospy.Publisher("/start_goal", Float64MultiArray, queue_size=10)
    ref_pub = rospy.Publisher("/reference_pose", Float64MultiArray, queue_size=10)
    frontier_marker_pub = rospy.Publisher("/frontier_markers", MarkerArray, queue_size=2)
    selected_goal_marker_pub = rospy.Publisher("/selected_frontier", Marker, queue_size=2)
    exploration_status_pub = rospy.Publisher("/exploration_status", Marker, queue_size=2)
    exploration_percent_pub = rospy.Publisher("/exploration_coverage_percent", Float32, queue_size=2)

    tf_buffer = tf2_ros.Buffer()
    tf2_ros.TransformListener(tf_buffer)

    rospy.Subscriber("/trajectory", Float64MultiArray, trajectory_callback)
    rospy.Subscriber("/odom", Odometry, odom_callback)
    map_topic = rospy.get_param("~map_topic", "/map_filtered")
    rospy.Subscriber(map_topic, OccupancyGrid, map_callback)
    rospy.loginfo("Motion_Planner listening for occupancy grid on %s", map_topic)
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
        publish_exploration_status()

        goal = pick_frontier_goal()
        if goal is None:
            rospy.logwarn_throttle(5.0, "No valid frontiers found. Exploration may be complete.")
            publish_hold_reference(ref_pub)
            rospy.sleep(0.2)
            continue

        x_goal, y_goal, info_gain, dist = goal
        rospy.loginfo("Selected frontier goal=(%.2f, %.2f), dist=%.2f, info_gain=%.0f",
                      x_goal, y_goal, dist, info_gain)

        if dist < rospy.get_param("~min_frontier_goal_dist", 0.45):
            rospy.loginfo("Goal is already very close (dist=%.2f). Blacklisting local frontier fragment and reselecting.", dist)
            remember_blacklisted_goal(x_goal, y_goal)
            remember_reached_goal(x_goal, y_goal)
            rospy.sleep(0.2)
            continue

        while not rospy.is_shutdown():
            planned = request_rrt_path(start_goal_pub, x_goal, y_goal)
            if not planned:
                rospy.logwarn("Path planning failed for frontier goal; blacklisting it.")
                remember_blacklisted_goal(x_goal, y_goal)
                rospy.sleep(0.5)
                break

            final_reached = follow_trajectory(ref_pub)

            update_robot_pose_from_tf()
            final_dist = math.hypot(current_x - x_goal, current_y - y_goal)
            if trajectory_truncated and final_reached and final_dist > 0.6:
                rospy.loginfo(
                    "Completed local path segment toward same frontier; replanning next segment from updated pose."
                )
                rospy.sleep(0.1)
                continue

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
            break

        rospy.sleep(0.3)


if __name__ == "__main__":
    main()
