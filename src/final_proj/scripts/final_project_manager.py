#!/usr/bin/env python3
"""
Final project task manager.

This node closes the loop between SLAM, frontier selection, RRT planning, and
the Lab 8 /reference_pose controller.
"""

import math
import random
from collections import deque

import numpy as np
import rospy
import tf
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from std_msgs.msg import Float64MultiArray
from visualization_msgs.msg import Marker

try:
    import cv2
except ImportError:
    cv2 = None


class OccupancyRRT:
    def __init__(self, grid, rng, clearance_cells=0):
        self.grid = grid
        self.rng = rng
        self.height, self.width = grid.shape
        self.clearance_cells = clearance_cells  # extra clearance for smooth()

    def is_free(self, cell):
        x, y = cell
        return 0 <= x < self.width and 0 <= y < self.height and self.grid[y, x]

    def line_is_free(self, a, b):
        x0, y0 = a
        x1, y1 = b
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy

        while True:
            if not self.is_free((x0, y0)):
                return False
            if x0 == x1 and y0 == y1:
                return True
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy

    def line_has_clearance(self, a, b):
        """Check the line segment has *clearance_cells* of free space on both
        sides.  Falls back to line_is_free when clearance_cells == 0."""
        if self.clearance_cells <= 0:
            return self.line_is_free(a, b)

        # Quick-reject: centreline must be free first
        if not self.line_is_free(a, b):
            return False

        x0, y0 = a
        x1, y1 = b
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy

        length = math.hypot(x1 - x0, y1 - y0)
        if length < 1e-6:
            return self.is_free(a)
        px = -(y1 - y0) / length
        py = (x1 - x0) / length
        c = self.clearance_cells

        while True:
            # Check side bands (±c cells perpendicular)
            for k in range(1, c + 1):
                if not self.is_free((int(round(x0 + k * px)), int(round(y0 + k * py)))):
                    return False
                if not self.is_free((int(round(x0 - k * px)), int(round(y0 - k * py)))):
                    return False
            if x0 == x1 and y0 == y1:
                return True
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy

    def nearest_free(self, cell, max_radius=20):
        if self.is_free(cell):
            return cell

        cx, cy = cell
        for radius in range(1, max_radius + 1):
            for y in range(cy - radius, cy + radius + 1):
                for x in range(cx - radius, cx + radius + 1):
                    if abs(x - cx) != radius and abs(y - cy) != radius:
                        continue
                    if self.is_free((x, y)):
                        return (x, y)
        return None

    def plan(self, start, goal, max_iterations=8000, step_cells=5, goal_bias=0.25):
        start = self.nearest_free(start)
        goal = self.nearest_free(goal)
        if start is None or goal is None:
            return []

        nodes = [start]
        parents = [-1]
        free_y, free_x = np.where(self.grid)
        if len(free_x) == 0:
            return []

        for _ in range(max_iterations):
            if self.rng.random() < goal_bias:
                sample = goal
            else:
                idx = self.rng.randrange(len(free_x))
                sample = (int(free_x[idx]), int(free_y[idx]))

            nearest_i = min(
                range(len(nodes)),
                key=lambda i: (nodes[i][0] - sample[0]) ** 2 + (nodes[i][1] - sample[1]) ** 2,
            )
            nearest = nodes[nearest_i]
            theta = math.atan2(sample[1] - nearest[1], sample[0] - nearest[0])
            new_cell = (
                int(round(nearest[0] + step_cells * math.cos(theta))),
                int(round(nearest[1] + step_cells * math.sin(theta))),
            )

            if not self.is_free(new_cell) or not self.line_has_clearance(nearest, new_cell):
                continue

            nodes.append(new_cell)
            parents.append(nearest_i)

            if self.line_has_clearance(new_cell, goal):
                nodes.append(goal)
                parents.append(len(nodes) - 2)
                path = []
                cursor = len(nodes) - 1
                while cursor != -1:
                    path.append(nodes[cursor])
                    cursor = parents[cursor]
                path.reverse()
                return self.smooth(path)

        return []

    def smooth(self, path):
        if len(path) <= 2:
            return path

        smoothed = [path[0]]
        anchor = 0
        while anchor < len(path) - 1:
            probe = len(path) - 1
            while probe > anchor + 1:
                if self.line_has_clearance(path[anchor], path[probe]):
                    break
                probe -= 1
            smoothed.append(path[probe])
            anchor = probe
        return smoothed


class FinalProjectManager:
    def __init__(self):
        rospy.init_node("final_project_manager")

        self.map_topic = rospy.get_param("~map_topic", "/map")
        self.base_frame = rospy.get_param("~base_frame", "base_link")
        self.global_frame = rospy.get_param("~global_frame", "map")
        self.robot_radius = rospy.get_param("~robot_radius", 0.18)
        self.goal_tolerance = rospy.get_param("~goal_tolerance", 0.35)
        self.waypoint_spacing = rospy.get_param("~waypoint_spacing", 0.35)
        self.replan_distance = rospy.get_param("~replan_distance", 0.45)
        self.goal_timeout = rospy.get_param("~goal_timeout", 25.0)
        self.stuck_check_period = rospy.get_param("~stuck_check_period", 2.0)
        self.stuck_distance = rospy.get_param("~stuck_distance", 0.06)
        self.frontier_standoff = rospy.get_param("~frontier_standoff", 0.32)
        self.min_frontier_distance = rospy.get_param("~min_frontier_distance", 0.0)
        self.max_frontier_distance = rospy.get_param("~max_frontier_distance", 99.0)
        self.seed = rospy.get_param("~seed", 7)
        self.rng = random.Random(self.seed)

        self.map_msg = None
        self.current_path = []
        self.current_waypoint = 0
        self.last_goal_time = rospy.Time(0)
        self.last_pose_for_stuck = None
        self.last_time_for_stuck = None

        # Stuck-target blacklist: {target_cell: fail_count}
        self.stuck_targets = {}
        self.MAX_STUCK_RETRIES = 3         # replans before blacklisting a target
        # Recently-visited cells (for backtracking penalty)
        self.visited_cells = set()
        self.VISITED_MAX_SIZE = 2000

        self.tf_listener = tf.TransformListener()
        self.reference_pub = rospy.Publisher("/reference_pose", Float64MultiArray, queue_size=1, latch=True)
        self.path_pub = rospy.Publisher("/final_project/rrt_path", Path, queue_size=1, latch=True)
        self.frontier_pub = rospy.Publisher("/final_project/frontiers", Marker, queue_size=1)
        self.target_pub = rospy.Publisher("/final_project/target", Marker, queue_size=1)

        rospy.Subscriber(self.map_topic, OccupancyGrid, self.map_callback, queue_size=1)
        rospy.on_shutdown(self.publish_stop_goal)
        rospy.loginfo("Final project manager waiting for %s and TF.", self.map_topic)

    def map_callback(self, msg):
        self.map_msg = msg

    def robot_pose(self):
        try:
            self.tf_listener.waitForTransform(
                self.global_frame, self.base_frame, rospy.Time(0), rospy.Duration(0.3)
            )
            (trans, rot) = self.tf_listener.lookupTransform(
                self.global_frame, self.base_frame, rospy.Time(0)
            )
            yaw = tf.transformations.euler_from_quaternion(rot)[2]
            return trans[0], trans[1], yaw
        except (tf.Exception, tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException):
            return None

    def world_to_cell(self, x, y):
        info = self.map_msg.info
        cx = int((x - info.origin.position.x) / info.resolution)
        cy = int((y - info.origin.position.y) / info.resolution)
        return cx, cy

    def cell_to_world(self, cell):
        info = self.map_msg.info
        x = info.origin.position.x + (cell[0] + 0.5) * info.resolution
        y = info.origin.position.y + (cell[1] + 0.5) * info.resolution
        return x, y

    def map_arrays(self):
        data = np.array(self.map_msg.data, dtype=np.int16).reshape(
            (self.map_msg.info.height, self.map_msg.info.width)
        )
        free = data == 0
        occupied = data >= 50
        unknown = data < 0

        inflation_extra = rospy.get_param("~inflation_extra", 0.0)
        inflation = max(1, int(math.ceil((self.robot_radius + inflation_extra) / self.map_msg.info.resolution)))
        blocked = occupied

        if cv2 is not None:
            kernel_size = 2 * inflation + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            inflated = cv2.dilate(blocked.astype(np.uint8), kernel, iterations=1).astype(bool)
        else:
            inflated = blocked.copy()
            blocked_y, blocked_x = np.where(blocked)
            for dy in range(-inflation, inflation + 1):
                for dx in range(-inflation, inflation + 1):
                    if dx * dx + dy * dy > inflation * inflation:
                        continue
                    yy = blocked_y + dy
                    xx = blocked_x + dx
                    valid = (0 <= yy) & (yy < blocked.shape[0]) & (0 <= xx) & (xx < blocked.shape[1])
                    inflated[yy[valid], xx[valid]] = True

        return data, free & ~inflated, unknown

    def reachable_mask(self, traversable, start):
        width = traversable.shape[1]
        height = traversable.shape[0]
        sx, sy = start
        if not (0 <= sx < width and 0 <= sy < height) or not traversable[sy, sx]:
            nearest = OccupancyRRT(traversable, self.rng).nearest_free(start)
            if nearest is None:
                return np.zeros_like(traversable, dtype=bool)
            sx, sy = nearest

        reachable = np.zeros_like(traversable, dtype=bool)
        reachable[sy, sx] = True
        queue = deque([(sx, sy)])
        while queue:
            x, y = queue.popleft()
            # 4-connected only – matches robot's actual movement constraints
            for nx, ny in (
                (x + 1, y),
                (x - 1, y),
                (x, y + 1),
                (x, y - 1),
            ):
                if 0 <= nx < width and 0 <= ny < height and traversable[ny, nx] and not reachable[ny, nx]:
                    reachable[ny, nx] = True
                    queue.append((nx, ny))
        return reachable

    def frontier_cells(self, data, reachable=None):
        free = data == 0
        unknown = data < 0
        if reachable is not None:
            free = free & reachable
        frontier = np.zeros_like(free, dtype=bool)
        frontier[1:-1, 1:-1] = free[1:-1, 1:-1] & (
            unknown[:-2, 1:-1]
            | unknown[2:, 1:-1]
            | unknown[1:-1, :-2]
            | unknown[1:-1, 2:]
            | unknown[:-2, :-2]
            | unknown[:-2, 2:]
            | unknown[2:, :-2]
            | unknown[2:, 2:]
        )
        return list(zip(*np.where(frontier)[::-1]))

    def cluster_frontiers(self, cells):
        cells_set = set(cells)
        clusters = []
        while cells_set:
            start = cells_set.pop()
            queue = deque([start])
            cluster = [start]
            while queue:
                x, y = queue.popleft()
                for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if (nx, ny) in cells_set:
                        cells_set.remove((nx, ny))
                        queue.append((nx, ny))
                        cluster.append((nx, ny))
            if len(cluster) >= 3:
                clusters.append(cluster)
        return clusters

    def select_target(self, robot_cell, clusters):
        candidates = self.target_candidates(robot_cell, clusters)
        return candidates[0] if candidates else None

    def target_candidates(self, robot_cell, clusters, traversable=None, reachable=None, unknown=None):
        candidates = []
        rx, ry = robot_cell
        resolution = self.map_msg.info.resolution
        unknown_distance = None
        if unknown is not None and cv2 is not None:
            known_mask = (~unknown).astype(np.uint8)
            unknown_distance = cv2.distanceTransform(known_mask, cv2.DIST_L2, 5)

        for cluster in clusters:
            cx = int(round(sum(p[0] for p in cluster) / float(len(cluster))))
            cy = int(round(sum(p[1] for p in cluster) / float(len(cluster))))
            target = self.cluster_target_cell(
                cluster,
                (cx, cy),
                traversable,
                reachable=reachable,
                unknown_distance=unknown_distance,
            )
            if target is None:
                continue
            distance = math.hypot(target[0] - rx, target[1] - ry) * resolution
            if distance < self.min_frontier_distance or distance > self.max_frontier_distance:
                continue
            # Backtracking penalty: penalise targets that pass through visited cells
            visited_penalty = 0.0
            if self.visited_cells:
                visited_in_cluster = sum(1 for c in cluster if c in self.visited_cells)
                visited_penalty = 0.5 * visited_in_cluster * resolution
            score = len(cluster) * resolution - 0.35 * distance - visited_penalty
            candidates.append((score, target))

        candidates.sort(key=lambda item: item[0], reverse=True)
        return [target for _, target in candidates]

    def cluster_target_cell(self, cluster, centroid, traversable, reachable=None, unknown_distance=None):
        if traversable is None:
            return centroid

        width = traversable.shape[1]
        height = traversable.shape[0]
        standoff_cells = max(2, int(round(self.frontier_standoff / self.map_msg.info.resolution)))
        search_radius = max(standoff_cells + 2, int(round(0.85 / self.map_msg.info.resolution)))
        cluster_set = set(cluster)

        def cell_is_good(cell):
            x, y = cell
            if not (0 <= x < width and 0 <= y < height):
                return False
            if not traversable[y, x]:
                return False
            if reachable is not None and not reachable[y, x]:
                return False
            if unknown_distance is not None and unknown_distance[y, x] < standoff_cells:
                return False
            return True

        cx, cy = centroid
        best = None
        best_score = float("inf")
        for y in range(max(0, cy - search_radius), min(height, cy + search_radius + 1)):
            for x in range(max(0, cx - search_radius), min(width, cx + search_radius + 1)):
                cell = (x, y)
                if not cell_is_good(cell):
                    continue
                nearest_frontier_d2 = min((x - fx) ** 2 + (y - fy) ** 2 for fx, fy in cluster)
                nearest_frontier_d = math.sqrt(nearest_frontier_d2)
                if nearest_frontier_d > search_radius:
                    continue
                centroid_d = math.hypot(x - cx, y - cy)
                visited_penalty = 8.0 if cell in self.visited_cells else 0.0
                cluster_penalty = 4.0 if cell in cluster_set else 0.0
                score = abs(nearest_frontier_d - standoff_cells) + 0.15 * centroid_d + visited_penalty + cluster_penalty
                if score < best_score:
                    best = cell
                    best_score = score

        if best is not None:
            return best

        candidates = sorted(cluster, key=lambda cell: (cell[0] - cx) ** 2 + (cell[1] - cy) ** 2)
        for cell in candidates:
            if cell_is_good(cell):
                return cell
        return None

    def publish_frontiers(self, clusters):
        marker = Marker()
        marker.header.frame_id = self.global_frame
        marker.header.stamp = rospy.Time.now()
        marker.ns = "frontiers"
        marker.id = 0
        marker.type = Marker.POINTS
        marker.action = Marker.ADD
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.08
        marker.scale.y = 0.08
        marker.color.r = 0.1
        marker.color.g = 0.9
        marker.color.b = 1.0
        marker.color.a = 1.0

        for cluster in clusters:
            for cell in cluster[:: max(1, len(cluster) // 25)]:
                x, y = self.cell_to_world(cell)
                marker.points.append(Point(x=x, y=y, z=0.05))
        self.frontier_pub.publish(marker)

    def publish_target(self, target):
        x, y = self.cell_to_world(target)
        marker = Marker()
        marker.header.frame_id = self.global_frame
        marker.header.stamp = rospy.Time.now()
        marker.ns = "target"
        marker.id = 0
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = x
        marker.pose.position.y = y
        marker.pose.position.z = 0.08
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.25
        marker.scale.y = 0.25
        marker.scale.z = 0.25
        marker.color.r = 1.0
        marker.color.g = 0.35
        marker.color.b = 0.05
        marker.color.a = 1.0
        self.target_pub.publish(marker)

    def publish_path(self, path_cells):
        msg = Path()
        msg.header.frame_id = self.global_frame
        msg.header.stamp = rospy.Time.now()
        for cell in path_cells:
            x, y = self.cell_to_world(cell)
            pose = PoseStamped()
            pose.header = msg.header
            pose.pose.position.x = x
            pose.pose.position.y = y
            pose.pose.orientation.w = 1.0
            msg.poses.append(pose)
        self.path_pub.publish(msg)

    def publish_reference(self, x, y):
        goal = Float64MultiArray()
        # [xr, yr, thetar, mode] — nn_controller expects at least [x, y, theta]
        goal.data = [x, y, 0.0, 0.0]
        self.reference_pub.publish(goal)
        self.last_goal_time = rospy.Time.now()

    def publish_stop_goal(self):
        pose = self.robot_pose()
        if pose is not None:
            self.publish_reference(pose[0], pose[1])

    def make_plan(self, pose):
        data, traversable, unknown = self.map_arrays()
        robot_cell = self.world_to_cell(pose[0], pose[1])
        reachable = self.reachable_mask(traversable, robot_cell)
        frontiers = self.frontier_cells(data, reachable)
        clusters = self.cluster_frontiers(frontiers)
        relaxed_planning = False

        if not clusters and rospy.get_param("~allow_relaxed_frontier_fallback", True):
            raw_free = data == 0
            relaxed_reachable = self.reachable_mask(raw_free, robot_cell)
            relaxed_frontiers = self.frontier_cells(data, relaxed_reachable)
            relaxed_clusters = self.cluster_frontiers(relaxed_frontiers)
            if relaxed_clusters:
                rospy.logwarn_throttle(
                    5.0,
                    "Inflated map found no reachable frontiers; using relaxed frontier candidates with %d clusters.",
                    len(relaxed_clusters),
                )
                clusters = relaxed_clusters
                relaxed_planning = True

        self.publish_frontiers(clusters)

        if not clusters:
            unknown_count = int(np.count_nonzero(unknown))
            reachable_free_count = int(np.count_nonzero(reachable))
            if unknown_count > 0:
                rospy.logwarn_throttle(
                    5.0,
                    "No reachable frontiers found, but %d unknown cells remain. "
                    "They may be behind obstacles or outside the currently reachable component.",
                    unknown_count,
                )
            else:
                rospy.logwarn_throttle(
                    5.0,
                    "No frontiers found and no unknown cells remain in the map window. Exploration may be complete.",
                )
            rospy.loginfo_throttle(
                5.0,
                "Reachable free cells in current component: %d.",
                reachable_free_count,
            )
            return []

        targets = self.target_candidates(robot_cell, clusters, traversable, reachable=reachable, unknown=unknown)
        if not targets:
            rospy.logwarn_throttle(5.0, "No reachable frontier target passed the distance filters.")
            return []

        clearance_cells = 0 if relaxed_planning else rospy.get_param("~smooth_clearance_cells", 2)
        planner = OccupancyRRT(traversable, self.rng, clearance_cells=clearance_cells)
        for target in targets[:20]:
            # Skip blacklisted (stuck-too-many-times) targets
            if target in self.stuck_targets and self.stuck_targets[target] >= self.MAX_STUCK_RETRIES:
                rospy.loginfo("Skipping blacklisted target %s", target)
                continue
            path = planner.plan(robot_cell, target)
            if path:
                end_x, end_y = self.cell_to_world(path[-1])
                if math.hypot(end_x - pose[0], end_y - pose[1]) <= self.goal_tolerance:
                    continue
                # Reset stuck counter – new target chosen
                if target in self.stuck_targets:
                    del self.stuck_targets[target]
                self.publish_target(target)
                self.publish_path(path)
                rospy.loginfo("Planned RRT path with %d waypoints to frontier %s.", len(path), target)
                return self.downsample_waypoints(path)

        rospy.logwarn_throttle(
            5.0,
            "RRT could not connect to any of the top %d frontier targets; trying again later.",
            min(20, len(targets)),
        )
        return []

    def downsample_waypoints(self, path_cells):
        if len(path_cells) <= 1:
            return path_cells

        out = [path_cells[0]]
        max_step_cells = max(1, int(round(self.waypoint_spacing / self.map_msg.info.resolution)))
        for a, b in zip(path_cells[:-1], path_cells[1:]):
            dx = b[0] - a[0]
            dy = b[1] - a[1]
            steps = max(1, int(math.ceil(math.hypot(dx, dy) / float(max_step_cells))))
            for i in range(1, steps + 1):
                cell = (
                    int(round(a[0] + dx * i / float(steps))),
                    int(round(a[1] + dy * i / float(steps))),
                )
                if cell != out[-1]:
                    out.append(cell)
        return out

    def run(self):
        rate = rospy.Rate(5)
        while not rospy.is_shutdown() and self.map_msg is None:
            rospy.loginfo_throttle(2.0, "Waiting for occupancy grid on %s.", self.map_topic)
            rate.sleep()

        while not rospy.is_shutdown():
            pose = self.robot_pose()
            if pose is None:
                rospy.logwarn_throttle(2.0, "Waiting for TF %s -> %s.", self.global_frame, self.base_frame)
                rate.sleep()
                continue

            need_plan = not self.current_path or self.current_waypoint >= len(self.current_path)
            
            # Stuck detection
            current_time = rospy.Time.now()
            if self.last_pose_for_stuck is None:
                self.last_pose_for_stuck = pose
                self.last_time_for_stuck = current_time
            elif not need_plan:
                dt = (current_time - self.last_time_for_stuck).to_sec()
                if dt >= self.stuck_check_period:
                    dist = math.hypot(pose[0] - self.last_pose_for_stuck[0], pose[1] - self.last_pose_for_stuck[1])
                    if dist < self.stuck_distance:
                        rospy.logwarn("Manager detected robot is physically stuck! Timing out immediately.")
                        # Blacklist current target after repeated failures
                        if self.current_path and self.current_waypoint < len(self.current_path):
                            target_cell = self.current_path[-1]
                        else:
                            target_cell = None
                        if target_cell is not None:
                            self.stuck_targets[target_cell] = self.stuck_targets.get(target_cell, 0) + 1
                            rospy.logwarn("Stuck at target %s (%d/%d failures)",
                                          target_cell, self.stuck_targets[target_cell], self.MAX_STUCK_RETRIES)
                            if self.stuck_targets[target_cell] >= self.MAX_STUCK_RETRIES:
                                rospy.logerr("Blacklisting target %s after %d failures!", target_cell, self.MAX_STUCK_RETRIES)
                        need_plan = True
                    self.last_pose_for_stuck = pose
                    self.last_time_for_stuck = current_time

            if not need_plan and (rospy.Time.now() - self.last_goal_time).to_sec() > self.goal_timeout:
                rospy.logwarn("Waypoint timeout; replanning.")
                need_plan = True

            if need_plan:
                self.current_path = self.make_plan(pose)
                self.current_waypoint = 1 if len(self.current_path) > 1 else 0
                if not self.current_path:
                    rate.sleep()
                    continue
                wx, wy = self.cell_to_world(self.current_path[self.current_waypoint])
                self.publish_reference(wx, wy)
                self.last_pose_for_stuck = pose
                self.last_time_for_stuck = rospy.Time.now()

            # Track visited cells (for backtracking penalty)
            if self.map_msg is not None:
                rc = self.world_to_cell(pose[0], pose[1])
                self.visited_cells.add(rc)
                if len(self.visited_cells) > self.VISITED_MAX_SIZE:
                    self.visited_cells.clear()  # reset to avoid unbounded growth

            wx, wy = self.cell_to_world(self.current_path[self.current_waypoint])
            if math.hypot(wx - pose[0], wy - pose[1]) < self.goal_tolerance:
                self.current_waypoint += 1
                if self.current_waypoint < len(self.current_path):
                    wx, wy = self.cell_to_world(self.current_path[self.current_waypoint])
                    self.publish_reference(wx, wy)
                else:
                    rospy.loginfo("Frontier waypoint sequence complete; selecting a new target.")

            rate.sleep()


if __name__ == "__main__":
    try:
        FinalProjectManager().run()
    except rospy.ROSInterruptException:
        pass
