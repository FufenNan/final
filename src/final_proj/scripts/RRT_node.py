#!/usr/bin/env python3

import os
import sys
import rospy
import numpy as np
import cv2
from std_msgs.msg import Float64MultiArray
from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import PoseStamped

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from rrt import rrt_pathfinder

map_img = None
width = None
height = None
resolution = None
origin = None

trajectory_pub = None
path_pub = None
image_count = 0
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, ".."))
rrt_debug_dir = os.path.join(project_root, "logs", "rrt_debug")


def sparsify_path(path_world, min_spacing=0.18):
    if len(path_world) <= 2:
        return path_world

    sparse = [path_world[0]]
    last_x, last_y = path_world[0]
    min_sq = min_spacing * min_spacing

    for x, y in path_world[1:-1]:
        dx = x - last_x
        dy = y - last_y
        if dx * dx + dy * dy >= min_sq:
            sparse.append((x, y))
            last_x, last_y = x, y

    sparse.append(path_world[-1])
    return sparse

def occupancygrid_to_image(msg):
    global map_img, width, height, resolution, origin

    resolution = msg.info.resolution
    x_origin = msg.info.origin.position.x
    y_origin = msg.info.origin.position.y
    origin = [x_origin, y_origin]

    width = msg.info.width
    height = msg.info.height

    data = np.array(msg.data).reshape((height, width))

    img = np.full_like(data, 255, dtype=np.uint8)
    img[data == -1] = 127
    img[data == 100] = 0

    map_img = np.flipud(img)

    rospy.loginfo("Map received and converted to image format.")


def map_callback(msg):
    occupancygrid_to_image(msg)


def build_planning_map(inflation_radius):
    inflation_px = max(1, int(inflation_radius / resolution))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * inflation_px + 1, 2 * inflation_px + 1)
    )

    occupied_mask = (map_img == 0).astype(np.uint8) * 255
    inflated_occupied = cv2.dilate(occupied_mask, kernel)

    planning_map = map_img.copy()
    planning_map[inflated_occupied > 0] = 0
    return planning_map


def start_goal_callback(msg):
    global map_img, resolution, origin, trajectory_pub, path_pub

    if map_img is None:
        rospy.logwarn("Map is not ready yet.")
        return

    if len(msg.data) < 4:
        rospy.logwarn("start_goal message must contain 4 values.")
        return

    x_start_real, y_start_real, x_goal_real, y_goal_real = msg.data

    start = [x_start_real, y_start_real]
    goal = [x_goal_real, y_goal_real]

    rospy.loginfo("Start: %s", start)
    rospy.loginfo("Goal: %s", goal)

    try:
        # Inflate only known occupied cells so frontiers remain reachable.
        # Unknown cells are kept as unknown rather than being expanded into
        # surrounding free space, which would otherwise block exploration.
        inflation_radius = rospy.get_param("~inflation_radius", 0.28)
        fallback_radius = rospy.get_param("~narrow_passage_inflation_radius", 0.22)
        allow_fallback = rospy.get_param("~allow_narrow_passage_fallback", True)
        attempts = [inflation_radius]
        if allow_fallback and fallback_radius < inflation_radius:
            attempts.append(fallback_radius)

        last_error = None
        result = None
        used_radius = inflation_radius
        for attempt_radius in attempts:
            planning_map = build_planning_map(attempt_radius)
            try:
                candidate = rrt_pathfinder(start, goal, planning_map, resolution, origin)
            except Exception as exc:
                last_error = exc
                rospy.logwarn(
                    "RRT attempt failed with inflation %.2fm: %s",
                    attempt_radius,
                    str(exc),
                )
                continue

            _, _, _, _, reached_goal = candidate
            result = candidate
            used_radius = attempt_radius
            if reached_goal or attempt_radius == attempts[-1]:
                break
            rospy.logwarn(
                "RRT only found a partial path with inflation %.2fm; retrying narrow-passage inflation %.2fm.",
                attempt_radius,
                attempts[-1],
            )

        if result is None:
            raise last_error if last_error is not None else RuntimeError("RRT failed")

        start_px, goal_px, path_px, path_world, reached_goal = result
        rospy.loginfo("RRT used obstacle inflation radius %.2fm", used_radius)

        rospy.loginfo("Start px: %s", str(start_px))
        rospy.loginfo("Goal px: %s", str(goal_px))
        rospy.loginfo("Path length (px): %d", len(path_px))
        if not reached_goal:
            rospy.logwarn("RRT returned a partial path toward the frontier; manager will replan after advancing.")
        save_trajectory_image(map_img, path_px, start_px, goal_px)

        waypoint_spacing = rospy.get_param("~waypoint_spacing", 0.18)
        path_world = sparsify_path(path_world, min_spacing=waypoint_spacing)

        trajectory_msg = Float64MultiArray()
        trajectory_msg.data = []

        for (x_w, y_w) in path_world:
            trajectory_msg.data.extend([x_w, y_w])

        trajectory_pub.publish(trajectory_msg)
        publish_path(path_world)
        rospy.loginfo("World trajectory (world coords) published on /trajectory")

        for i in range(0, len(trajectory_msg.data), 2):
            rospy.loginfo(
                "wp %d: (%.3f, %.3f)",
                i // 2,
                trajectory_msg.data[i],
                trajectory_msg.data[i + 1],
            )
    except Exception as e:
        rospy.logerr("RRT failed: %s", str(e))


def publish_path(path_world):
    if path_pub is None:
        return

    path_msg = Path()
    path_msg.header.frame_id = "map"
    path_msg.header.stamp = rospy.Time.now()

    for x_w, y_w in path_world:
        pose = PoseStamped()
        pose.header = path_msg.header
        pose.pose.position.x = x_w
        pose.pose.position.y = y_w
        pose.pose.orientation.w = 1.0
        path_msg.poses.append(pose)

    path_pub.publish(path_msg)

def save_trajectory_image(map_img, path_px, start_px, goal_px):
    global image_count

    image_count += 1
    img_color = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)

    if len(path_px) >= 2:
        for i in range(len(path_px) - 1):
            pt1 = (int(path_px[i][0]), int(path_px[i][1]))
            pt2 = (int(path_px[i + 1][0]), int(path_px[i + 1][1]))
            cv2.line(img_color, pt1, pt2, (0, 0, 255), 2)
    for (x, y) in path_px:
        cv2.circle(img_color, (int(x), int(y)), 2, (0, 255, 255), -1)

    cv2.circle(img_color, (int(start_px[0]), int(start_px[1])), 5, (0, 255, 0), -1)

    cv2.circle(img_color, (int(goal_px[0]), int(goal_px[1])), 5, (255, 0, 0), -1)

    cv2.putText(img_color, "Start", (int(start_px[0]) + 5, int(start_px[1]) - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.putText(img_color, "Goal", (int(goal_px[0]) + 5, int(goal_px[1]) - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

    os.makedirs(rrt_debug_dir, exist_ok=True)
    filename = os.path.join(rrt_debug_dir, "traj_{}.png".format(image_count))
    cv2.imwrite(filename, img_color)

    rospy.loginfo("Trajectory image saved: %s", filename)


def main():
    global trajectory_pub, path_pub

    rospy.init_node("RRT_node", anonymous=False)

    map_topic = rospy.get_param("~map_topic", "/map_filtered")
    rospy.Subscriber(map_topic, OccupancyGrid, map_callback)
    rospy.Subscriber("/start_goal", Float64MultiArray, start_goal_callback)

    trajectory_pub = rospy.Publisher("/trajectory", Float64MultiArray, queue_size=10)
    path_pub = rospy.Publisher("/rrt_path", Path, queue_size=10)

    rospy.loginfo("RRT_node started. Listening for occupancy grid on %s", map_topic)
    rospy.spin()


if __name__ == "__main__":
    main()
