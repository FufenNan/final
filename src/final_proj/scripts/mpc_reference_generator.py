#!/usr/bin/env python3
"""
Reference generator for MPC data collection in empty.world.

Publishes /reference_pose as Float64MultiArray:
[x_ref, y_ref, theta_ref, mode]
"""

import math
import rospy
import numpy as np
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64MultiArray
from tf.transformations import euler_from_quaternion


class MPCReferenceGenerator:
    def __init__(self):
        rospy.init_node("mpc_reference_generator", anonymous=False)

        self.rate_hz = float(rospy.get_param("~rate_hz", 10.0))
        self.mode = rospy.get_param("~mode", "patrol")

        self.cx = float(rospy.get_param("~cx", 0.0))
        self.cy = float(rospy.get_param("~cy", 0.0))
        self.radius = float(rospy.get_param("~radius", 1.2))
        self.omega = float(rospy.get_param("~omega", 0.18))

        self.ax = float(rospy.get_param("~ax", 1.2))
        self.ay = float(rospy.get_param("~ay", 0.8))

        # Parameters for random waypoint segments (still in empty.world).
        self.xy_min = float(rospy.get_param("~xy_min", -4.0))
        self.xy_max = float(rospy.get_param("~xy_max", 4.0))
        self.segment_min_s = float(rospy.get_param("~segment_min_s", 10.0))
        self.segment_max_s = float(rospy.get_param("~segment_max_s", 18.0))
        self.goal_tol = float(rospy.get_param("~goal_tol", 0.30))
        self.min_goal_dist = float(rospy.get_param("~min_goal_dist", 1.2))
        self.max_goal_dist = float(rospy.get_param("~max_goal_dist", 4.5))
        self.rng = np.random.default_rng(int(rospy.get_param("~seed", 42)))

        self.current_segment_mode = None
        self.segment_start_time = 0.0
        self.segment_duration = 0.0
        self.segment_goal = np.array([0.0, 0.0], dtype=float)
        self.pose = None

        self.patrol_points = [
            np.array([3.5, 0.0], dtype=float),
            np.array([3.5, 3.0], dtype=float),
            np.array([0.0, 3.0], dtype=float),
            np.array([-3.5, 3.0], dtype=float),
            np.array([-3.5, 0.0], dtype=float),
            np.array([-3.5, -3.0], dtype=float),
            np.array([0.0, -3.0], dtype=float),
            np.array([3.5, -3.0], dtype=float),
            np.array([0.0, 0.0], dtype=float),
        ]
        self.patrol_index = 0

        self.pub = rospy.Publisher("/reference_pose", Float64MultiArray, queue_size=10)
        rospy.Subscriber("/odom", Odometry, self.odom_cb, queue_size=20)
        self.t0 = rospy.Time.now().to_sec()

        rospy.loginfo("[mpc_ref] started with mode=%s", self.mode)

    def odom_cb(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        _, _, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
        self.pose = np.array([p.x, p.y, yaw], dtype=float)

    def choose_far_random_goal(self):
        if self.pose is None:
            return self.rng.uniform(self.xy_min, self.xy_max, size=2)

        px, py, _ = self.pose
        best_goal = None
        best_dist = -1.0
        for _ in range(80):
            candidate = self.rng.uniform(self.xy_min, self.xy_max, size=2)
            dist = float(np.hypot(candidate[0] - px, candidate[1] - py))
            if self.min_goal_dist <= dist <= self.max_goal_dist:
                return candidate
            if dist > best_dist:
                best_goal = candidate
                best_dist = dist
        return best_goal

    def circle_ref(self, t):
        x = self.cx + self.radius * math.cos(self.omega * t)
        y = self.cy + self.radius * math.sin(self.omega * t)
        dx = -self.radius * self.omega * math.sin(self.omega * t)
        dy = self.radius * self.omega * math.cos(self.omega * t)
        th = math.atan2(dy, dx)
        return x, y, th

    def lemniscate_ref(self, t):
        w = self.omega
        x = self.cx + self.ax * math.sin(w * t)
        y = self.cy + self.ay * math.sin(w * t) * math.cos(w * t)
        dx = self.ax * w * math.cos(w * t)
        dy = self.ay * w * (math.cos(2.0 * w * t))
        th = math.atan2(dy, dx)
        return x, y, th

    def random_waypoint_ref(self, t):
        now = rospy.Time.now().to_sec()
        dist_to_goal = float("inf")
        if self.pose is not None:
            dist_to_goal = float(np.linalg.norm(self.pose[:2] - self.segment_goal))

        # Hold each waypoint until it is reached or clearly times out. This
        # creates exploration-like long segments instead of target jitter.
        if (
            now - self.segment_start_time >= self.segment_duration
            or dist_to_goal < self.goal_tol
            or np.linalg.norm(self.segment_goal) < 1e-6
        ):
            self.segment_start_time = now
            self.segment_duration = float(self.rng.uniform(self.segment_min_s, self.segment_max_s))
            self.segment_goal = self.choose_far_random_goal()

        x = float(self.segment_goal[0])
        y = float(self.segment_goal[1])
        if self.pose is not None:
            th = math.atan2(y - self.pose[1], x - self.pose[0])
        else:
            th = math.atan2(y, x)
        return x, y, th

    def patrol_ref(self, t):
        now = rospy.Time.now().to_sec()
        goal = self.patrol_points[self.patrol_index]
        if self.pose is not None:
            dist = float(np.linalg.norm(self.pose[:2] - goal))
            if dist < self.goal_tol or now - self.segment_start_time >= self.segment_duration:
                self.patrol_index = (self.patrol_index + 1) % len(self.patrol_points)
                self.segment_start_time = now
                self.segment_duration = float(self.rng.uniform(self.segment_min_s, self.segment_max_s))
                goal = self.patrol_points[self.patrol_index]

        x = float(goal[0])
        y = float(goal[1])
        if self.pose is not None:
            th = math.atan2(y - self.pose[1], x - self.pose[0])
        else:
            th = math.atan2(y, x)
        return x, y, th

    def mixed_ref(self, t):
        now = rospy.Time.now().to_sec()
        if self.current_segment_mode is None or now - self.segment_start_time >= self.segment_duration:
            self.segment_start_time = now
            self.segment_duration = float(self.rng.uniform(self.segment_min_s, self.segment_max_s))
            self.current_segment_mode = self.rng.choice(
                ["random_wp", "random_wp", "patrol", "lemniscate"]
            )
            if self.current_segment_mode == "random_wp":
                self.segment_goal = self.choose_far_random_goal()

        if self.current_segment_mode == "patrol":
            return self.patrol_ref(t)
        if self.current_segment_mode == "lemniscate":
            return self.lemniscate_ref(t)
        return self.random_waypoint_ref(t)

    def run(self):
        rate = rospy.Rate(self.rate_hz)
        while not rospy.is_shutdown():
            t = rospy.Time.now().to_sec() - self.t0
            if self.mode == "lemniscate":
                x, y, th = self.lemniscate_ref(t)
            elif self.mode == "random_wp":
                x, y, th = self.random_waypoint_ref(t)
            elif self.mode == "patrol":
                x, y, th = self.patrol_ref(t)
            elif self.mode == "mix":
                x, y, th = self.mixed_ref(t)
            else:
                x, y, th = self.circle_ref(t)

            msg = Float64MultiArray()
            msg.data = [x, y, th, 1.0]
            self.pub.publish(msg)
            rate.sleep()


if __name__ == "__main__":
    node = MPCReferenceGenerator()
    node.run()
