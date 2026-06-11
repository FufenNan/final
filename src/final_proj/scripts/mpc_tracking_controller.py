#!/usr/bin/env python3
"""
Online tracking MPC controller for dataset collection.

Subscriptions:
- /odom (nav_msgs/Odometry)
- /reference_pose (std_msgs/Float64MultiArray) [x_ref, y_ref, theta_ref, mode]

Publications:
- /mpc_cmd_vel (geometry_msgs/Twist)
- /cmd_vel (geometry_msgs/Twist, optional mirror for robot actuation)

This node uses a simple shooting-MPC style optimizer: it evaluates
candidate (v, w) controls over a finite horizon and picks the pair
with minimum predicted tracking cost.
"""

import math
import rospy
import numpy as np
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64MultiArray
from tf.transformations import euler_from_quaternion


def wrap_to_pi(a):
    return math.atan2(math.sin(a), math.cos(a))


class MPCTrackingController:
    def __init__(self):
        rospy.init_node("mpc_tracking_controller", anonymous=False)

        self.dt = float(rospy.get_param("~dt", 0.1))
        self.horizon_steps = int(rospy.get_param("~horizon_steps", 12))
        self.rate_hz = float(rospy.get_param("~rate_hz", 10.0))

        self.v_min = float(rospy.get_param("~v_min", -0.05))
        self.v_max = float(rospy.get_param("~v_max", 0.22))
        self.w_min = float(rospy.get_param("~w_min", -1.2))
        self.w_max = float(rospy.get_param("~w_max", 1.2))
        self.v_samples = int(rospy.get_param("~v_samples", 9))
        self.w_samples = int(rospy.get_param("~w_samples", 13))

        self.w_pos = float(rospy.get_param("~w_pos", 3.5))
        self.w_yaw = float(rospy.get_param("~w_yaw", 0.6))
        self.w_speed = float(rospy.get_param("~w_speed", 0.08))
        self.w_turn = float(rospy.get_param("~w_turn", 0.04))
        self.w_smooth = float(rospy.get_param("~w_smooth", 0.12))
        self.goal_tol = float(rospy.get_param("~goal_tol", 0.12))
        self.publish_to_cmd_vel = bool(rospy.get_param("~publish_to_cmd_vel", True))

        self.pose = None
        self.goal = None
        self.last_u = np.array([0.0, 0.0], dtype=float)

        self.cmd_pub = rospy.Publisher("/mpc_cmd_vel", Twist, queue_size=10)
        self.cmd_pub_robot = rospy.Publisher("/cmd_vel", Twist, queue_size=10)
        rospy.Subscriber("/odom", Odometry, self.odom_cb, queue_size=20)
        rospy.Subscriber("/reference_pose", Float64MultiArray, self.ref_cb, queue_size=20)

        rospy.loginfo("[mpc] tracking controller started")

    def odom_cb(self, msg):
        p = msg.pose.pose.position
        o = msg.pose.pose.orientation
        _, _, yaw = euler_from_quaternion([o.x, o.y, o.z, o.w])
        self.pose = np.array([p.x, p.y, yaw], dtype=float)

    def ref_cb(self, msg):
        if len(msg.data) < 3:
            return
        self.goal = np.array([float(msg.data[0]), float(msg.data[1]), float(msg.data[2])], dtype=float)

    def rollout_cost(self, state, goal, u):
        v, w = u
        x, y, th = state
        gx, gy, gth = goal

        cost = 0.0
        for _ in range(self.horizon_steps):
            x += self.dt * v * math.cos(th)
            y += self.dt * v * math.sin(th)
            th = wrap_to_pi(th + self.dt * w)

            pos_err = (x - gx) ** 2 + (y - gy) ** 2
            yaw_err = wrap_to_pi(th - gth) ** 2
            cost += self.w_pos * pos_err + self.w_yaw * yaw_err

        cost += self.w_speed * (v ** 2) + self.w_turn * (w ** 2)
        cost += self.w_smooth * ((v - self.last_u[0]) ** 2 + (w - self.last_u[1]) ** 2)
        return cost

    def solve_mpc(self):
        state = self.pose
        goal = self.goal

        v_candidates = np.linspace(self.v_min, self.v_max, self.v_samples)
        w_candidates = np.linspace(self.w_min, self.w_max, self.w_samples)

        best_u = np.array([0.0, 0.0], dtype=float)
        best_cost = float("inf")

        for v in v_candidates:
            for w in w_candidates:
                u = np.array([v, w], dtype=float)
                c = self.rollout_cost(state, goal, u)
                if c < best_cost:
                    best_cost = c
                    best_u = u

        return best_u

    def publish_cmd(self, v, w):
        msg = Twist()
        msg.linear.x = float(np.clip(v, self.v_min, self.v_max))
        msg.angular.z = float(np.clip(w, self.w_min, self.w_max))
        self.cmd_pub.publish(msg)
        if self.publish_to_cmd_vel:
            self.cmd_pub_robot.publish(msg)

    def run(self):
        rate = rospy.Rate(self.rate_hz)
        while not rospy.is_shutdown():
            if self.pose is None or self.goal is None:
                rate.sleep()
                continue

            dist = np.linalg.norm(self.pose[:2] - self.goal[:2])
            if dist < self.goal_tol:
                self.publish_cmd(0.0, 0.0)
                rate.sleep()
                continue

            u = self.solve_mpc()
            self.last_u = u
            self.publish_cmd(u[0], u[1])
            rate.sleep()


if __name__ == "__main__":
    node = MPCTrackingController()
    node.run()
