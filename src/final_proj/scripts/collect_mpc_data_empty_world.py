#!/usr/bin/env python3
"""
Collect supervised training tuples for the NN low-level controller.

Expected run setup:
- Gazebo launched with empty.world
- A tracking MPC publishes optimal control on /mpc_cmd_vel
- This script records synchronized features and labels to CSV

Saved columns:
x, y, theta, goal_x, goal_y, goal_theta, v_cmd, w_cmd
"""

import csv
import math
import os
import rospy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Float64MultiArray
from tf.transformations import euler_from_quaternion


class MPCDatasetCollector:
    def __init__(self):
        rospy.init_node("collect_mpc_data_empty_world", anonymous=False)

        self.output_csv = rospy.get_param(
            "~output_csv",
            "/home/ubuntu/final_Siqi_Zhang_ws/src/final_proj/models/datasets/empty_world_mpc.csv",
        )
        self.sample_hz = float(rospy.get_param("~sample_hz", 20.0))
        self.cmd_topic = rospy.get_param("~cmd_topic", "/mpc_cmd_vel")
        self.ref_topic = rospy.get_param("~ref_topic", "/reference_pose")
        self.odom_topic = rospy.get_param("~odom_topic", "/odom")

        self.pose = None
        self.goal = None
        self.cmd = None

        rospy.Subscriber(self.odom_topic, Odometry, self.odom_cb, queue_size=20)
        rospy.Subscriber(self.ref_topic, Float64MultiArray, self.ref_cb, queue_size=20)
        rospy.Subscriber(self.cmd_topic, Twist, self.cmd_cb, queue_size=50)

        os.makedirs(os.path.dirname(self.output_csv), exist_ok=True)
        self.fp = open(self.output_csv, "w", newline="")
        self.writer = csv.writer(self.fp)
        self.writer.writerow([
            "x", "y", "theta", "goal_x", "goal_y", "goal_theta", "v_cmd", "w_cmd"
        ])

        rospy.on_shutdown(self.on_shutdown)
        rospy.loginfo("[collector] Writing dataset to: %s", self.output_csv)

    def odom_cb(self, msg):
        p = msg.pose.pose.position
        o = msg.pose.pose.orientation
        _, _, yaw = euler_from_quaternion([o.x, o.y, o.z, o.w])
        self.pose = (p.x, p.y, yaw)

    def ref_cb(self, msg):
        if len(msg.data) < 3:
            return
        self.goal = (float(msg.data[0]), float(msg.data[1]), float(msg.data[2]))

    def cmd_cb(self, msg):
        self.cmd = (float(msg.linear.x), float(msg.angular.z))

    def run(self):
        rate = rospy.Rate(self.sample_hz)
        rows = 0
        while not rospy.is_shutdown():
            if self.pose is None or self.goal is None or self.cmd is None:
                rate.sleep()
                continue

            x, y, th = self.pose
            gx, gy, gth = self.goal
            v, w = self.cmd
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(th)):
                rate.sleep()
                continue

            self.writer.writerow([x, y, th, gx, gy, gth, v, w])
            rows += 1
            if rows % 200 == 0:
                rospy.loginfo("[collector] Recorded %d rows", rows)
            rate.sleep()

    def on_shutdown(self):
        try:
            self.fp.flush()
            self.fp.close()
        except Exception:
            pass


if __name__ == "__main__":
    node = MPCDatasetCollector()
    node.run()
