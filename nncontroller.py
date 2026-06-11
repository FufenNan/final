#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NN Controller Node for Lab 8: Imitation Learning
Loads trained neural network weights and controls the robot to follow reference poses.

Subscribes:
  - /gazebo/model_states: Current robot pose (x, y, theta)
  - /reference_pose: Reference target pose (x_r, y_r)

Publishes:
  - /cmd_vel: Linear and angular velocities
"""

import rospy
import numpy as np
from geometry_msgs.msg import Twist
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import LaserScan
import tf
from tf.transformations import euler_from_quaternion


class ReLU_Network:
    """
    Implements a feedforward neural network with ReLU activation.
    Architecture: 3 -> 128 -> 128 -> 128 -> 128 -> 128 -> 128 -> 128 -> 128 -> 2
    """

    def __init__(self, weight_file):
        # Load weights from npy file
        data = np.load(weight_file, allow_pickle=True)
        weights_dict = data.item()

        # Store layer parameters
        self.layers = 9  # 8 hidden + 1 output
        self.weights = []
        self.biases = []

        for i in range(self.layers):
            w = weights_dict[f'layer_{i}_weights']
            b = weights_dict[f'layer_{i}_biases']
            self.weights.append(w)
            self.biases.append(b)

    def relu(self, x):
        """ReLU activation function"""
        return np.maximum(0, x)

    def forward(self, x):
        """Forward propagation through the network"""
        assert len(x) == 3, f"Expected 3 inputs, got {len(x)}"

        out = np.array(x, dtype=np.float64)

        # Pass through 8 hidden layers with ReLU
        for i in range(self.layers - 1):
            out = np.dot(out, self.weights[i]) + self.biases[i]
            out = self.relu(out)

        # Output layer (no activation - regression)
        out = np.dot(out, self.weights[-1]) + self.biases[-1]

        return out


class NNController:
    """ROS node that uses a trained neural network to control the robot"""

    def __init__(self):
        rospy.init_node('nncontroller', anonymous=True)

        self.use_nn = rospy.get_param('~use_nn', False)

        # Get weight file path from parameter server or use default
        weight_file = rospy.get_param('~weight_file',
            '/home/ubuntu/lab1_Baichen_Zhou_ws/src/nn_turtlebot/scripts/trained_model_weights.npz.npy')

        self.nn = None
        if self.use_nn:
            rospy.loginfo(f"Loading neural network weights from: {weight_file}")
            self.nn = ReLU_Network(weight_file)
            rospy.loginfo("Neural network loaded successfully")
        else:
            rospy.loginfo("Using stable go-to-goal controller. Set _use_nn:=true to use the neural network.")

        # Control parameters
        self.Ts = 0.033  # Sampling time
        self.v_max = rospy.get_param('~v_max', 0.22)
        self.w_max = rospy.get_param('~w_max', 1.8)
        self.goal_tolerance = rospy.get_param('~goal_tolerance', 0.3)
        self.slow_down_radius = rospy.get_param('~slow_down_radius', 0.8)
        self.k_v = rospy.get_param('~k_v', 0.5)
        self.k_w = rospy.get_param('~k_w', 2.5)
        self.turn_in_place_error = rospy.get_param('~turn_in_place_error', 0.5)
        self.max_goal_time = rospy.get_param('~max_goal_time', 30.0)
        self.pose_source = rospy.get_param('~pose_source', 'gazebo')
        self.global_frame = rospy.get_param('~global_frame', 'map')
        self.base_frame = rospy.get_param('~base_frame', 'base_footprint')
        self.scan_topic = rospy.get_param('~scan_topic', '/scan')
        self.front_stop_distance = rospy.get_param('~front_stop_distance', 0.22)
        self.front_slow_distance = rospy.get_param('~front_slow_distance', 0.38)
        self.rear_stop_distance = rospy.get_param('~rear_stop_distance', 0.20)
        self.rear_slow_distance = rospy.get_param('~rear_slow_distance', 0.34)
        self.front_sector_width = rospy.get_param('~front_sector_width', 0.55)
        self.rear_sector_width = rospy.get_param('~rear_sector_width', 1.15)
        self.side_sector_width = rospy.get_param('~side_sector_width', 0.75)
        self.angular_stop_distance = rospy.get_param('~angular_stop_distance', 0.16)
        self.angular_slow_distance = rospy.get_param('~angular_slow_distance', 0.30)
        self.min_approach_speed = rospy.get_param('~min_approach_speed', 0.055)
        self.stuck_check_period = rospy.get_param('~stuck_check_period', 1.2)
        self.stuck_linear_distance = rospy.get_param('~stuck_linear_distance', 0.018)
        self.stuck_yaw_delta = rospy.get_param('~stuck_yaw_delta', 0.06)
        self.stuck_linear_cmd = rospy.get_param('~stuck_linear_cmd', 0.03)
        self.stuck_angular_cmd = rospy.get_param('~stuck_angular_cmd', 0.25)
        self.recovery_forward_speed = rospy.get_param('~recovery_forward_speed', 0.10)
        self.recovery_forward_duration = rospy.get_param('~recovery_forward_duration', 0.9)
        self.recovery_back_speed = rospy.get_param('~recovery_back_speed', 0.10)
        self.recovery_turn_speed = rospy.get_param('~recovery_turn_speed', 0.70)
        self.reference_frame = self.global_frame
        self.tf_listener = None
        if self.pose_source in ('tf', 'auto'):
            self.tf_listener = tf.TransformListener()

        # State variables
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_theta = 0.0
        self.pose_received = False
        self.goal_x = 0.0
        self.goal_y = 0.0
        self.has_goal = False
        self.goal_reached = False
        self.goal_start_time = None
        self.last_pose = None
        self.last_pose_time = None
        self.is_recovering = False
        self.recovery_phase = None
        self.recovery_end_time = None
        self.recovery_turn_direction = 1.0
        self.scan = None

        # Publisher for velocity commands
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        rospy.on_shutdown(self.stop_robot)

        # Subscribers
        rospy.Subscriber('/gazebo/model_states', ModelStates, self.model_states_callback)
        rospy.Subscriber('/reference_pose', PoseStamped, self.reference_pose_callback)
        rospy.Subscriber(self.scan_topic, LaserScan, self.scan_callback, queue_size=1)

        rospy.loginfo("NN Controller initialized. Waiting for data...")

    def scan_callback(self, msg):
        self.scan = msg

    def model_states_callback(self, msg):
        """Callback for /gazebo/model_states topic"""
        if self.pose_source == 'tf':
            return

        # Find the turtlebot in the model states
        robot_name = rospy.get_param('~robot_name', 'turtlebot3_waffle_pi')

        for i, name in enumerate(msg.name):
            if name == robot_name:
                pose = msg.pose[i]
                self.robot_x = pose.position.x
                self.robot_y = pose.position.y

                # Convert quaternion to yaw
                quaternion = [
                    pose.orientation.x,
                    pose.orientation.y,
                    pose.orientation.z,
                    pose.orientation.w
                ]
                _, _, self.robot_theta = euler_from_quaternion(quaternion)
                self.pose_received = True
                return

        rospy.logwarn_throttle(
            5.0,
            f"Robot model '{robot_name}' not found in /gazebo/model_states. "
            f"Available models: {', '.join(msg.name)}"
        )

    def reference_pose_callback(self, msg):
        """Callback for /reference_pose topic"""
        self.goal_x = msg.pose.position.x
        self.goal_y = msg.pose.position.y
        self.reference_frame = msg.header.frame_id or self.global_frame
        self.has_goal = True
        self.goal_reached = False
        self.goal_start_time = rospy.Time.now()
        self.last_pose = None
        self.last_pose_time = None
        self.is_recovering = False
        rospy.loginfo(
            f"New goal received in {self.reference_frame}: "
            f"({self.goal_x:.3f}, {self.goal_y:.3f})"
        )

    def update_pose_from_tf(self):
        """Update robot pose in the same frame as the current reference pose."""
        if self.tf_listener is None:
            return False

        target_frame = self.reference_frame or self.global_frame
        try:
            self.tf_listener.waitForTransform(
                target_frame, self.base_frame, rospy.Time(0), rospy.Duration(0.1)
            )
            trans, rot = self.tf_listener.lookupTransform(
                target_frame, self.base_frame, rospy.Time(0)
            )
            self.robot_x = trans[0]
            self.robot_y = trans[1]
            _, _, self.robot_theta = euler_from_quaternion(rot)
            self.pose_received = True
            return True
        except (tf.Exception, tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException):
            if self.pose_source == 'tf':
                self.pose_received = False
            rospy.logwarn_throttle(
                2.0,
                f"Waiting for TF {target_frame} -> {self.base_frame}"
            )
            return False

    def compute_control(self):
        """Compute control input using the neural network"""
        # Compute relative error (dx, dy, dtheta)
        dx = self.goal_x - self.robot_x
        dy = self.goal_y - self.robot_y

        # Transform to robot frame
        dx_robot = dx * np.cos(self.robot_theta) + dy * np.sin(self.robot_theta)
        dy_robot = -dx * np.sin(self.robot_theta) + dy * np.cos(self.robot_theta)

        # Compute heading error
        desired_theta = np.arctan2(dy, dx)
        dtheta = desired_theta - self.robot_theta
        dtheta = np.arctan2(np.sin(dtheta), np.cos(dtheta))  # Wrap to [-pi, pi]

        # State vector for neural network
        state = np.array([dx_robot, dy_robot, dtheta])

        distance = np.sqrt(dx ** 2 + dy ** 2)

        if self.use_nn:
            # Use the network only when explicitly requested. The current Lab 8
            # weights were trained for a fixed reference trajectory, not arbitrary
            # point goals, so the analytic controller is the safer default.
            action = self.nn.forward(state)
            v = action[0]
            w = action[1]
        else:
            v = self.k_v * distance
            w = self.k_w * dtheta

            # Remove abrupt stop, use smooth scaling based on heading error
            v *= max(np.cos(dtheta), 0.0)

        # Slow down near the goal so the robot does not overshoot the stop band.
        if distance < self.slow_down_radius:
            scale = max(distance / self.slow_down_radius, 0.0)
            v *= scale
            w *= scale

        v = np.clip(v, -self.v_max, self.v_max)
        w = np.clip(w, -self.w_max, self.w_max)

        if (
            distance > self.goal_tolerance
            and abs(dtheta) < self.turn_in_place_error
            and 0.0 <= v < self.min_approach_speed
        ):
            v = min(self.min_approach_speed, self.v_max)

        rospy.loginfo_throttle(
            1.0,
            f"pose=({self.robot_x:.2f}, {self.robot_y:.2f}, {self.robot_theta:.2f}) "
            f"goal=({self.goal_x:.2f}, {self.goal_y:.2f}) "
            f"dist={distance:.2f} dtheta={dtheta:.2f} cmd=(v={v:.2f}, w={w:.2f})"
        )

        return v, w

    def sector_min(self, center_angle, half_width):
        """Return the nearest valid laser point in a robot-frame angular sector."""
        if self.scan is None:
            return float('inf')

        best = float('inf')
        angle = self.scan.angle_min
        for reading in self.scan.ranges:
            valid = np.isfinite(reading)
            valid = valid and reading >= self.scan.range_min
            valid = valid and reading <= self.scan.range_max
            if valid:
                delta = np.arctan2(np.sin(angle - center_angle), np.cos(angle - center_angle))
                if abs(delta) <= half_width:
                    best = min(best, reading)
            angle += self.scan.angle_increment
        return best

    def choose_recovery_turn_direction(self):
        left_clearance = self.sector_min(np.pi / 2.0, 0.9)
        right_clearance = self.sector_min(-np.pi / 2.0, 0.9)
        return 1.0 if left_clearance >= right_clearance else -1.0

    def local_clearances(self):
        return {
            'front': self.sector_min(0.0, self.front_sector_width),
            'rear': self.sector_min(np.pi, self.rear_sector_width),
            'left': self.sector_min(np.pi / 2.0, self.side_sector_width),
            'right': self.sector_min(-np.pi / 2.0, self.side_sector_width),
        }

    def start_recovery(self):
        self.is_recovering = True
        self.recovery_turn_direction = self.choose_recovery_turn_direction()

        clearances = self.local_clearances()
        front_clear = clearances['front'] > self.front_stop_distance + 0.08
        rear_clear = clearances['rear'] > self.rear_stop_distance + 0.05
        side_clearance = min(clearances['left'], clearances['right'])
        side_or_rear_tight = (
            side_clearance <= self.angular_slow_distance
            or clearances['rear'] <= self.rear_slow_distance
        )

        if front_clear and side_or_rear_tight:
            self.recovery_phase = 'forward_escape'
            self.recovery_end_time = rospy.Time.now() + rospy.Duration(self.recovery_forward_duration)
            rospy.logwarn(
                "Recovery selected forward escape "
                f"(front={clearances['front']:.2f}, rear={clearances['rear']:.2f}, "
                f"left={clearances['left']:.2f}, right={clearances['right']:.2f})."
            )
        elif rear_clear:
            self.recovery_phase = 'backup'
            self.recovery_end_time = rospy.Time.now() + rospy.Duration(0.8)
        else:
            self.recovery_phase = 'turn'
            self.recovery_end_time = rospy.Time.now() + rospy.Duration(1.2)

    def apply_obstacle_guard(self, v, w):
        front_distance = self.sector_min(0.0, self.front_sector_width)
        rear_distance = self.sector_min(np.pi, self.rear_sector_width)
        left_distance = self.sector_min(np.pi / 2.0, self.side_sector_width)
        right_distance = self.sector_min(-np.pi / 2.0, self.side_sector_width)
        side_distance = min(left_distance, right_distance)
        front_blocked = False
        rear_blocked = False
        rotation_blocked = False

        if v > 0.0:
            if front_distance <= self.front_stop_distance:
                v = 0.0
                front_blocked = True
            elif front_distance < self.front_slow_distance:
                span = max(self.front_slow_distance - self.front_stop_distance, 1e-3)
                v *= max(0.15, (front_distance - self.front_stop_distance) / span)

        if v < 0.0:
            if rear_distance <= self.rear_stop_distance:
                v = 0.0
                rear_blocked = True
            elif rear_distance < self.rear_slow_distance:
                span = max(self.rear_slow_distance - self.rear_stop_distance, 1e-3)
                v *= max(0.15, (rear_distance - self.rear_stop_distance) / span)

        if abs(w) > 0.0:
            if side_distance <= self.angular_stop_distance:
                w = 0.0
                rotation_blocked = True
            elif side_distance < self.angular_slow_distance:
                span = max(self.angular_slow_distance - self.angular_stop_distance, 1e-3)
                w *= max(0.2, (side_distance - self.angular_stop_distance) / span)

        if front_blocked or rear_blocked or rotation_blocked:
            rospy.logwarn_throttle(
                1.0,
                f"Laser safety stop: front={front_distance:.2f} rear={rear_distance:.2f} "
                f"left={left_distance:.2f} right={right_distance:.2f}"
            )

        return v, w, front_blocked, rear_blocked, rotation_blocked

    def publish_recovery_command(self):
        now = rospy.Time.now()

        if self.recovery_phase == 'forward_escape':
            if now >= self.recovery_end_time:
                self.is_recovering = False
                self.recovery_phase = None
                self.last_pose = None
                self.last_pose_time = None
                self.goal_start_time = now
                rospy.logwarn("Forward escape complete. Resuming current goal.")
                self.stop_robot()
                return

            front_distance = self.sector_min(0.0, self.front_sector_width)
            if front_distance <= self.front_stop_distance:
                self.recovery_phase = 'turn'
                self.recovery_end_time = now + rospy.Duration(1.0)
                self.stop_robot()
                return

            cmd = Twist()
            cmd.linear.x = self.recovery_forward_speed
            cmd.angular.z = 0.0
            cmd.linear.x, cmd.angular.z, _, _, _ = self.apply_obstacle_guard(
                cmd.linear.x, cmd.angular.z
            )
            self.cmd_vel_pub.publish(cmd)
            return

        if self.recovery_phase == 'backup':
            rear_distance = self.sector_min(np.pi, self.rear_sector_width)
            if rear_distance <= self.rear_stop_distance or now >= self.recovery_end_time:
                self.recovery_phase = 'turn'
                self.recovery_end_time = now + rospy.Duration(1.2)
                self.stop_robot()
                return

            cmd = Twist()
            cmd.linear.x = -self.recovery_back_speed
            cmd.angular.z = 0.35 * self.recovery_turn_direction
            cmd.linear.x, cmd.angular.z, _, _, _ = self.apply_obstacle_guard(
                cmd.linear.x, cmd.angular.z
            )
            self.cmd_vel_pub.publish(cmd)
            return

        if self.recovery_phase == 'turn' and now < self.recovery_end_time:
            cmd = Twist()
            cmd.angular.z = self.recovery_turn_speed * self.recovery_turn_direction
            cmd.linear.x, cmd.angular.z, _, _, _ = self.apply_obstacle_guard(
                cmd.linear.x, cmd.angular.z
            )
            self.cmd_vel_pub.publish(cmd)
            return

        self.is_recovering = False
        self.recovery_phase = None
        self.goal_reached = True
        rospy.logwarn("Recovery complete. Timing out goal immediately to force replan.")
        self.stop_robot()

    def stop_robot(self):
        """Publish zero velocity commands immediately."""
        self.cmd_vel_pub.publish(Twist())

    def check_goal_reached(self):
        """Check if the robot has reached the goal"""
        distance = np.sqrt(
            (self.goal_x - self.robot_x) ** 2 +
            (self.goal_y - self.robot_y) ** 2
        )
        return distance < self.goal_tolerance

    def run(self):
        """Main control loop"""
        rate = rospy.Rate(30)  # 30 Hz control rate

        while not rospy.is_shutdown():
            if self.pose_source in ('tf', 'auto'):
                self.update_pose_from_tf()

            if not self.has_goal:
                self.stop_robot()
                rate.sleep()
                continue

            if not self.pose_received:
                self.stop_robot()
                rate.sleep()
                continue

            if self.is_recovering:
                self.publish_recovery_command()
                rate.sleep()
                continue

            # Check if goal is reached FIRST
            if self.goal_reached:
                # Keep publishing zero velocity to ensure robot stays stopped
                self.stop_robot()
                rate.sleep()
                continue

            if self.check_goal_reached():
                self.goal_reached = True
                rospy.loginfo("Goal reached! Stopping robot.")
                self.stop_robot()
                rate.sleep()
                continue

            if self.goal_start_time is not None:
                elapsed = (rospy.Time.now() - self.goal_start_time).to_sec()
                if elapsed > self.max_goal_time:
                    self.goal_reached = True
                    rospy.logwarn("Goal timeout reached. Stopping robot.")
                    self.stop_robot()
                    rate.sleep()
                    continue

            # Compute control input
            v, w = self.compute_control()
            v, w, front_blocked, _, rotation_blocked = self.apply_obstacle_guard(v, w)

            # Stuck detection
            current_time = rospy.Time.now()
            if self.last_pose is None:
                self.last_pose = (self.robot_x, self.robot_y, self.robot_theta)
                self.last_pose_time = current_time
            else:
                dt = (current_time - self.last_pose_time).to_sec()
                if dt >= self.stuck_check_period:
                    import math
                    dist = math.hypot(self.robot_x - self.last_pose[0], self.robot_y - self.last_pose[1])
                    yaw_delta = abs(math.atan2(
                        math.sin(self.robot_theta - self.last_pose[2]),
                        math.cos(self.robot_theta - self.last_pose[2])
                    ))
                    linear_stuck = abs(v) > self.stuck_linear_cmd and dist < self.stuck_linear_distance
                    angular_stuck = abs(w) > self.stuck_angular_cmd and yaw_delta < self.stuck_yaw_delta
                    # Physical contacts below the lidar plane can stop the base even when /scan still looks clear.
                    if linear_stuck or angular_stuck:
                        rospy.logwarn("Robot is stuck! Initiating backup recovery.")
                        self.start_recovery()
                        self.last_pose = None
                        continue
                    if front_blocked and dist < 0.02:
                        rospy.logwarn("Forward path blocked. Rotating out and requesting replan.")
                        self.start_recovery()
                        self.last_pose = None
                        continue
                    if rotation_blocked and yaw_delta < self.stuck_yaw_delta:
                        rospy.logwarn("Rotation is blocked. Requesting recovery.")
                        self.start_recovery()
                        self.last_pose = None
                        continue
                    # Reset tracker
                    self.last_pose = (self.robot_x, self.robot_y, self.robot_theta)
                    self.last_pose_time = current_time

            # Publish velocity command
            cmd = Twist()
            cmd.linear.x = v
            cmd.angular.z = w
            self.cmd_vel_pub.publish(cmd)

            rate.sleep()


if __name__ == '__main__':
    try:
        controller = NNController()
        controller.run()
    except rospy.ROSInterruptException:
        pass
