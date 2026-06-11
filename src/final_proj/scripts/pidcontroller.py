#!/usr/bin/env python3

import math
import rospy
import tf2_ros
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float64MultiArray
from tf.transformations import euler_from_quaternion


def wrap_to_pi(angle):
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle


def clamp(value, low, high):
    return max(low, min(high, value))


class PIDControllerNode:
    def __init__(self):
        rospy.init_node('pidcontroller')

        self.cmd_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)
        self.odom_sub = rospy.Subscriber('/odom', Odometry, self.odom_callback)
        self.ref_sub = rospy.Subscriber('/reference_pose', Float64MultiArray, self.reference_callback)
        self.scan_sub = rospy.Subscriber('/scan', LaserScan, self.scan_callback)

        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0
        self.odom_ready = False

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        self.tf_ready = False

        self.goal_x = 0.0
        self.goal_y = 0.0
        self.goal_theta = 0.0
        self.mode = 0
        self.goal_active = False

        self.state = "IDLE"

        self.prev_time = rospy.Time.now()

        self.lin_integral = 0.0
        self.lin_prev_error = 0.0

        self.ang_integral = 0.0
        self.ang_prev_error = 0.0

        self.final_ang_integral = 0.0
        self.final_ang_prev_error = 0.0

        self.kp_lin = rospy.get_param('~kp_lin', 0.8)
        self.ki_lin = rospy.get_param('~ki_lin', 0.0)
        self.kd_lin = rospy.get_param('~kd_lin', 0.08)

        self.kp_ang = rospy.get_param('~kp_ang', 2.5)
        self.ki_ang = rospy.get_param('~ki_ang', 0.0)
        self.kd_ang = rospy.get_param('~kd_ang', 0.2)

        self.kp_final = rospy.get_param('~kp_final', 2.8)
        self.ki_final = rospy.get_param('~ki_final', 0.0)
        self.kd_final = rospy.get_param('~kd_final', 0.15)

        self.max_linear = rospy.get_param('~max_linear', 0.22)
        self.max_angular = rospy.get_param('~max_angular', 1.8)

        self.heading_tolerance = rospy.get_param('~heading_tolerance', 0.08)
        self.position_tolerance = rospy.get_param('~position_tolerance', 0.05)
        self.final_angle_tolerance = rospy.get_param('~final_angle_tolerance', 0.05)

        self.integral_limit_lin = rospy.get_param('~integral_limit_lin', 1.0)
        self.integral_limit_ang = rospy.get_param('~integral_limit_ang', 1.0)

        self.control_rate = rospy.Rate(20)

        self.scan_ready = False
        self.front_min = float('inf')
        self.front_left_min = float('inf')
        self.front_right_min = float('inf')
        self.left_min = float('inf')
        self.right_min = float('inf')

        self.safety_stop_dist = rospy.get_param('~safety_stop_dist', 0.30)
        self.safety_side_stop_dist = rospy.get_param('~safety_side_stop_dist', 0.22)
        self.safety_slow_dist = rospy.get_param('~safety_slow_dist', 0.55)
        self.safety_escape_turn = rospy.get_param('~safety_escape_turn', 1.2)
        self.safety_reverse_speed = rospy.get_param('~safety_reverse_speed', -0.08)
        self.safety_escape_duration = rospy.get_param('~safety_escape_duration', 0.8)
        self.safety_turn_speed_ref = rospy.get_param('~safety_turn_speed_ref', 1.2)
        self.safety_doorway_side_dist = rospy.get_param('~safety_doorway_side_dist', 0.35)

        # Runtime-tuned defaults: avoid false reverse in open space/doorways.
        self.safety_stop_dist = 0.22
        self.safety_side_stop_dist = 0.16
        self.safety_slow_dist = 0.40
        self.safety_escape_duration = 0.45
        self.safety_doorway_side_dist = 0.25

        self.escape_until = 0.0
        self.escape_turn_dir = 1.0

    def robust_min(self, values):
        vals = sorted(values)
        if not vals:
            return float('inf')
        # Use a low percentile instead of strict min to suppress occasional spikes.
        idx = max(0, int(0.15 * (len(vals) - 1)))
        return vals[idx]

    def scan_callback(self, msg):
        ranges = msg.ranges
        n = len(ranges)
        if n == 0:
            return

        front_vals = []
        front_left_vals = []
        front_right_vals = []
        left_vals = []
        right_vals = []

        for i, r in enumerate(ranges):
            if not math.isfinite(r) or r <= msg.range_min or r >= msg.range_max:
                continue

            angle = msg.angle_min + i * msg.angle_increment
            angle = math.atan2(math.sin(angle), math.cos(angle))
            deg = math.degrees(angle)

            if abs(deg) <= 20.0:
                front_vals.append(r)
            elif 20.0 < deg <= 75.0:
                front_left_vals.append(r)
            elif -75.0 <= deg < -20.0:
                front_right_vals.append(r)
            elif 75.0 < deg <= 120.0:
                left_vals.append(r)
            elif -120.0 <= deg < -75.0:
                right_vals.append(r)

        self.front_min = self.robust_min(front_vals)
        self.front_left_min = self.robust_min(front_left_vals)
        self.front_right_min = self.robust_min(front_right_vals)
        self.left_min = self.robust_min(left_vals)
        self.right_min = self.robust_min(right_vals)
        self.scan_ready = True

    def apply_safety_filter(self, linear_cmd, angular_cmd):
        if not self.scan_ready:
            return linear_cmd, angular_cmd

        now = rospy.Time.now().to_sec()

        # Keep escape behavior active briefly so the robot actually clears the obstacle
        # instead of flipping between forward and reverse every cycle.
        if now < self.escape_until:
            return self.safety_reverse_speed, self.escape_turn_dir * self.safety_escape_turn

        hard_front = self.front_min < self.safety_stop_dist

        # Reverse only for imminent frontal collision while trying to move forward.
        if hard_front and linear_cmd > 0.03:
            self.escape_turn_dir = -1.0 if self.front_left_min < self.front_right_min else 1.0
            self.escape_until = now + self.safety_escape_duration
            return self.safety_reverse_speed, self.escape_turn_dir * self.safety_escape_turn

        if self.front_min < self.safety_slow_dist and linear_cmd > 0.0:
            # Progressively reduce forward speed as obstacle gets closer.
            ratio = (self.front_min - self.safety_stop_dist) / max(1e-6, (self.safety_slow_dist - self.safety_stop_dist))
            ratio = clamp(ratio, 0.0, 1.0)
            linear_cmd = min(linear_cmd, 0.04 + 0.16 * ratio)

            # Add a small turning bias away from the closer side in tight spaces.
            if self.front_left_min < self.front_right_min:
                angular_cmd = min(angular_cmd, -0.7)
            elif self.front_right_min < self.front_left_min:
                angular_cmd = max(angular_cmd, 0.7)

        if linear_cmd > 0.0:
            # Reduce forward motion when turning hard to avoid scraping/ramming door frames.
            turn_ratio = clamp(abs(angular_cmd) / max(1e-6, self.safety_turn_speed_ref), 0.0, 1.0)
            linear_cmd *= (1.0 - 0.75 * turn_ratio)

            # In narrow doorway-like situations, keep forward velocity conservative.
            side_tight = min(self.front_left_min, self.front_right_min)
            if side_tight < self.safety_doorway_side_dist and self.front_min < (self.safety_slow_dist - 0.03):
                linear_cmd = min(linear_cmd, 0.12)

        return linear_cmd, angular_cmd

    def reset_pid(self):
        self.lin_integral = 0.0
        self.lin_prev_error = 0.0
        self.ang_integral = 0.0
        self.ang_prev_error = 0.0
        self.final_ang_integral = 0.0
        self.final_ang_prev_error = 0.0
        self.prev_time = rospy.Time.now()

    def odom_callback(self, msg):
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y

        q = msg.pose.pose.orientation
        quaternion = [q.x, q.y, q.z, q.w]
        (_, _, yaw) = euler_from_quaternion(quaternion)
        self.theta = yaw
        self.odom_ready = True

    def update_pose_from_tf(self):
        try:
            t = self.tf_buffer.lookup_transform("map", "base_footprint", rospy.Time(0), rospy.Duration(0.10))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            return False

        self.x = t.transform.translation.x
        self.y = t.transform.translation.y

        q = t.transform.rotation
        (_, _, yaw) = euler_from_quaternion([q.x, q.y, q.z, q.w])
        self.theta = yaw
        self.tf_ready = True
        return True

    def reference_callback(self, msg):
        if len(msg.data) < 4:
            rospy.logwarn("/reference_pose needs [x, y, theta, mode]")
            return

        new_x = float(msg.data[0])
        new_y = float(msg.data[1])
        new_theta = wrap_to_pi(float(msg.data[2]))
        new_mode = int(msg.data[3])

        # Only reset state machine when the goal genuinely changes.
        # Motion Planner republishes the same waypoint at 10 Hz while
        # waiting for arrival; resetting on every message would interrupt
        # the TURN_TO_GOAL -> GO_STRAIGHT -> TURN_TO_FINAL sequence and
        # prevent the robot from ever moving.
        GOAL_TOL = 0.05  # metres
        same_goal = (
            self.goal_active
            and abs(new_x - self.goal_x) < GOAL_TOL
            and abs(new_y - self.goal_y) < GOAL_TOL
            and new_mode == self.mode
        )

        self.goal_x = new_x
        self.goal_y = new_y
        self.goal_theta = new_theta
        self.mode = new_mode

        if not same_goal:
            self.goal_active = True
            self.reset_pid()
            if self.mode == 0:
                self.state = "TURN_TO_GOAL"
            else:
                self.state = "GO_TO_POSE"
            rospy.loginfo("New goal received: x=%.3f y=%.3f theta=%.3f mode=%d",
                          self.goal_x, self.goal_y, self.goal_theta, self.mode)

    def pid_step(self, error, integral, prev_error, dt, kp, ki, kd, integral_limit):
        if dt <= 0.0:
            dt = 1e-3

        integral += error * dt
        integral = clamp(integral, -integral_limit, integral_limit)
        derivative = (error - prev_error) / dt
        output = kp * error + ki * integral + kd * derivative
        return output, integral, error

    def publish_cmd(self, linear, angular):
        cmd = Twist()
        cmd.linear.x = clamp(linear, -self.max_linear, self.max_linear)
        cmd.angular.z = clamp(angular, -self.max_angular, self.max_angular)
        self.cmd_pub.publish(cmd)

    def stop_robot(self):
        self.publish_cmd(0.0, 0.0)

    def run(self):
        while not rospy.is_shutdown():
            tf_ok = self.update_pose_from_tf()
            if (not tf_ok) and (not self.odom_ready):
                self.control_rate.sleep()
                continue

            now = rospy.Time.now()
            dt = (now - self.prev_time).to_sec()
            self.prev_time = now

            if not self.goal_active:
                self.stop_robot()
                self.control_rate.sleep()
                continue

            dx = self.goal_x - self.x
            dy = self.goal_y - self.y
            rho = math.sqrt(dx * dx + dy * dy)
            desired_heading = math.atan2(dy, dx)
            alpha = wrap_to_pi(desired_heading - self.theta)
            theta_error = wrap_to_pi(self.goal_theta - self.theta)

            linear_cmd = 0.0
            angular_cmd = 0.0

            if self.mode == 0:
                if self.state == "TURN_TO_GOAL":
                    angular_cmd, self.ang_integral, self.ang_prev_error = self.pid_step(
                        alpha, self.ang_integral, self.ang_prev_error, dt,
                        self.kp_ang, self.ki_ang, self.kd_ang, self.integral_limit_ang
                    )
                    linear_cmd = 0.0

                    if abs(alpha) < self.heading_tolerance:
                        self.state = "GO_STRAIGHT"
                        self.ang_integral = 0.0
                        self.ang_prev_error = 0.0

                elif self.state == "GO_STRAIGHT":
                    linear_cmd, self.lin_integral, self.lin_prev_error = self.pid_step(
                        rho, self.lin_integral, self.lin_prev_error, dt,
                        self.kp_lin, self.ki_lin, self.kd_lin, self.integral_limit_lin
                    )

                    heading_correction, self.ang_integral, self.ang_prev_error = self.pid_step(
                        alpha, self.ang_integral, self.ang_prev_error, dt,
                        self.kp_ang, self.ki_ang, self.kd_ang, self.integral_limit_ang
                    )

                    angular_cmd = 0.6 * heading_correction

                    if rho < self.position_tolerance:
                        self.state = "TURN_TO_FINAL"
                        self.lin_integral = 0.0
                        self.lin_prev_error = 0.0
                        self.ang_integral = 0.0
                        self.ang_prev_error = 0.0

                elif self.state == "TURN_TO_FINAL":
                    angular_cmd, self.final_ang_integral, self.final_ang_prev_error = self.pid_step(
                        theta_error, self.final_ang_integral, self.final_ang_prev_error, dt,
                        self.kp_final, self.ki_final, self.kd_final, self.integral_limit_ang
                    )
                    linear_cmd = 0.0

                    if abs(theta_error) < self.final_angle_tolerance:
                        self.goal_active = False
                        self.state = "IDLE"
                        self.stop_robot()
                        rospy.loginfo("Goal reached in mode 0.")
                        self.control_rate.sleep()
                        continue

            else:
                if rho > self.position_tolerance:
                    linear_cmd, self.lin_integral, self.lin_prev_error = self.pid_step(
                        rho, self.lin_integral, self.lin_prev_error, dt,
                        self.kp_lin, self.ki_lin, self.kd_lin, self.integral_limit_lin
                    )

                    angular_cmd, self.ang_integral, self.ang_prev_error = self.pid_step(
                        alpha, self.ang_integral, self.ang_prev_error, dt,
                        self.kp_ang, self.ki_ang, self.kd_ang, self.integral_limit_ang
                    )

                    if abs(alpha) > 1.0:
                        linear_cmd *= 0.35
                    elif abs(alpha) > 0.5:
                        linear_cmd *= 0.6

                else:
                    # Position reached in mode 1: stop immediately without
                    # heading alignment.  Final heading alignment is only
                    # needed at the last waypoint, which Motion Planner sends
                    # as mode 0 (TURN_TO_GOAL → GO_STRAIGHT → TURN_TO_FINAL).
                    self.goal_active = False
                    self.state = "IDLE"
                    self.stop_robot()
                    rospy.loginfo("Waypoint position reached in mode 1.")
                    self.control_rate.sleep()
                    continue

            linear_cmd, angular_cmd = self.apply_safety_filter(linear_cmd, angular_cmd)
            self.publish_cmd(linear_cmd, angular_cmd)

            rospy.loginfo_throttle(
                1.0,
                "pose=(%.2f, %.2f, %.2f) goal=(%.2f, %.2f, %.2f) mode=%d state=%s rho=%.3f alpha=%.3f theta_err=%.3f",
                self.x, self.y, self.theta,
                self.goal_x, self.goal_y, self.goal_theta,
                self.mode, self.state, rho, alpha, theta_error
            )

            self.control_rate.sleep()


if __name__ == '__main__':
    try:
        node = PIDControllerNode()
        node.run()
    except rospy.ROSInterruptException:
        pass
