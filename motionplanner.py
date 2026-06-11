#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Motion Planner Node for Lab 8: Imitation Learning
Asks the user for reference points and publishes them to /reference_pose.
Monitors robot state to detect when the goal is reached.

Publishes:
  - /reference_pose: Target pose (x_r, y_r)

Subscribes:
  - /gazebo/model_states: Current robot pose for goal detection
"""

import rospy
import sys
from geometry_msgs.msg import PoseStamped
from geometry_msgs.msg import Twist
from gazebo_msgs.msg import ModelStates
from tf.transformations import euler_from_quaternion


class MotionPlanner:
    """ROS node that collects user input for reference points and monitors goal completion"""

    def __init__(self):
        rospy.init_node('motion_planner', anonymous=True)

        # Publisher for reference pose
        self.ref_pose_pub = rospy.Publisher('/reference_pose', PoseStamped, queue_size=10)
        self.cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        rospy.on_shutdown(self.stop_robot)

        # Subscriber for robot state
        rospy.Subscriber('/gazebo/model_states', ModelStates, self.model_states_callback)

        # State variables
        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_theta = 0.0
        self.pose_received = False
        self.goal_x = 0.0
        self.goal_y = 0.0
        self.goal_set = False
        self.goal_tolerance = 0.3  # Distance tolerance for reaching goal

        rospy.loginfo("Motion Planner initialized.")
        rospy.loginfo("Enter reference points (x y) to navigate the robot.")
        rospy.loginfo("Type 'quit' to exit.")

    def model_states_callback(self, msg):
        """Callback for /gazebo/model_states topic"""
        robot_name = rospy.get_param('~robot_name', 'turtlebot3_waffle_pi')

        for i, name in enumerate(msg.name):
            if name == robot_name:
                pose = msg.pose[i]
                self.robot_x = pose.position.x
                self.robot_y = pose.position.y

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

    def publish_goal(self, x, y):
        """Publish a reference pose"""
        goal_msg = PoseStamped()
        goal_msg.header.stamp = rospy.Time.now()
        goal_msg.header.frame_id = 'map'
        goal_msg.pose.position.x = x
        goal_msg.pose.position.y = y
        goal_msg.pose.position.z = 0
        goal_msg.pose.orientation.x = 0
        goal_msg.pose.orientation.y = 0
        goal_msg.pose.orientation.z = 0
        goal_msg.pose.orientation.w = 1

        self.ref_pose_pub.publish(goal_msg)
        self.goal_x = x
        self.goal_y = y
        self.goal_set = True

    def stop_robot(self):
        """Publish a zero velocity command."""
        self.cmd_vel_pub.publish(Twist())

    def check_goal_reached(self):
        """Check if the robot has reached the current goal"""
        if not self.goal_set or not self.pose_received:
            return False

        import math
        distance = math.sqrt(
            (self.goal_x - self.robot_x) ** 2 +
            (self.goal_y - self.robot_y) ** 2
        )
        return distance < self.goal_tolerance

    def run(self):
        """Main loop - collect user input and monitor goals"""
        rate = rospy.Rate(10)  # 10 Hz

        while not rospy.is_shutdown():
            # Check if goal is reached
            if self.goal_set and self.check_goal_reached():
                rospy.loginfo(f"Goal ({self.goal_x:.3f}, {self.goal_y:.3f}) reached!")
                rospy.loginfo(f"Robot is at ({self.robot_x:.3f}, {self.robot_y:.3f})")
                self.stop_robot()
                self.goal_set = False
                print("\nGoal reached! Enter a new reference point (x y):")
                continue

            # Try to get user input (non-blocking)
            try:
                if sys.stdin.isatty():
                    import select
                    import termios
                    import tty

                    # Check if there's input available
                    if select.select([sys.stdin], [], [], 0.1)[0]:
                        user_input = input()
                        if user_input.lower() == 'quit':
                            rospy.loginfo("Quitting Motion Planner.")
                            break

                        parts = user_input.strip().split()
                        if len(parts) == 2:
                            try:
                                x = float(parts[0])
                                y = float(parts[1])
                                self.publish_goal(x, y)
                                rospy.loginfo(f"New goal published: ({x:.3f}, {y:.3f})")
                            except ValueError:
                                rospy.logwarn("Invalid input. Please enter two numbers (x y).")
                        elif parts:
                            rospy.logwarn("Please enter exactly two numbers (x y).")
                else:
                    # Piped input - just read directly
                    user_input = input()
                    if user_input.lower() == 'quit':
                        rospy.loginfo("Quitting Motion Planner.")
                        break

                    parts = user_input.strip().split()
                    if len(parts) == 2:
                        try:
                            x = float(parts[0])
                            y = float(parts[1])
                            self.publish_goal(x, y)
                            rospy.loginfo(f"New goal published: ({x:.3f}, {y:.3f})")
                        except ValueError:
                            rospy.logwarn("Invalid input. Please enter two numbers (x y).")
            except EOFError:
                break
            except Exception as e:
                pass  # Ignore input errors in non-interactive mode

            rate.sleep()


if __name__ == '__main__':
    try:
        planner = MotionPlanner()
        planner.run()
    except rospy.ROSInterruptException:
        pass
