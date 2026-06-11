#!/usr/bin/env python3
"""
nncontroller node — Step 6, 8, 9
Implements a feedforward neural network for low-level velocity control.

Subscriptions:
    /reference_pose   (std_msgs/Float64MultiArray)  — [xr, yr, thetar, mode]
    /odom             (nav_msgs/Odometry)          — fallback robot pose
    TF map->base_footprint                         — preferred SLAM pose

Publications:
  /cmd_vel (geometry_msgs/Twist) — linear.x = v, angular.z = w
"""
import os
import rospy
import numpy as np
import h5py
import tf2_ros
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float64MultiArray
from tf.transformations import euler_from_quaternion

# ------------------------------------------------------------------ #
#  Custom ReLU Neural Network (no TF/Keras dependency)               #
# ------------------------------------------------------------------ #
class ReLUNetwork:
    """
    ReLU network: 6 relative-goal features -> 2
    Input : [dx_body, dy_body, sin(bearing_error), cos(bearing_error),
             distance, goal_heading_error]
    Output: [v, w]
    Weights loaded from the trained model file (no TF/Keras runtime).
    """
    def __init__(self, weights, biases):
        self.weights = [w.astype(np.float64) for w in weights]
        self.biases = [b.astype(np.float64) for b in biases]

    @classmethod
    def from_h5(cls, h5_path):
        weights = []
        biases = []
        with h5py.File(h5_path, 'r') as f:
            # 9 Dense layers: dense (layer0) ... dense_8 (layer8)
            layer_names = ['dense'] + [f'dense_{i}' for i in range(1, 9)]
            for name in layer_names:
                W = f['model_weights'][name][name]['kernel:0'][:]
                b = f['model_weights'][name][name]['bias:0'][:]
                weights.append(W)
                biases.append(b)
        rospy.loginfo(f"[nncontroller] Loaded {len(weights)} layers from {h5_path}")
        return cls(weights, biases)

    @classmethod
    def from_npz(cls, npz_path):
        data = np.load(npz_path, allow_pickle=True)
        weights = data['weights']
        biases = data['biases']
        rospy.loginfo(f"[nncontroller] Loaded {len(weights)} layers from {npz_path}")
        return cls(weights, biases)

    def forward(self, x):
        """Forward pass. x shape: (n_in,)"""
        h = x.astype(np.float64)
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ W + b
            if i < len(self.weights) - 1:     # ReLU on all but last layer
                h = np.maximum(0.0, h)
        return h  # shape: (2,)


# ------------------------------------------------------------------ #
#  ROS Node                                                           #
# ------------------------------------------------------------------ #
# Velocity limits (same order as TurtleBot3 waffle_pi defaults)
V_MAX = 0.26
W_MAX = 1.82
GOAL_TOL = 0.15   # metres — stop publishing when within this radius

PKG_DIR = os.path.dirname(os.path.abspath(__file__))

def _model_paths(model_name):
    """Return (h5, npz, mean, std) paths for the given model name."""
    base = os.path.join(PKG_DIR, '..', 'models')
    return (
        os.path.join(base, f'trained_model_{model_name}.h5'),
        os.path.join(base, f'trained_model_{model_name}.npz'),
        os.path.join(base, f'input_mean_{model_name}.npy'),
        os.path.join(base, f'input_std_{model_name}.npy'),
    )


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


class NNController:
    def __init__(self):
        rospy.init_node('nncontroller', anonymous=False)

        # Model selection: "ros" (default), "house", "world", "combined", "all"
        model_name = rospy.get_param("~model_name", "ros")
        h5_path, npz_path, mean_path, std_path = _model_paths(model_name)

        # Load NN and normalisation parameters (NPZ first — more reliable)
        if os.path.isfile(npz_path):
            self.net = ReLUNetwork.from_npz(npz_path)
            rospy.loginfo("[nncontroller] Loaded NPZ model from %s", npz_path)
        elif os.path.isfile(h5_path):
            self.net = ReLUNetwork.from_h5(h5_path)
            rospy.loginfo("[nncontroller] Loaded Keras model from %s", h5_path)
        else:
            raise FileNotFoundError(
                f"No model found for '{model_name}'. Expected {h5_path} or {npz_path}"
            )
        self.x_mean = np.load(mean_path)
        self.x_std  = np.load(std_path)
        rospy.loginfo("[nncontroller] Using model='%s'", model_name)

        # State
        self.pose      = None   # [x, y, theta]
        self.goal_pose = None   # [gx, gy, gtheta]
        self.goal_mode = 1
        self.scan_ready = False
        self.front_min = float("inf")
        self.front_left_min = float("inf")
        self.front_right_min = float("inf")
        self.left_min = float("inf")
        self.right_min = float("inf")
        self.escape_until = 0.0
        self.escape_turn_dir = 1.0
        self.use_heading_stabilizer = rospy.get_param("~use_heading_stabilizer", False)
        self.use_progress_assist = rospy.get_param("~use_progress_assist", True)
        self.use_bearing_heading_feature = rospy.get_param("~use_bearing_heading_feature", True)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        # Publisher
        self.cmd_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=10)

        # Subscribers
        rospy.Subscriber('/odom', Odometry,
                 self.odom_cb, queue_size=1)
        rospy.Subscriber('/reference_pose', Float64MultiArray,
                         self.reference_pose_cb, queue_size=1)
        rospy.Subscriber('/scan', LaserScan, self.scan_cb, queue_size=1)

        self.rate = rospy.Rate(10)   # 10 Hz — matches cmd_vel frequency in bag
        rospy.loginfo("[nncontroller] Ready. Waiting for SLAM pose and /reference_pose ...")

    # -------------------------------------------------------------- #
    def odom_cb(self, msg):
        p = msg.pose.pose.position
        o = msg.pose.pose.orientation
        _, _, yaw = euler_from_quaternion([o.x, o.y, o.z, o.w])
        self.pose = np.array([p.x, p.y, yaw])

    def robust_min(self, values):
        vals = sorted(values)
        if not vals:
            return float("inf")
        return vals[max(0, int(0.15 * (len(vals) - 1)))]

    def scan_cb(self, msg):
        front = []
        front_left = []
        front_right = []
        left = []
        right = []
        for i, r in enumerate(msg.ranges):
            if not np.isfinite(r) or r <= msg.range_min or r >= msg.range_max:
                continue
            angle = msg.angle_min + i * msg.angle_increment
            deg = np.degrees(np.arctan2(np.sin(angle), np.cos(angle)))
            if abs(deg) <= 18.0:
                front.append(r)
            elif 18.0 < deg <= 70.0:
                front_left.append(r)
            elif -70.0 <= deg < -18.0:
                front_right.append(r)
            elif 70.0 < deg <= 120.0:
                left.append(r)
            elif -120.0 <= deg < -70.0:
                right.append(r)

        self.front_min = self.robust_min(front)
        self.front_left_min = self.robust_min(front_left)
        self.front_right_min = self.robust_min(front_right)
        self.left_min = self.robust_min(left)
        self.right_min = self.robust_min(right)
        self.scan_ready = True

    def update_pose_from_tf(self):
        try:
            t = self.tf_buffer.lookup_transform(
                "map", "base_footprint", rospy.Time(0), rospy.Duration(0.05)
            )
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            return False

        q = t.transform.rotation
        _, _, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
        self.pose = np.array([
            t.transform.translation.x,
            t.transform.translation.y,
            yaw,
        ])
        return True

    def reference_pose_cb(self, msg):
        if len(msg.data) < 3:
            rospy.logwarn("[nncontroller] /reference_pose expects at least [x, y, theta]")
            return

        gx = float(msg.data[0])
        gy = float(msg.data[1])
        gtheta = float(msg.data[2])
        self.goal_mode = int(msg.data[3]) if len(msg.data) >= 4 else 1
        self.goal_pose = np.array([gx, gy, gtheta])
        rospy.loginfo_throttle(
            1.0,
            f"[nncontroller] Tracking goal: ({gx:.2f}, {gy:.2f}, {gtheta:.2f}) mode={self.goal_mode}"
        )

    # -------------------------------------------------------------- #
    def build_input(self):
        """Build the same relative features used by train_nn_from_mpc_csv.py."""
        x, y, theta    = self.pose
        gx, gy, gtheta = self.goal_pose

        dx = gx - x
        dy = gy - y
        c = np.cos(theta)
        s = np.sin(theta)

        dx_body = c * dx + s * dy
        dy_body = -s * dx + c * dy
        distance = np.hypot(dx, dy)
        bearing_error = wrap(np.arctan2(dy, dx) - theta)
        goal_heading_error = bearing_error if self.use_bearing_heading_feature else wrap(gtheta - theta)

        raw = np.array([
            dx_body,
            dy_body,
            np.sin(bearing_error),
            np.cos(bearing_error),
            distance,
            goal_heading_error,
        ])
        return (raw - self.x_mean) / self.x_std

    def goal_geometry(self):
        x, y, theta = self.pose
        gx, gy, _ = self.goal_pose
        dx = gx - x
        dy = gy - y
        dist = float(np.hypot(dx, dy))
        bearing_error = float(wrap(np.arctan2(dy, dx) - theta))
        return dist, bearing_error

    def stabilize_goal_tracking(self, v, w):
        """Keep NN tracking from orbiting around a waypoint."""
        dist, bearing_error = self.goal_geometry()

        if dist < GOAL_TOL:
            return v, w

        abs_bearing = abs(bearing_error)
        turn_cmd = float(np.clip(1.25 * bearing_error, -W_MAX, W_MAX))

        if abs_bearing > 0.75:
            v = min(max(v, 0.0), 0.035)
            w = turn_cmd
        elif abs_bearing > 0.38:
            v = min(max(v, 0.04), 0.09)
            w = 0.35 * w + 0.65 * turn_cmd
        else:
            if dist > 0.25 and v < 0.06:
                v = 0.06
            w = 0.75 * w + 0.25 * turn_cmd

        return v, w

    def assist_forward_progress(self, v, w):
        """Prevent open-space spinning when the NN under-drives linear speed."""
        if not self.scan_ready:
            return v, w

        dist, bearing_error = self.goal_geometry()
        if dist < max(GOAL_TOL, 0.18):
            return v, w

        open_ahead = self.front_min > 0.45 and self.front_left_min > 0.30 and self.front_right_min > 0.30
        if not open_ahead:
            return v, w

        abs_bearing = abs(bearing_error)
        steer = float(np.clip(1.35 * bearing_error, -1.35, 1.35))

        if abs_bearing > 1.25:
            assisted_v = 0.0
        elif abs_bearing > 0.75:
            assisted_v = 0.055
        else:
            assisted_v = min(0.16, max(0.10, 0.11 + 0.05 * min(dist, 1.0)))

        v = max(v, assisted_v)
        if abs_bearing > 0.35:
            w = 0.30 * w + 0.70 * steer
        else:
            w = float(np.clip(w, -0.65, 0.65))

        return v, w

    def apply_safety_filter(self, v, w):
        if not self.scan_ready:
            return v, w

        now = rospy.Time.now().to_sec()
        stop_dist = 0.27
        side_stop_dist = 0.14
        side_scrape_dist = 0.115
        side_slow_dist = 0.22
        slow_dist = 0.50
        reverse_speed = -0.11
        escape_turn = 1.10
        escape_duration = 1.35

        if now < self.escape_until:
            return reverse_speed, self.escape_turn_dir * escape_turn

        front_blocked = self.front_min < stop_dist
        left_clearance = min(self.front_left_min, self.left_min)
        right_clearance = min(self.front_right_min, self.right_min)
        left_close = left_clearance < side_stop_dist
        right_close = right_clearance < side_stop_dist
        side_scraping = min(left_clearance, right_clearance) < side_scrape_dist
        side_pinched = left_close and right_close

        if front_blocked or side_pinched or side_scraping:
            if left_clearance < right_clearance:
                self.escape_turn_dir = -1.0
            elif right_clearance < left_clearance:
                self.escape_turn_dir = 1.0
            else:
                self.escape_turn_dir = -1.0 if self.front_left_min < self.front_right_min else 1.0
            self.escape_until = now + escape_duration
            rospy.logwarn_throttle(
                1.0,
                "[nncontroller] Obstacle close front=%.2f fl=%.2f fr=%.2f left=%.2f right=%.2f: reversing to escape.",
                self.front_min,
                self.front_left_min,
                self.front_right_min,
                self.left_min,
                self.right_min,
            )
            return reverse_speed, self.escape_turn_dir * escape_turn

        if self.front_min < slow_dist and v > 0.0:
            ratio = (self.front_min - stop_dist) / max(1e-6, slow_dist - stop_dist)
            v *= float(np.clip(ratio, 0.15, 1.0))

        if v > 0.0:
            left_soft = min(self.front_left_min, self.left_min)
            right_soft = min(self.front_right_min, self.right_min)
            if left_soft < side_slow_dist or right_soft < side_slow_dist:
                side_clearance = min(left_soft, right_soft)
                ratio = (side_clearance - side_stop_dist) / max(1e-6, side_slow_dist - side_stop_dist)
                v *= float(np.clip(ratio, 0.25, 1.0))
                if left_soft < right_soft:
                    w -= 0.25
                elif right_soft < left_soft:
                    w += 0.25

        return v, w

    def run(self):
        while not rospy.is_shutdown():
            # Manager/RRT waypoints are in map frame, so use Hector SLAM TF as
            # the primary pose source. /odom remains only a startup fallback.
            self.update_pose_from_tf()

            if self.pose is None or self.goal_pose is None:
                self.rate.sleep()
                continue

            # Escape from contact before honoring goal tolerance. Otherwise a
            # near-wall waypoint can make the controller stop while touching.
            if self.scan_ready and (
                self.front_min < 0.28
                or (
                    min(self.front_left_min, self.left_min) < 0.14
                    and min(self.front_right_min, self.right_min) < 0.14
                )
                or min(self.front_left_min, self.front_right_min, self.left_min, self.right_min) < 0.115
            ):
                v, w = self.apply_safety_filter(0.0, 0.0)
                cmd = Twist()
                cmd.linear.x = v
                cmd.angular.z = w
                self.cmd_pub.publish(cmd)
                self.rate.sleep()
                continue

            # Stop if goal reached
            dist = np.linalg.norm(self.pose[:2] - self.goal_pose[:2])
            if dist < GOAL_TOL:
                self.stop()
                self.rate.sleep()
                continue

            # NN inference
            nn_input = self.build_input()
            u = self.net.forward(nn_input)   # [v, w]

            v = float(np.clip(u[0], -V_MAX, V_MAX))
            w = float(np.clip(u[1], -W_MAX, W_MAX))
            if self.use_heading_stabilizer:
                v, w = self.stabilize_goal_tracking(v, w)
            if self.use_progress_assist:
                v, w = self.assist_forward_progress(v, w)
            v, w = self.apply_safety_filter(v, w)

            cmd = Twist()
            cmd.linear.x  = v
            cmd.angular.z = w
            self.cmd_pub.publish(cmd)
            rospy.loginfo_throttle(
                2.0,
                "[nncontroller] cmd v=%.3f w=%.3f front=%.2f fl=%.2f fr=%.2f",
                v,
                w,
                self.front_min,
                self.front_left_min,
                self.front_right_min,
            )

            self.rate.sleep()

    def stop(self):
        self.cmd_pub.publish(Twist())


if __name__ == '__main__':
    try:
        node = NNController()
        node.run()
    except rospy.ROSInterruptException:
        pass
