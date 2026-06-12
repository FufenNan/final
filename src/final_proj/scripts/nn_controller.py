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
            # Auto-detect layer names (dense, dense_1, dense_2, ...)
            # Only include groups that actually contain kernel:0 / bias:0
            mw = f['model_weights']
            layer_names = []
            for n in sorted(mw.keys(), key=lambda x: (len(x), x)):
                try:
                    if 'kernel:0' in mw[n][n]:
                        layer_names.append(n)
                except (KeyError, TypeError):
                    pass  # skip non-layer groups (e.g. top_level_model_weights)
            for name in layer_names:
                W = mw[name][name]['kernel:0'][:]
                b = mw[name][name]['bias:0'][:]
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
    """Return (h5, npz, mean, std) paths for the given model name (relative-feature network)."""
    base = os.path.join(PKG_DIR, '..', 'models')
    return (
        os.path.join(base, f'trained_model_{model_name}.h5'),
        os.path.join(base, f'trained_model_{model_name}.npz'),
        os.path.join(base, f'input_mean_{model_name}.npy'),
        os.path.join(base, f'input_std_{model_name}.npy'),
    )


def _model_paths_raw(model_name):
    """Return (h5, npz, mean, std) paths for the raw-state network (train_ros_nn.py)."""
    base = os.path.join(PKG_DIR)  # same directory as this script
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

        # --- Network type selection ---------------------------------------- #
        # "relative"  — original ReLUNetwork with relative-feature input
        #               [dx_body, dy_body, sin(bear), cos(bear), dist, heading_err]
        # "raw_state" — train_ros_nn.py network with raw-state input
        #               [x, y, theta, goal_x, goal_y, goal_theta]
        self.network_type = rospy.get_param("~network_type", "relative")
        if self.network_type not in ("relative", "raw_state"):
            rospy.logerr("[nncontroller] Unknown network_type '%s'. Falling back to 'relative'",
                         self.network_type)
            self.network_type = "relative"

        # Model selection: "ros" (default), "house", "world", "combined", "all"
        model_name = rospy.get_param("~model_name", "ros")

        if self.network_type == "raw_state":
            h5_path, npz_path, mean_path, std_path = _model_paths_raw(model_name)
        else:
            h5_path, npz_path, mean_path, std_path = _model_paths(model_name)

        rospy.loginfo("[nncontroller] network_type='%s', model_name='%s'",
                      self.network_type, model_name)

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
        self.escape_linear = 0.0
        self.escape_angular = 0.0
        self.last_escape_time = 0.0
        self.escape_count = 0
        self.recovery_stage = 0
        self.recovery_until = 0.0
        self.recovery_linear = 0.0
        self.recovery_angular = 0.0
        self.recovery_turn_dir = 1.0
        self.recovery_count = 0
        self.last_motion_pose = None
        self.last_motion_time = 0.0
        self.last_goal_xy = None
        self.last_cmd_v = 0.0
        self.last_cmd_w = 0.0
        self.max_angular_speed = rospy.get_param("~max_angular_speed", 0.65)
        self.front_stop_dist = rospy.get_param("~front_stop_dist", 0.32)
        self.side_stop_dist = rospy.get_param("~side_stop_dist", 0.12)
        self.side_scrape_dist = rospy.get_param("~side_scrape_dist", 0.10)
        self.side_slow_dist = rospy.get_param("~side_slow_dist", 0.22)
        self.slow_dist = rospy.get_param("~slow_dist", 0.62)
        self.stuck_timeout = rospy.get_param("~stuck_timeout", 2.8)
        self.stuck_move_epsilon = rospy.get_param("~stuck_move_epsilon", 0.045)
        self.recovery_back_duration = rospy.get_param("~recovery_back_duration", 1.45)
        self.recovery_turn_duration = rospy.get_param("~recovery_turn_duration", 1.0)
        self.use_geometric_tracking = rospy.get_param("~use_geometric_tracking", True)
        self.geometric_blend = rospy.get_param("~geometric_blend", 1.0)
        self.geometric_max_linear = rospy.get_param("~geometric_max_linear", 0.18)
        self.geometric_min_linear = rospy.get_param("~geometric_min_linear", 0.06)
        self.geometric_linear_gain = rospy.get_param("~geometric_linear_gain", 0.75)
        self.geometric_angular_gain = rospy.get_param("~geometric_angular_gain", 1.35)
        self.geometric_heading_deadband = rospy.get_param("~geometric_heading_deadband", 0.045)
        self.angular_smoothing = rospy.get_param("~angular_smoothing", 0.35)
        self.side_steer_gain = rospy.get_param("~side_steer_gain", 0.18)
        self.goal_tolerance = rospy.get_param("~goal_tolerance", GOAL_TOL)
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
        goal_xy = np.array([gx, gy])
        if self.last_goal_xy is None or np.linalg.norm(goal_xy - self.last_goal_xy) > 0.20:
            self.reset_stuck_monitor()
            self.last_goal_xy = goal_xy
        rospy.loginfo_throttle(
            1.0,
            f"[nncontroller] Tracking goal: ({gx:.2f}, {gy:.2f}, {gtheta:.2f}) mode={self.goal_mode}"
        )

    # -------------------------------------------------------------- #
    def reset_stuck_monitor(self):
        if self.pose is None:
            return
        self.last_motion_pose = self.pose[:2].copy()
        self.last_motion_time = rospy.Time.now().to_sec()

    def recovery_command(self):
        if self.recovery_stage == 0:
            return None

        now = rospy.Time.now().to_sec()
        if now < self.recovery_until:
            return self.recovery_linear, self.recovery_angular

        if self.recovery_stage == 1:
            self.recovery_stage = 2
            self.recovery_until = now + self.recovery_turn_duration
            self.recovery_linear = 0.0
            self.recovery_angular = self.recovery_turn_dir * min(0.50, self.max_angular_speed)
            rospy.logwarn(
                "[nncontroller] Stuck recovery turn: v=%.2f w=%.2f.",
                self.recovery_linear,
                self.recovery_angular,
            )
            return self.recovery_linear, self.recovery_angular

        self.recovery_stage = 0
        self.recovery_linear = 0.0
        self.recovery_angular = 0.0
        self.reset_stuck_monitor()
        return None

    def start_stuck_recovery(self):
        now = rospy.Time.now().to_sec()
        self.recovery_count += 1

        if self.scan_ready:
            left_clearance = min(self.front_left_min, self.left_min)
            right_clearance = min(self.front_right_min, self.right_min)
            if left_clearance < right_clearance:
                self.recovery_turn_dir = -1.0
            elif right_clearance < left_clearance:
                self.recovery_turn_dir = 1.0
            else:
                self.recovery_turn_dir *= -1.0
        else:
            self.recovery_turn_dir *= -1.0

        self.recovery_stage = 1
        self.recovery_until = now + self.recovery_back_duration
        self.recovery_linear = -0.14
        self.recovery_angular = 0.0
        self.last_motion_time = now
        if self.pose is not None:
            self.last_motion_pose = self.pose[:2].copy()

        rospy.logwarn(
            "[nncontroller] Stuck detected: commanded motion but pose did not move. "
            "Recovery #%d backing up: v=%.2f w=%.2f.",
            self.recovery_count,
            self.recovery_linear,
            self.recovery_angular,
        )
        return self.recovery_linear, self.recovery_angular

    def maybe_start_stuck_recovery(self, v, w):
        if self.pose is None or self.goal_pose is None:
            return None
        if self.recovery_stage != 0:
            return None

        dist_to_goal = float(np.linalg.norm(self.pose[:2] - self.goal_pose[:2]))
        if dist_to_goal < max(GOAL_TOL, 0.30):
            self.reset_stuck_monitor()
            return None

        now = rospy.Time.now().to_sec()
        if self.last_motion_pose is None:
            self.reset_stuck_monitor()
            return None

        moved = float(np.linalg.norm(self.pose[:2] - self.last_motion_pose))
        if moved > self.stuck_move_epsilon:
            self.last_motion_pose = self.pose[:2].copy()
            self.last_motion_time = now
            return None

        commanded_motion = abs(v) > 0.055 or abs(w) > 0.30
        if commanded_motion and now - self.last_motion_time > self.stuck_timeout:
            return self.start_stuck_recovery()
        return None

    def build_input(self):
        """Build relative-goal features (default for 'relative' network_type).
        Input: [dx_body, dy_body, sin(bearing_error), cos(bearing_error),
                distance, goal_heading_error]
        """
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

    def build_input_raw_state(self):
        """Build raw-state features (for 'raw_state' network_type, train_ros_nn.py).
        Input: [x, y, theta, goal_x, goal_y, goal_theta]
        """
        x, y, theta    = self.pose
        gx, gy, gtheta = self.goal_pose

        raw = np.array([x, y, theta, gx, gy, gtheta], dtype=np.float64)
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

        if dist < self.goal_tolerance:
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
        if dist < max(self.goal_tolerance, 0.18):
            return v, w

        open_ahead = self.front_min > 0.45 and self.front_left_min > 0.30 and self.front_right_min > 0.30
        if not open_ahead:
            return v, w

        abs_bearing = abs(bearing_error)
        steer = float(np.clip(1.35 * bearing_error, -1.35, 1.35))

        if abs_bearing > 1.25:
            assisted_v = 0.03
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

    def geometric_tracking(self, v_nn, w_nn):
        if not self.use_geometric_tracking:
            return v_nn, w_nn

        dist, bearing_error = self.goal_geometry()
        abs_bearing = abs(bearing_error)
        if abs_bearing < self.geometric_heading_deadband:
            bearing_error = 0.0
            abs_bearing = 0.0

        w_geom = float(np.clip(
            self.geometric_angular_gain * bearing_error,
            -self.max_angular_speed,
            self.max_angular_speed,
        ))

        if abs_bearing > 1.25:
            v_geom = 0.025
        elif abs_bearing > 0.75:
            v_geom = 0.055
        elif abs_bearing > 0.40:
            v_geom = 0.085
        else:
            v_geom = min(
                self.geometric_max_linear,
                max(self.geometric_min_linear, self.geometric_linear_gain * dist),
            )
            if abs_bearing > 0.28:
                v_geom = min(v_geom, 0.15)
            elif abs_bearing > 0.16:
                v_geom = min(v_geom, 0.19)

        if dist < 0.25:
            v_geom = min(v_geom, 0.08)

        blend = float(np.clip(self.geometric_blend, 0.0, 1.0))
        v = blend * v_geom + (1.0 - blend) * v_nn
        w = blend * w_geom + (1.0 - blend) * w_nn
        return v, w

    def smooth_cmd(self, v, w):
        alpha = float(np.clip(self.angular_smoothing, 0.0, 0.9))
        w = alpha * self.last_cmd_w + (1.0 - alpha) * w
        self.last_cmd_v = v
        self.last_cmd_w = w
        return v, w

    def apply_safety_filter(self, v, w):
        if not self.scan_ready:
            return v, w

        now = rospy.Time.now().to_sec()
        stop_dist = self.front_stop_dist
        side_stop_dist = self.side_stop_dist
        side_scrape_dist = self.side_scrape_dist
        side_slow_dist = self.side_slow_dist
        slow_dist = self.slow_dist
        if now < self.escape_until:
            return self.escape_linear, self.escape_angular

        front_blocked = self.front_min < stop_dist
        left_clearance = min(self.front_left_min, self.left_min)
        right_clearance = min(self.front_right_min, self.right_min)
        left_close = left_clearance < side_stop_dist
        right_close = right_clearance < side_stop_dist
        side_scraping = min(left_clearance, right_clearance) < side_scrape_dist
        side_pinched = left_close and right_close

        if front_blocked or side_pinched or side_scraping:
            if now - self.last_escape_time < 6.0:
                self.escape_count += 1
            else:
                self.escape_count = 1
            self.last_escape_time = now

            if left_clearance < right_clearance:
                self.escape_turn_dir = -1.0
            elif right_clearance < left_clearance:
                self.escape_turn_dir = 1.0
            else:
                self.escape_turn_dir = -1.0 if self.front_left_min < self.front_right_min else 1.0

            if self.escape_count >= 3:
                self.escape_linear = -0.13
                self.escape_angular = 0.0
                escape_duration = 1.7
            elif front_blocked or side_pinched:
                self.escape_linear = -0.12
                self.escape_angular = self.escape_turn_dir * min(0.38, self.max_angular_speed)
                escape_duration = 1.15
            else:
                self.escape_linear = -0.09
                self.escape_angular = self.escape_turn_dir * min(0.50, self.max_angular_speed)
                escape_duration = 1.0
            self.escape_until = now + escape_duration
            rospy.logwarn_throttle(
                1.0,
                "[nncontroller] Obstacle close front=%.2f fl=%.2f fr=%.2f left=%.2f right=%.2f: escape #%d v=%.2f w=%.2f.",
                self.front_min,
                self.front_left_min,
                self.front_right_min,
                self.left_min,
                self.right_min,
                self.escape_count,
                self.escape_linear,
                self.escape_angular,
            )
            return self.escape_linear, self.escape_angular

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
                steer_scale = 1.0 - float(np.clip(ratio, 0.0, 1.0))
                side_steer = self.side_steer_gain * steer_scale
                if left_soft < right_soft:
                    w -= side_steer
                elif right_soft < left_soft:
                    w += side_steer

        return v, w

    def clamp_cmd(self, v, w):
        angular_limit = self.max_angular_speed
        speed = abs(v)
        if speed < 0.04:
            angular_limit = min(angular_limit, 0.70)
        elif speed < 0.10:
            angular_limit = min(angular_limit, 0.75)
        elif speed < 0.16:
            angular_limit = min(angular_limit, 0.70)
        elif speed < 0.22:
            angular_limit = min(angular_limit, 0.62)
        else:
            angular_limit = min(angular_limit, 0.55)

        return (
            float(np.clip(v, -V_MAX, V_MAX)),
            float(np.clip(w, -angular_limit, angular_limit)),
        )

    def run(self):
        while not rospy.is_shutdown():
            # Manager/RRT waypoints are in map frame, so use Hector SLAM TF as
            # the primary pose source. /odom remains only a startup fallback.
            self.update_pose_from_tf()

            if self.pose is None or self.goal_pose is None:
                self.rate.sleep()
                continue

            recovery = self.recovery_command()
            if recovery is not None:
                v, w = self.clamp_cmd(*recovery)
                self.last_cmd_v = v
                self.last_cmd_w = w
                cmd = Twist()
                cmd.linear.x = v
                cmd.angular.z = w
                self.cmd_pub.publish(cmd)
                self.rate.sleep()
                continue

            # Escape from contact before honoring goal tolerance. Otherwise a
            # near-wall waypoint can make the controller stop while touching.
            if self.scan_ready and (
                self.front_min < self.front_stop_dist
                or (
                    min(self.front_left_min, self.left_min) < self.side_stop_dist
                    and min(self.front_right_min, self.right_min) < self.side_stop_dist
                )
                or min(self.front_left_min, self.front_right_min, self.left_min, self.right_min) < self.side_scrape_dist
            ):
                v, w = self.apply_safety_filter(0.0, 0.0)
                v, w = self.clamp_cmd(v, w)
                self.last_cmd_v = v
                self.last_cmd_w = w
                cmd = Twist()
                cmd.linear.x = v
                cmd.angular.z = w
                self.cmd_pub.publish(cmd)
                self.rate.sleep()
                continue

            # Stop if goal reached
            dist = np.linalg.norm(self.pose[:2] - self.goal_pose[:2])
            if dist < self.goal_tolerance:
                self.stop()
                self.rate.sleep()
                continue

            # NN inference — dispatch to the correct feature builder
            if self.network_type == "raw_state":
                nn_input = self.build_input_raw_state()
            else:
                nn_input = self.build_input()
            u = self.net.forward(nn_input)   # [v, w]

            v = float(np.clip(u[0], -V_MAX, V_MAX))
            w = float(np.clip(u[1], -W_MAX, W_MAX))
            v, w = self.geometric_tracking(v, w)
            if self.use_heading_stabilizer:
                v, w = self.stabilize_goal_tracking(v, w)
            if self.use_progress_assist and not self.use_geometric_tracking:
                v, w = self.assist_forward_progress(v, w)
            v, w = self.apply_safety_filter(v, w)
            v, w = self.clamp_cmd(v, w)
            v, w = self.smooth_cmd(v, w)

            recovery = self.maybe_start_stuck_recovery(v, w)
            if recovery is not None:
                v, w = self.clamp_cmd(*recovery)
                self.last_cmd_v = v
                self.last_cmd_w = w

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
        self.last_cmd_v = 0.0
        self.last_cmd_w = 0.0
        self.cmd_pub.publish(Twist())


if __name__ == '__main__':
    try:
        node = NNController()
        node.run()
    except rospy.ROSInterruptException:
        pass
