#!/usr/bin/env python3
"""
Real-time monitor for nn_controller obstacle avoidance.

Shows the raw scan sector distances, safety filter state, and /cmd_vel
so you can see EXACTLY what happens when the robot approaches a wall/table.

Usage (while full stack is running):
    python3 monitor_nn_safety.py
"""

import rospy
import numpy as np
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64MultiArray


# Copy the exact same scan partitioning and both min functions as nn_controller.py
def robust_min(values):
    """15th percentile"""
    vals = sorted(values)
    if not vals:
        return float("inf")
    return vals[max(0, int(0.15 * (len(vals) - 1)))]

def safety_min(values):
    """5th percentile"""
    vals = sorted(values)
    if not vals:
        return float("inf")
    return vals[max(0, int(0.05 * (len(vals) - 1)))]


class SafetyMonitor:
    def __init__(self):
        self.scan = None
        self.cmd = None
        self.ref = None

        rospy.Subscriber("/scan", LaserScan, self.scan_cb, queue_size=1)
        rospy.Subscriber("/cmd_vel", Twist, self.cmd_cb, queue_size=1)
        rospy.Subscriber("/reference_pose", Float64MultiArray, self.ref_cb, queue_size=1)

    def scan_cb(self, msg):
        self.scan = msg

    def cmd_cb(self, msg):
        self.cmd = msg

    def ref_cb(self, msg):
        self.ref = list(msg.data) if len(msg.data) >= 3 else None

    def process_scan(self, msg):
        front = []
        front_left = []
        front_right = []
        left = []
        right = []
        all_vals = []

        for i, r in enumerate(msg.ranges):
            if not np.isfinite(r) or r <= msg.range_min or r >= msg.range_max:
                continue
            all_vals.append(r)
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

        f_true = min(front) if front else float("inf")
        fl_true = min(front_left) if front_left else float("inf")
        fr_true = min(front_right) if front_right else float("inf")
        l_true = min(left) if left else float("inf")
        r_true = min(right) if right else float("inf")

        f_robust = robust_min(front)
        fl_robust = robust_min(front_left)
        fr_robust = robust_min(front_right)
        l_robust = robust_min(left)
        r_robust = robust_min(right)

        f_safe = safety_min(front)
        fl_safe = safety_min(front_left)
        fr_safe = safety_min(front_right)
        l_safe = safety_min(left)
        r_safe = safety_min(right)

        return {
            "n_front": len(front), "n_fl": len(front_left), "n_fr": len(front_right),
            "n_left": len(left), "n_right": len(right),
            "robust": (f_robust, fl_robust, fr_robust, l_robust, r_robust),
            "safety": (f_safe, fl_safe, fr_safe, l_safe, r_safe),
            "true_min": (f_true, fl_true, fr_true, l_true, r_true),
            "total_valid": len(all_vals),
        }

    def run(self):
        rate = rospy.Rate(4)  # 4 Hz display
        rospy.loginfo("=" * 80)
        rospy.loginfo("NN Controller Safety Monitor — watching /scan, /cmd_vel, /reference_pose")
        rospy.loginfo("=" * 80)

        # Column header
        print(f"{'time':>8s} | {' front_r  front_s ':>20s} {'  fl_r   fl_s ':>20s} {'  fr_r   fr_s ':>20s} "
              f"{' left_r  left_s ':>20s} {'right_r right_s':>20s} | {'cmd_v':>7s} {'cmd_w':>7s} | FLAGS")

        while not rospy.is_shutdown():
            if self.scan is None:
                print(f"{'---':>8s} | waiting for /scan ...")
                rate.sleep()
                continue

            s = self.process_scan(self.scan)

            # Robust mins (used for progress_assist)
            fr, ffl, ffr, fl, frr = s["robust"]
            # Safety mins (5% — used for safety_filter)
            fs, fls, frs, ls, rs = s["safety"]
            # True mins
            tf, tfl, tfr, tl, tr = s["true_min"]

            def fmt_pair(robust, safe):
                """Show robust|safe pair, flag mismatch."""
                if robust == float("inf"):
                    return "   ∞ / ∞  "
                gap = robust - safe
                flag = "⚠" if gap > 0.15 else " "
                return f"{robust:5.2f}/{safe:.2f}{flag}"

            # Format cmd_vel
            if self.cmd:
                v_str = f"{self.cmd.linear.x:7.3f}"
                w_str = f"{self.cmd.angular.z:7.3f}"
            else:
                v_str = "   None"
                w_str = "   None"

            # Determine flags using SAFETY mins (matching the fixed nn_controller.py)
            flags = []
            if fs < 0.30:
                flags.append("FRONT_CLOSE")
            if fs < 0.55:
                flags.append("SLOW_DOWN")
            if tfl < 0.15 and tfr < 0.15:
                flags.append("SIDE_PINCH")
            if min(tfl, tfr, tl, tr) < 0.125:
                flags.append("SCRAPE!")
            if s["n_front"] > 0 and fr - fs > 0.15:
                flags.append("GAP(robust≠safe)")
            if s["n_front"] == 0:
                flags.append("NO_FRONT!")

            flag_str = " | ".join(flags) if flags else "ok"

            print(f"{'':>8s} | {fmt_pair(fr, fs):>20s} {fmt_pair(ffl, fls):>20s} {fmt_pair(ffr, frs):>20s} "
                  f"{fmt_pair(fl, ls):>20s} {fmt_pair(frr, rs):>20s} | "
                  f"{v_str:>7s} {w_str:>7s} | {flag_str}")

            if fs < 0.55:
                print(f"         ╎ TRUE min : {tf:5.2f}        {tfl:5.2f}        {tfr:5.2f}        "
                      f"{tl:5.2f}        {tr:5.2f}")
                print(f"         ╎ N/sector : front={s['n_front']} fl={s['n_fl']} fr={s['n_fr']} "
                      f"left={s['n_left']} right={s['n_right']}  total_valid={s['total_valid']}")

            rate.sleep()


if __name__ == "__main__":
    rospy.init_node("safety_monitor", anonymous=True)
    monitor = SafetyMonitor()
    monitor.run()
