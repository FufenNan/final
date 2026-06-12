#!/usr/bin/env python3
import math

import rospy
from sensor_msgs.msg import LaserScan


class ScanFilterNode:
    def __init__(self):
        rospy.init_node("scan_filter_node", anonymous=False)

        self.input_topic = rospy.get_param("~input_topic", "/scan")
        self.output_topic = rospy.get_param("~output_topic", "/scan_filtered")
        self.max_range_margin = rospy.get_param("~max_range_margin", 0.08)
        self.min_valid_range = rospy.get_param("~min_valid_range", 0.12)

        self.pub = rospy.Publisher(self.output_topic, LaserScan, queue_size=10)
        rospy.Subscriber(self.input_topic, LaserScan, self.scan_callback, queue_size=10)

        rospy.loginfo(
            "scan_filter_node: %s -> %s, dropping readings >= range_max - %.2fm",
            self.input_topic,
            self.output_topic,
            self.max_range_margin,
        )

    def scan_callback(self, msg):
        filtered = LaserScan()
        filtered.header = msg.header
        filtered.angle_min = msg.angle_min
        filtered.angle_max = msg.angle_max
        filtered.angle_increment = msg.angle_increment
        filtered.time_increment = msg.time_increment
        filtered.scan_time = msg.scan_time
        filtered.range_min = msg.range_min
        filtered.range_max = msg.range_max
        filtered.intensities = msg.intensities

        max_hit_threshold = msg.range_max - self.max_range_margin
        ranges = []
        for r in msg.ranges:
            if not math.isfinite(r):
                ranges.append(float("inf"))
            elif r < max(msg.range_min, self.min_valid_range):
                ranges.append(float("inf"))
            elif r >= max_hit_threshold:
                ranges.append(float("inf"))
            else:
                ranges.append(r)

        filtered.ranges = ranges
        self.pub.publish(filtered)


if __name__ == "__main__":
    try:
        ScanFilterNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
