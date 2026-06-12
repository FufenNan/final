#!/usr/bin/env python3
import numpy as np
import rospy
from nav_msgs.msg import OccupancyGrid

try:
    import cv2
except ImportError:
    cv2 = None


class MapFilterNode:
    def __init__(self):
        rospy.init_node("map_filter_node", anonymous=False)

        self.input_topic = rospy.get_param("~input_topic", "/map")
        self.output_topic = rospy.get_param("~output_topic", "/map_filtered")
        self.occupied_threshold = rospy.get_param("~occupied_threshold", 50)
        self.small_component_cells = rospy.get_param("~small_component_cells", 1)
        self.line_elongation = rospy.get_param("~line_elongation", 6.0)
        self.line_fill_ratio = rospy.get_param("~line_fill_ratio", 0.35)
        self.line_width_cells = rospy.get_param("~line_width_cells", 2)
        self.unknown_keep_radius_cells = rospy.get_param("~unknown_keep_radius_cells", 2)
        self.obstacle_inflation_cells = rospy.get_param("~obstacle_inflation_cells", 2)

        self.pub = rospy.Publisher(self.output_topic, OccupancyGrid, queue_size=1, latch=True)
        rospy.Subscriber(self.input_topic, OccupancyGrid, self.map_callback, queue_size=1)

        rospy.loginfo(
            "map_filter_node: %s -> %s, removing interior thin-line occupied noise",
            self.input_topic,
            self.output_topic,
        )

    def map_callback(self, msg):
        if cv2 is None:
            rospy.logwarn_throttle(10.0, "OpenCV unavailable; publishing raw map as /map_filtered.")
            self.pub.publish(msg)
            return

        height = msg.info.height
        width = msg.info.width
        data = np.array(msg.data, dtype=np.int16).reshape((height, width))

        occupied = data >= self.occupied_threshold
        unknown = data < 0

        unknown_kernel_size = 2 * self.unknown_keep_radius_cells + 1
        unknown_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (unknown_kernel_size, unknown_kernel_size)
        )
        near_unknown = cv2.dilate(unknown.astype(np.uint8), unknown_kernel).astype(bool)

        labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(
            occupied.astype(np.uint8), connectivity=8
        )

        filtered = data.copy()
        removed_components = 0
        removed_cells = 0

        for label in range(1, labels_count):
            x = int(stats[label, cv2.CC_STAT_LEFT])
            y = int(stats[label, cv2.CC_STAT_TOP])
            w = int(stats[label, cv2.CC_STAT_WIDTH])
            h = int(stats[label, cv2.CC_STAT_HEIGHT])
            area = int(stats[label, cv2.CC_STAT_AREA])

            component = labels[y:y + h, x:x + w] == label
            touches_unknown = bool(np.any(near_unknown[y:y + h, x:x + w] & component))

            min_dim = max(1, min(w, h))
            max_dim = max(w, h)
            elongation = max_dim / float(min_dim)
            fill_ratio = area / float(max(1, w * h))

            small_noise = area < self.small_component_cells
            interior_thin_line = (
                not touches_unknown
                and elongation >= self.line_elongation
                and (min_dim <= self.line_width_cells or fill_ratio <= self.line_fill_ratio)
            )

            if small_noise or interior_thin_line:
                filtered[y:y + h, x:x + w][component] = 0
                removed_components += 1
                removed_cells += area

        if self.obstacle_inflation_cells > 0:
            inflation_size = 2 * self.obstacle_inflation_cells + 1
            inflation_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (inflation_size, inflation_size)
            )
            remaining_occupied = filtered >= self.occupied_threshold
            inflated_occupied = cv2.dilate(
                remaining_occupied.astype(np.uint8), inflation_kernel
            ).astype(bool)
            known_free = filtered == 0
            filtered[known_free & inflated_occupied] = 100

        out = OccupancyGrid()
        out.header = msg.header
        out.info = msg.info
        out.data = filtered.reshape(-1).astype(np.int8).tolist()
        self.pub.publish(out)

        rospy.loginfo_throttle(
            5.0,
            "map_filter_node removed %d occupied noise components (%d cells).",
            removed_components,
            removed_cells,
        )


if __name__ == "__main__":
    try:
        MapFilterNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
