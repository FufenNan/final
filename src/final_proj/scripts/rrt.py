#!/usr/bin/env python3

import random
import math
import numpy as np

class Node:
    def __init__(self, x, y, parent=None):
        self.x = x
        self.y = y
        self.parent = parent

def is_free(x, y, map_img):
    h, w = map_img.shape[:2]
    if 0 <= x < w and 0 <= y < h:
        return np.all(map_img[y, x] > 200)  # Free if pixel is bright
    return False

def distance(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)

def nearest(nodes, rnd_node):
    return min(nodes, key=lambda node: distance(node, rnd_node))

def steer(from_node, to_node, extend_length=10.0):
    d = distance(from_node, to_node)
    if d < extend_length:
        return Node(to_node.x, to_node.y, from_node)
    theta = math.atan2(to_node.y - from_node.y, to_node.x - from_node.x)
    new_x = int(from_node.x + extend_length * math.cos(theta))
    new_y = int(from_node.y + extend_length * math.sin(theta))
    return Node(new_x, new_y, from_node)

def check_path(from_node, to_node, map_img):
    steps = int(distance(from_node, to_node))
    if steps <= 0:
        return is_free(int(from_node.x), int(from_node.y), map_img)
    for i in range(steps):
        x = int(from_node.x + (to_node.x - from_node.x) * i / steps)
        y = int(from_node.y + (to_node.y - from_node.y) * i / steps)
        if not is_free(x, y, map_img):
            return False
    if not is_free(int(to_node.x), int(to_node.y), map_img):
        return False
    return True


def nearest_free_pixel(px, map_img, max_radius=24):
    x0, y0 = int(px[0]), int(px[1])
    if is_free(x0, y0, map_img):
        return (x0, y0)

    h, w = map_img.shape[:2]
    best = None
    best_d2 = float("inf")
    for r in range(1, max_radius + 1):
        xmin = max(0, x0 - r)
        xmax = min(w - 1, x0 + r)
        ymin = max(0, y0 - r)
        ymax = min(h - 1, y0 + r)

        for y in range(ymin, ymax + 1):
            for x in range(xmin, xmax + 1):
                if x not in (xmin, xmax) and y not in (ymin, ymax):
                    continue
                if not is_free(x, y, map_img):
                    continue
                d2 = (x - x0) ** 2 + (y - y0) ** 2
                if d2 < best_d2:
                    best = (x, y)
                    best_d2 = d2
        if best is not None:
            return best

    return None

def rrt_planner(map_img, start_px, goal_px, max_iter=10000, goal_sample_rate=0.1, extend_length=5.0):
    start_node = Node(*start_px)
    goal_node = Node(*goal_px)
    nodes = [start_node]

    # Fast path: if start-goal line is already collision-free, use it directly.
    if is_free(start_node.x, start_node.y, map_img) and is_free(goal_node.x, goal_node.y, map_img):
        if check_path(start_node, goal_node, map_img):
            goal_node.parent = start_node
            return [(start_node.x, start_node.y), (goal_node.x, goal_node.y)], True

    reached_goal = False

    for _ in range(max_iter):
        if random.random() < goal_sample_rate:
            rnd_node = Node(goal_node.x, goal_node.y)
        else:
            rnd_node = Node(random.randint(0, map_img.shape[1] - 1),
                            random.randint(0, map_img.shape[0] - 1))
            if not is_free(rnd_node.x, rnd_node.y, map_img):
                continue

        nearest_node = nearest(nodes, rnd_node)
        new_node = steer(nearest_node, rnd_node, extend_length)

        if is_free(new_node.x, new_node.y, map_img) and check_path(nearest_node, new_node, map_img):
            nodes.append(new_node)

            if distance(new_node, goal_node) < extend_length:
                if check_path(new_node, goal_node, map_img):
                    goal_node.parent = new_node
                    nodes.append(goal_node)
                    reached_goal = True
                    break

    # If goal is not reached, still return a meaningful partial path by taking
    # the explored node closest to the goal instead of an arbitrary last node.
    if reached_goal:
        target_node = goal_node
    else:
        target_node = min(nodes, key=lambda n: math.hypot(n.x - goal_node.x, n.y - goal_node.y))

    # Trace path
    path = []
    node = target_node
    while node:
        path.append((node.x, node.y))
        node = node.parent
    return path[::-1], reached_goal

def rrt_pathfinder(start_world, goal_world, map_img, resolution, origin):
    img_height = map_img.shape[0]
    # === World to Map pixel conversion ===
    def world_to_map(x, y):
        dx = x - origin[0]
        dy = y - origin[1]
        map_x = int(dx / resolution)
        map_y = map_img.shape[0] - int(dy / resolution)  # OpenCV Y flip
        return (map_x, map_y)

    # === Map to World conversion ===
    def map_to_world_path(path_px):
        return [
            (origin[0] + px * resolution,
             origin[1] + (img_height - py) * resolution)
            for px, py in path_px
        ]
    
    start_px = world_to_map(*start_world)
    goal_px = world_to_map(*goal_world)

    start_px_free = nearest_free_pixel(start_px, map_img)
    goal_px_free = nearest_free_pixel(goal_px, map_img)

    if start_px_free is None:
        raise RuntimeError("RRT start is not near known free space")
    if goal_px_free is None:
        raise RuntimeError("RRT goal is not near known free space")

    start_px = start_px_free
    goal_px = goal_px_free

    path_px, reached_goal = rrt_planner(map_img, start_px, goal_px)

    # If no usable motion segment exists, report failure to caller.
    if len(path_px) < 2:
        raise RuntimeError("RRT failed to produce a valid path segment")

    path_world = map_to_world_path(path_px)

    return start_px, goal_px, path_px, path_world, reached_goal
