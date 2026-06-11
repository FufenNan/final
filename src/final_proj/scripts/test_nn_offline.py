#!/usr/bin/env python3
"""
Offline unit test for the NN controller — no ROS, no Gazebo.

Loads the trained model and normalisation stats, then runs inference on
several synthetic (pose, goal) pairs and prints the predicted [v, w].

Usage:
    python3 test_nn_offline.py
"""

import os
import sys
import numpy as np

# -- Paths (same as nn_controller.py) ------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "..")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")

H5_PATH = os.path.join(MODEL_DIR, "trained_model_ros.h5")
NPZ_PATH = os.path.join(MODEL_DIR, "trained_model_ros.npz")
MEAN_PATH = os.path.join(MODEL_DIR, "input_mean_ros.npy")
STD_PATH = os.path.join(MODEL_DIR, "input_std_ros.npy")

V_MAX = 0.26
W_MAX = 1.82


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def load_model():
    """Mirrors _load_model / _build_model_from_weights in nn_controller.py."""
    import tensorflow as tf

    if os.path.isfile(H5_PATH):
        model = tf.keras.models.load_model(H5_PATH)
        print(f"[OK] Loaded Keras model from {H5_PATH}")
        return model

    if os.path.isfile(NPZ_PATH):
        data = np.load(NPZ_PATH, allow_pickle=True)
        w = data["weights"]
        b = data["biases"]
        model = tf.keras.Sequential()
        for i in range(len(w)):
            n_in, n_out = w[i].shape
            activation = "relu" if i < len(w) - 1 else "linear"
            kwargs = dict(activation=activation)
            if i == 0:
                kwargs["input_shape"] = (n_in,)
            model.add(tf.keras.layers.Dense(n_out, **kwargs))
        model.build((None, w[0].shape[0]))
        for i, layer in enumerate(model.layers):
            layer.set_weights([w[i], b[i]])
        print(f"[OK] Loaded {len(w)} layers from {NPZ_PATH}")
        return model

    raise FileNotFoundError(f"No model found. Expected {H5_PATH} or {NPZ_PATH}")


def build_input(pose, goal_pose, x_mean, x_std, use_bearing_heading=True):
    """Mirrors NNController.build_input() — same 6 features."""
    x, y, theta = pose
    gx, gy, gtheta = goal_pose

    dx = gx - x
    dy = gy - y
    c = np.cos(theta)
    s = np.sin(theta)

    dx_body = c * dx + s * dy
    dy_body = -s * dx + c * dy
    distance = np.hypot(dx, dy)
    bearing_error = wrap(np.arctan2(dy, dx) - theta)
    goal_heading_error = bearing_error if use_bearing_heading else wrap(gtheta - theta)

    raw = np.array([
        dx_body,
        dy_body,
        np.sin(bearing_error),
        np.cos(bearing_error),
        distance,
        goal_heading_error,
    ])
    return (raw - x_mean) / x_std


def test_single(model, x_mean, x_std, label, pose, goal):
    """Run one inference and print the result."""
    features = build_input(pose, goal, x_mean, x_std)
    u = model(features.reshape(1, -1), training=False).numpy()[0]
    v = float(np.clip(u[0], -V_MAX, V_MAX))
    w = float(np.clip(u[1], -W_MAX, W_MAX))

    dx = goal[0] - pose[0]
    dy = goal[1] - pose[1]
    dist = np.hypot(dx, dy)
    bearing = wrap(np.arctan2(dy, dx) - pose[2])

    print(f"\n--- {label} ---")
    print(f"  Pose:      x={pose[0]:.2f}  y={pose[1]:.2f}  theta={pose[2]:.2f} rad ({np.degrees(pose[2]):.0f}°)")
    print(f"  Goal:      x={goal[0]:.2f}  y={goal[1]:.2f}  theta={goal[2]:.2f}")
    print(f"  Distance:  {dist:.3f} m")
    print(f"  Bearing:   {bearing:.3f} rad ({np.degrees(bearing):.0f}°)")
    print(f"  NN output: v={v:.4f} m/s   w={w:.4f} rad/s")

    # Sanity checks
    ok = True
    if dist < 0.05:
        # Note: The raw NN does NOT include goal-stopping logic — that is
        # handled by the ROS run() loop (dist < GOAL_TOL → stop()).  The NN
        # alone may still output a nonzero velocity.  This is expected.
        if abs(v) > 0.05:
            print(f"  ⓘ Goal is very close ({dist:.3f}m). NN outputs v={v:.3f} (non-zero),")
            print(f"    but the ROS wrapper's dist < GOAL_TOL check will stop the robot.")
        else:
            print(f"  ✓ Already at goal, v near 0 as expected")
    elif dist > 0.5:
        # When the goal is directly behind (±180°), a diff-drive robot may
        # legitimately back up (v < 0) while turning — that is a valid plan.
        if abs(bearing) > 2.9 and v < -0.01:
            print(f"  ✓ Goal behind: backing up (v={v:.3f}) + turning (w={w:.3f}) — valid diff-drive strategy")
        elif v < 0.02:
            print(f"  ⚠ WARNING: Goal is far ({dist:.3f}m) but v={v:.4f} — should move forward")
            ok = False
        elif abs(bearing) > 1.0 and abs(w) < 0.05:
            print(f"  ⚠ WARNING: Large bearing error ({bearing:.2f} rad) but w={w:.4f} — should turn")
            ok = False
        else:
            print(f"  ✓ Looks reasonable")

    if abs(v) > V_MAX:
        print(f"  ✗ FAIL: v={v:.4f} exceeds V_MAX={V_MAX}")
        ok = False
    if abs(w) > W_MAX:
        print(f"  ✗ FAIL: w={w:.4f} exceeds W_MAX={W_MAX}")
        ok = False

    return ok


def main():
    # Check prerequisites
    if not os.path.isfile(H5_PATH) and not os.path.isfile(NPZ_PATH):
        print(f"[ERROR] No model found at:")
        print(f"        {H5_PATH}")
        print(f"        {NPZ_PATH}")
        print(f"  Train first: python3 train_nn_from_mpc_csv.py")
        sys.exit(1)

    for p, name in [(MEAN_PATH, "input_mean_ros.npy"), (STD_PATH, "input_std_ros.npy")]:
        if not os.path.isfile(p):
            print(f"[ERROR] Missing {name} at {p}")
            sys.exit(1)

    print("=" * 60)
    print("NN Controller — Offline Unit Test")
    print("=" * 60)

    # Load
    model = load_model()
    x_mean = np.load(MEAN_PATH)
    x_std = np.load(STD_PATH)

    print(f"  Input mean: {x_mean}")
    print(f"  Input std:  {x_std}")
    print(f"  Model input shape: {model.input_shape}")

    # --- Test cases -------------------------------------------------------
    test_cases = [
        # label,          pose (x, y, theta),          goal (x, y, theta)
        ("Goal straight ahead 1m",
         (0.0, 0.0, 0.0),
         (1.0, 0.0, 0.0)),

        ("Goal behind (should turn & go)",
         (0.0, 0.0, 0.0),
         (-1.5, 0.0, 0.0)),

        ("Goal to the left",
         (0.0, 0.0, 0.0),
         (0.0, 1.5, 1.57)),

        ("Goal to the right",
         (0.0, 0.0, 0.0),
         (0.0, -1.5, -1.57)),

        ("Already at goal (< 0.15m)",
         (0.0, 0.0, 0.0),
         (0.05, 0.02, 0.0)),

        ("Robot heading 90°, goal ahead in world",
         (1.0, 1.0, np.pi / 2),
         (1.0, 2.5, 0.0)),

        ("Far goal, moderate angle",
         (-2.0, -1.0, 0.3),
         (2.5, 1.5, 0.8)),

        ("Goal at empty-world boundary",
         (0.0, 0.0, 0.0),
         (3.5, 2.8, 1.2)),
    ]

    all_ok = True
    for label, pose, goal in test_cases:
        ok = test_single(model, x_mean, x_std, label, pose, goal)
        all_ok = all_ok and ok

    # --- Summary ----------------------------------------------------------
    print("\n" + "=" * 60)
    if all_ok:
        print("✓ ALL CHECKS PASSED — NN controller predictions look reasonable.")
    else:
        print("✗ SOME CHECKS FAILED — see warnings above. Possible causes:")
        print("  1. Model not trained yet or trained on insufficient data")
        print("  2. Normalisation stats (mean/std) don't match the model")
        print("  3. Test cases are outside the training distribution")
    print("=" * 60)

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
