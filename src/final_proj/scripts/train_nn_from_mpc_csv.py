#!/usr/bin/env python3
"""
Train a feedforward NN from MPC-labeled data collected in empty.world.

Input CSV columns collected in empty.world:
x, y, theta, goal_x, goal_y, goal_theta, v_cmd, w_cmd

The model is trained on frame-invariant features derived from those columns:
dx_body, dy_body, heading_error, goal_heading_error, distance, bearing_error

Outputs:
- trained_model_ros.h5  (Keras native model)
- trained_model_ros.npz (weights/biases for backward compat)
- input_mean_ros.npy
- input_std_ros.npy
- model_manifest.txt
"""

import os
import numpy as np


def wrap_to_pi(a):
    return np.arctan2(np.sin(a), np.cos(a))


def build_relative_features(data):
    x = data[:, 0]
    y = data[:, 1]
    theta = data[:, 2]
    gx = data[:, 3]
    gy = data[:, 4]
    gtheta = data[:, 5]

    dx = gx - x
    dy = gy - y
    c = np.cos(theta)
    s = np.sin(theta)

    # Goal in the robot/body frame.  This removes dependence on the absolute
    # origin of empty.world, house.world, or world.world.
    dx_body = c * dx + s * dy
    dy_body = -s * dx + c * dy

    distance = np.hypot(dx, dy)
    bearing_error = wrap_to_pi(np.arctan2(dy, dx) - theta)
    goal_heading_error = wrap_to_pi(gtheta - theta)

    return np.column_stack([
        dx_body,
        dy_body,
        np.sin(bearing_error),
        np.cos(bearing_error),
        distance,
        goal_heading_error,
    ])


def main():
    try:
        import tensorflow as tf
    except Exception as exc:
        raise RuntimeError(
            "TensorFlow is required. Install with: pip3 install tensorflow"
        ) from exc

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.join(script_dir, "..")
    csv_path = os.path.join(project_root, "models", "datasets", "empty_world_mpc.csv")
    model_dir = os.path.join(project_root, "models")
    os.makedirs(model_dir, exist_ok=True)

    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    data = np.genfromtxt(csv_path, delimiter=",", skip_header=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[0] < 200:
        raise RuntimeError("Need at least 200 samples for stable NN fitting")

    x = build_relative_features(data)
    y = data[:, 6:8]

    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-6] = 1.0
    x_norm = (x - mean) / std

    # Build the same architecture: 6 -> 256 -> 256 -> 256 -> 256 -> 2
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(
            256, activation="relu", input_shape=(6,),
            kernel_regularizer=tf.keras.regularizers.l2(1e-5),
        ),
        tf.keras.layers.Dense(
            256, activation="relu",
            kernel_regularizer=tf.keras.regularizers.l2(1e-5),
        ),
        tf.keras.layers.Dense(
            256, activation="relu",
            kernel_regularizer=tf.keras.regularizers.l2(1e-5),
        ),
        tf.keras.layers.Dense(
            256, activation="relu",
            kernel_regularizer=tf.keras.regularizers.l2(1e-5),
        ),
        tf.keras.layers.Dense(2),  # linear output: [v, w]
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="mse",
    )

    model.summary()

    model.fit(
        x_norm, y,
        epochs=300,
        verbose=1,
        validation_split=0.1,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=30, restore_best_weights=True,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=15, min_lr=1e-6, verbose=1,
            ),
        ],
    )

    # --- Save outputs ---

    # Keras native format (preferred for loading with tf.keras)
    h5_path = os.path.join(model_dir, "trained_model_ros.h5")
    model.save(h5_path, save_format="h5")
    print(f"Saved Keras model to: {h5_path}")

    # Backward-compatible npz (raw weights for non-TF loading)
    weights = np.array([layer.get_weights()[0] for layer in model.layers], dtype=object)
    biases  = np.array([layer.get_weights()[1] for layer in model.layers], dtype=object)
    np.savez(os.path.join(model_dir, "trained_model_ros.npz"), weights=weights, biases=biases)

    np.save(os.path.join(model_dir, "input_mean_ros.npy"), mean)
    np.save(os.path.join(model_dir, "input_std_ros.npy"), std)

    manifest_path = os.path.join(model_dir, "model_manifest.txt")
    with open(manifest_path, "w") as fp:
        fp.write("data_world=empty.world\n")
        fp.write("label_source=tracking_mpc\n")
        fp.write("controller_type=feedforward_dnn\n")
        fp.write("feature_type=relative_body_goal_v1\n")
        fp.write("model_file=trained_model_ros.h5\n")
        fp.write(f"num_samples={data.shape[0]}\n")
        fp.write(f"x_range=[{data[:, 0].min():.3f},{data[:, 0].max():.3f}]\n")
        fp.write(f"y_range=[{data[:, 1].min():.3f},{data[:, 1].max():.3f}]\n")
        fp.write(f"goal_x_range=[{data[:, 3].min():.3f},{data[:, 3].max():.3f}]\n")
        fp.write(f"goal_y_range=[{data[:, 4].min():.3f},{data[:, 4].max():.3f}]\n")

    print("Training completed.")
    print(f"Saved model to: {os.path.join(model_dir, 'trained_model_ros.h5')}")
    print(f"Saved manifest to: {manifest_path}")


if __name__ == "__main__":
    main()
