#!/usr/bin/env python3
"""
Train NN controller from one or more MPC-labeled CSV datasets.

Usage:
    # Train on a single world
    python3 train_nn_combined.py --csvs models/datasets/house_world_mpc.csv --name house

    # Train on merged house + world data
    python3 train_nn_combined.py --csvs models/datasets/house_world_mpc.csv,models/datasets/world_world_mpc.csv --name combined

    # Train on all three (empty + house + world)
    python3 train_nn_combined.py --csvs models/datasets/empty_world_mpc.csv,models/datasets/house_world_mpc.csv,models/datasets/world_world_mpc.csv --name all

Outputs:
    models/trained_model_{name}.h5
    models/trained_model_{name}.npz
    models/input_mean_{name}.npy
    models/input_std_{name}.npy
    models/model_manifest_{name}.txt
"""

import argparse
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
    parser = argparse.ArgumentParser(description="Train NN controller from MPC CSV data.")
    parser.add_argument("--csvs", required=True,
                        help="Comma-separated list of CSV files to merge for training.")
    parser.add_argument("--name", required=True,
                        help="Model name suffix (e.g., 'house', 'world', 'combined', 'all').")
    parser.add_argument("--epochs", type=int, default=300,
                        help="Max training epochs (default 300).")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Initial learning rate (default 1e-3).")
    args = parser.parse_args()

    try:
        import tensorflow as tf
    except Exception as exc:
        raise RuntimeError("TensorFlow required. Install with: pip3 install tensorflow") from exc

    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.join(script_dir, "..")
    model_dir = os.path.join(project_root, "models")
    os.makedirs(model_dir, exist_ok=True)

    csv_paths = [p.strip() for p in args.csvs.split(",")]

    # --- Load and merge data ---
    all_data = []
    for csv_path in csv_paths:
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"Dataset not found: {csv_path}")
        data = np.genfromtxt(csv_path, delimiter=",", skip_header=1)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        print(f"Loaded {data.shape[0]} samples from {csv_path}")
        all_data.append(data)

    data = np.vstack(all_data)
    print(f"Total merged samples: {data.shape[0]}")

    if data.shape[0] < 500:
        raise RuntimeError(f"Need at least 500 samples for stable NN fitting, got {data.shape[0]}")

    # --- Feature engineering ---
    x_raw = build_relative_features(data)
    y = data[:, 6:8]

    mean = x_raw.mean(axis=0)
    std = x_raw.std(axis=0)
    std[std < 1e-6] = 1.0
    x_norm = (x_raw - mean) / std

    # --- Build model ---
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(256, activation="relu", input_shape=(6,),
                              kernel_regularizer=tf.keras.regularizers.l2(1e-5)),
        tf.keras.layers.Dense(256, activation="relu",
                              kernel_regularizer=tf.keras.regularizers.l2(1e-5)),
        tf.keras.layers.Dense(256, activation="relu",
                              kernel_regularizer=tf.keras.regularizers.l2(1e-5)),
        tf.keras.layers.Dense(256, activation="relu",
                              kernel_regularizer=tf.keras.regularizers.l2(1e-5)),
        tf.keras.layers.Dense(2),  # linear output: [v, w]
    ])

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr), loss="mse")
    model.summary()

    # Save loss history for report
    csv_logger = tf.keras.callbacks.CSVLogger(
        os.path.join(model_dir, f"training_history_{args.name}.csv")
    )

    model.fit(
        x_norm, y,
        epochs=args.epochs,
        verbose=1,
        validation_split=0.1,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=30, restore_best_weights=True,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=15, min_lr=1e-6, verbose=1,
            ),
            csv_logger,
        ],
    )

    # --- Save outputs ---
    h5_path = os.path.join(model_dir, f"trained_model_{args.name}.h5")
    model.save(h5_path, save_format="h5")
    print(f"Saved Keras model to: {h5_path}")

    weights = np.array([layer.get_weights()[0] for layer in model.layers], dtype=object)
    biases = np.array([layer.get_weights()[1] for layer in model.layers], dtype=object)
    npz_path = os.path.join(model_dir, f"trained_model_{args.name}.npz")
    np.savez(npz_path, weights=weights, biases=biases)

    np.save(os.path.join(model_dir, f"input_mean_{args.name}.npy"), mean)
    np.save(os.path.join(model_dir, f"input_std_{args.name}.npy"), std)

    manifest_path = os.path.join(model_dir, f"model_manifest_{args.name}.txt")
    with open(manifest_path, "w") as fp:
        fp.write(f"data_sources={','.join(csv_paths)}\n")
        fp.write("label_source=tracking_mpc\n")
        fp.write("controller_type=feedforward_dnn\n")
        fp.write("feature_type=relative_body_goal_v1\n")
        fp.write(f"model_file=trained_model_{args.name}.h5\n")
        fp.write(f"num_samples={data.shape[0]}\n")
        fp.write(f"x_range=[{data[:, 0].min():.3f},{data[:, 0].max():.3f}]\n")
        fp.write(f"y_range=[{data[:, 1].min():.3f},{data[:, 1].max():.3f}]\n")
        fp.write(f"goal_x_range=[{data[:, 3].min():.3f},{data[:, 3].max():.3f}]\n")
        fp.write(f"goal_y_range=[{data[:, 4].min():.3f},{data[:, 4].max():.3f}]\n")
        for src in csv_paths:
            fp.write(f"source_file={src}\n")

    print(f"\nTraining complete. Model saved as '{args.name}'.")
    print(f"  h5:   {h5_path}")
    print(f"  npz:  {npz_path}")
    print(f"  mean: {os.path.join(model_dir, f'input_mean_{args.name}.npy')}")
    print(f"  std:  {os.path.join(model_dir, f'input_std_{args.name}.npy')}")
    print(f"  history: {os.path.join(model_dir, f'training_history_{args.name}.csv')}")


if __name__ == "__main__":
    main()
