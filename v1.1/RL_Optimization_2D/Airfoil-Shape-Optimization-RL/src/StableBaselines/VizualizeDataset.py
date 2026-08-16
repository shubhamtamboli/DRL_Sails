"""
VizualizeDataset.py
-------------------
Randomly samples CST weight rows from Dataset/CST_weights_as_rows.txt,
reconstructs the corresponding airfoil shapes, and displays them in a
2 x 5 grid of Matplotlib panels.

Run from src or StableBaselines:
    python StableBaselines/VizualizeDataset.py
    python VizualizeDataset.py
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np


# Add parent src directory to path so Shape_Parametrization imports work when
# this script is run directly from StableBaselines.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from Shape_Parametrization.airfoil_generator import generate_cst_airfoil


CST_DEGREE = 7
NUM_POINTS_PER_SURFACE = 50
NUM_SAMPLES = 10

DATASET_FILE = os.path.join(
    os.path.dirname(__file__),
    "Dataset",
    "CST_weights_as_rows.txt"
)


def load_cst_rows(dataset_file):
    """Loads CST weight rows as a 2D NumPy array."""
    if not os.path.isfile(dataset_file):
        raise FileNotFoundError(f"Dataset file not found: {dataset_file}")

    rows = np.loadtxt(dataset_file, dtype=np.float64)
    rows = np.atleast_2d(rows)

    expected_width = 2 * CST_DEGREE + 1
    if rows.shape[1] != expected_width:
        raise ValueError(
            f"Expected {expected_width} weights per row, got {rows.shape[1]}"
        )

    return rows


def sample_rows(rows, num_samples):
    """Samples rows without replacement when possible."""
    if len(rows) == 0:
        raise ValueError("Dataset contains no CST rows.")

    replace = len(rows) < num_samples
    indices = np.random.choice(len(rows), size=num_samples, replace=replace)
    return indices, rows[indices]


def split_weights(row):
    """Splits one flat CST row into upper and lower-free weights."""
    n_upper = CST_DEGREE + 1
    w_upper = row[:n_upper]
    w_lower_free = row[n_upper:]
    return w_upper, w_lower_free


def main():
    rows = load_cst_rows(DATASET_FILE)
    indices, sampled_rows = sample_rows(rows, NUM_SAMPLES)

    fig, axes = plt.subplots(2, 5, figsize=(16, 6), constrained_layout=True)
    fig.suptitle("Random CST Dataset Airfoils", fontsize=14)

    for ax, dataset_index, row in zip(axes.flat, indices, sampled_rows):
        w_upper, w_lower_free = split_weights(row)
        coords = generate_cst_airfoil(
            degree=CST_DEGREE,
            num_points_per_surface=NUM_POINTS_PER_SURFACE,
            upper_weights=w_upper,
            lower_weights_free=w_lower_free
        )

        ax.plot(coords[:, 0], coords[:, 1], color="tab:blue", linewidth=1.8)
        ax.scatter(coords[0, 0], coords[0, 1], color="tab:red", s=12, label="TE")
        ax.set_title(f"Row {dataset_index}", fontsize=10)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linewidth=0.4, alpha=0.5)
        ax.set_xlim(-0.02, 1.02)

        y_min = coords[:, 1].min()
        y_max = coords[:, 1].max()
        y_pad = max(0.02, 0.15 * (y_max - y_min))
        ax.set_ylim(y_min - y_pad, y_max + y_pad)

    plt.show()


if __name__ == "__main__":
    main()
