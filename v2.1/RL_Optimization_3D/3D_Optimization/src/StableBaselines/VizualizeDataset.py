"""
VizualizeDataset.py
-------------------
Randomly samples wing design vectors from Dataset/Wing_design_vectors_as_rows.txt
and visualizes the planform plus spanwise CST airfoil sections.

Run from src or StableBaselines:
    python StableBaselines/VizualizeDataset.py
    python VizualizeDataset.py
"""

import os
import sys
from math import comb

import matplotlib.pyplot as plt
import numpy as np


# Add parent src directory to path so project modules import correctly when
# this script is run directly from StableBaselines.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from CFD.Aerodynamics import Aerodynamics


# =============================================================================
# USER CONFIGURATION
# =============================================================================

# Dataset file containing flat wing design vectors.
DATASET_FILE = os.path.join(
    os.path.dirname(__file__),
    "Dataset",
    "Wing_design_vectors_as_rows.txt",
)

# Number of random dataset rows to visualize.
NUM_SAMPLES = 6

# Number of x locations used to draw each CST airfoil section.
AIRFOIL_POINTS = 120

# Random seed for repeatable sampling; set to None for fresh samples each run.
RANDOM_SEED = None


def load_design_rows(dataset_file):
    """Loads wing design-vector rows as a 2D NumPy array."""
    if not os.path.isfile(dataset_file):
        raise FileNotFoundError(f"Dataset file not found: {dataset_file}")

    rows = np.loadtxt(dataset_file, dtype=np.float64)
    rows = np.atleast_2d(rows)

    for row in rows:
        Aerodynamics.infer_num_sections_from_vector(row)

    return rows


def sample_rows(rows, num_samples, seed=None):
    """Samples rows without replacement when possible."""
    if len(rows) == 0:
        raise ValueError("Dataset contains no wing design rows.")

    rng = np.random.default_rng(seed)
    replace = len(rows) < num_samples
    indices = rng.choice(len(rows), size=num_samples, replace=replace)
    return indices, rows[indices]


def evaluate_cst_surface(weights, x_values):
    """Evaluates an OpenVSP-style CST surface without requiring SciPy."""
    weights = np.asarray(weights, dtype=np.float64)
    degree = len(weights) - 1
    class_shape = np.sqrt(x_values) * (1.0 - x_values)
    shape = np.zeros_like(x_values, dtype=np.float64)

    for i, weight in enumerate(weights):
        bernstein = comb(degree, i) * (x_values ** i) * ((1.0 - x_values) ** (degree - i))
        shape += weight * bernstein

    return class_shape * shape


def section_airfoil_coordinates(section, num_points):
    """Returns upper/lower coordinate arrays for one OpenVSP CST section."""
    x = np.linspace(0.0, 1.0, num_points)
    upper = np.column_stack((x, evaluate_cst_surface(section["upper"], x)))
    lower = np.column_stack((x, evaluate_cst_surface(section["lower"], x)))
    return upper, lower


def planform_coordinates(design):
    """Returns semi-wing leading/trailing edge coordinates in span-chord space."""
    semi_span = float(design["semi_span"])
    semi_area = float(design["semi_area"])
    taper = float(design["taper"])
    sweep = float(design["sweep"])

    root_chord = 2.0 * semi_area / (semi_span * (1.0 + taper))
    tip_chord = taper * root_chord
    tip_le_x = semi_span * np.tan(np.deg2rad(sweep))

    leading_edge = np.array([[0.0, 0.0], [tip_le_x, semi_span]])
    trailing_edge = np.array([[root_chord, 0.0], [tip_le_x + tip_chord, semi_span]])
    outline = np.array(
        [
            [0.0, 0.0],
            [tip_le_x, semi_span],
            [tip_le_x + tip_chord, semi_span],
            [root_chord, 0.0],
            [0.0, 0.0],
        ]
    )
    return leading_edge, trailing_edge, outline, root_chord, tip_chord


def section_span_locations(design):
    """Returns normalized and dimensional span locations for all CST sections."""
    num_sections = len(design["sections"])
    fractions = np.linspace(0.0, 1.0, num_sections)
    spans = fractions * float(design["semi_span"])
    return fractions, spans


def plot_design(fig, grid_cell, dataset_index, row):
    """Plots one sampled wing design into a nested grid cell."""
    design = Aerodynamics.vector_to_wing_design(row)
    num_sections = len(design["sections"])

    subgrid = grid_cell.subgridspec(2, 1, height_ratios=[1.0, 1.25], hspace=0.35)
    ax_plan = fig.add_subplot(subgrid[0])
    ax_sections = fig.add_subplot(subgrid[1])

    leading_edge, trailing_edge, outline, root_chord, tip_chord = planform_coordinates(design)
    fractions, spans = section_span_locations(design)

    ax_plan.plot(outline[:, 0], outline[:, 1], color="black", linewidth=1.4)
    ax_plan.plot(leading_edge[:, 0], leading_edge[:, 1], color="tab:blue", linewidth=1.0)
    ax_plan.plot(trailing_edge[:, 0], trailing_edge[:, 1], color="tab:red", linewidth=1.0)

    for fraction, span in zip(fractions, spans):
        chord = root_chord + fraction * (tip_chord - root_chord)
        le_x = span * np.tan(np.deg2rad(float(design["sweep"])))
        ax_plan.plot([le_x, le_x + chord], [span, span], color="0.55", linewidth=0.8)

    ax_plan.set_title(
        f"Row {dataset_index} | sections={num_sections} | "
        f"S={design['semi_area']:.2f}, b/2={design['semi_span']:.2f}, taper={design['taper']:.2f}",
        fontsize=9,
    )
    ax_plan.set_xlabel("x")
    ax_plan.set_ylabel("semi-span")
    ax_plan.set_aspect("equal", adjustable="box")
    ax_plan.grid(True, linewidth=0.35, alpha=0.45)

    colors = plt.cm.viridis(np.linspace(0.1, 0.9, num_sections))
    for section_index, (section, color) in enumerate(zip(design["sections"], colors)):
        upper, lower = section_airfoil_coordinates(section, AIRFOIL_POINTS)
        z_offset = section_index * 0.28
        ax_sections.plot(upper[:, 0], upper[:, 1] + z_offset, color=color, linewidth=1.3)
        ax_sections.plot(lower[:, 0], lower[:, 1] + z_offset, color=color, linewidth=1.3)
        ax_sections.text(
            1.03,
            z_offset,
            section["name"],
            fontsize=8,
            va="center",
            color=color,
        )

    ax_sections.set_title(
        f"Airfoil sections | root incidence={design['root_incidence']:.2f}, tip twist={design['tip_twist']:.2f}",
        fontsize=9,
    )
    ax_sections.set_xlabel("x/chord")
    ax_sections.set_ylabel("stacked z")
    ax_sections.set_xlim(-0.02, 1.18)
    ax_sections.grid(True, linewidth=0.35, alpha=0.45)


def main():
    rows = load_design_rows(DATASET_FILE)
    indices, sampled_rows = sample_rows(rows, NUM_SAMPLES, RANDOM_SEED)

    cols = min(3, NUM_SAMPLES)
    rows_count = int(np.ceil(NUM_SAMPLES / cols))
    fig = plt.figure(figsize=(6.2 * cols, 5.2 * rows_count), constrained_layout=True)
    grid = fig.add_gridspec(rows_count, cols)
    fig.suptitle("Random VSP Wing Design Dataset Samples", fontsize=14)

    for plot_index, (dataset_index, row) in enumerate(zip(indices, sampled_rows)):
        row_index = plot_index // cols
        col_index = plot_index % cols
        plot_design(fig, grid[row_index, col_index], dataset_index, row)

    plt.show()


if __name__ == "__main__":
    main()
