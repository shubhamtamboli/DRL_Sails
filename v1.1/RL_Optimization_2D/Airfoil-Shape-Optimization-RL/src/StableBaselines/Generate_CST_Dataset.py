"""
Generate_CST_Dataset.py
-----------------------
Generates CST_weights_as_rows.txt — the training dataset for the CST-parametrized
DRL airfoil optimization pipeline.

Each output row contains (2 * CST_DEGREE + 1) space-delimited float values:
    A_U0  A_U1  ...  A_Ud  A_L1  A_L2  ...  A_Ld

A_L0 is deliberately excluded from each row because it is always reconstructed
at runtime as -A_U0 (smooth leading-edge tangency constraint) inside
generate_cst_airfoil().

The script perturbs user-defined baseline CST weights, then applies a layered
set of validity checks that are more robust and dynamic than hard-coded
coordinate thresholds:

  Layer 1 — Weight-space sanity   : keeps weights within per-coefficient bounds
                                    derived from the physical dataset
  Layer 2 — Geometric reconstruction : decodes weights → coordinates via CST
  Layer 3 — Geometric validity    : checks thickness, monotonicity, self-intersection
  Layer 4 — Diversity filter      : rejects samples too close to existing ones
                                    (ensures a spread-out, non-repetitive dataset)
  Layer 5 (optional) — XFoil      : accepts only samples that converge in XFoil

Run once before training:
    python Generate_CST_Dataset.py
"""

import numpy as np
import os
import sys

# ---------------------------------------------------------------------------
# Path setup — keep original structure
# ---------------------------------------------------------------------------
SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC_DIR)

from Shape_Parametrization.airfoil_generator import generate_cst_airfoil


# ===========================================================================
# CONFIGURATION
# ===========================================================================

CST_DEGREE             = 7
NUM_POINTS_PER_SURFACE = 50
CST_COEFFICIENTS_FILE  = os.path.join(
    SRC_DIR,
    '2d_inverse_system',
    'cst_coefficients.txt'
)


def load_baseline_cst_weights(file_path):
    """
    Load baseline CST weights from cst_coefficients.txt.

    Expected file format:
        line 1: upper weights A_U0 ... A_U7
        line 2: lower weights A_L0 ... A_L7

    A_L0 is dependent, so it is skipped for BASELINE_LOWER_FREE.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Could not find CST coefficients file: {file_path}")

    with open(file_path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]

    if len(lines) < 2:
        raise ValueError(
            f"Expected at least 2 non-empty lines in CST coefficients file: {file_path}"
        )

    upper_weights = np.fromstring(lines[0], sep=',', dtype=np.float64)
    lower_weights = np.fromstring(lines[1], sep=',', dtype=np.float64)

    expected_count = CST_DEGREE + 1
    if len(upper_weights) != expected_count:
        raise ValueError(
            f"Expected {expected_count} upper CST weights, got {len(upper_weights)}"
        )
    if len(lower_weights) != expected_count:
        raise ValueError(
            f"Expected {expected_count} lower CST weights, got {len(lower_weights)}"
        )

    return upper_weights, lower_weights[1:].astype(np.float64)

# ---------------------------------------------------------------------------
# Baseline CST weights — define your starting airfoil here
# Upper: A_U0 ... A_U7   (length = CST_DEGREE + 1 = 8)
# Lower: A_L1 ... A_L7   (length = CST_DEGREE     = 7)
# ---------------------------------------------------------------------------
BASELINE_UPPER, BASELINE_LOWER_FREE = load_baseline_cst_weights(CST_COEFFICIENTS_FILE)

# ---------------------------------------------------------------------------
# Generation targets
# ---------------------------------------------------------------------------
TARGET_VALID_ENTRIES = 10000
MAX_ATTEMPTS         = 100000

# ---------------------------------------------------------------------------
# Perturbation schedule
# Each weight is perturbed by Gaussian noise with this std multiplied by the
# per-coefficient scale (see WEIGHT_SCALES below).
# A value of 1.0 means noise std = the natural variation seen in real data.
# Increase for more diversity; decrease for tighter clustering around baseline.
# ---------------------------------------------------------------------------
PERTURBATION_SCALE = 1.2   # slightly wider than natural data variation

# ---------------------------------------------------------------------------
# Per-coefficient perturbation scales
# Derived from std of CST fits to the Arrays_as_rows.txt dataset.
# These ensure each coefficient is perturbed proportionally to how much it
# naturally varies in real airfoil geometries — more robust than a single
# global perturbation magnitude.
# ---------------------------------------------------------------------------
UPPER_WEIGHT_STD = np.array(
    [0.0333, 0.0518, 0.0239, 0.0802, 0.0354, 0.0752, 0.0822, 0.1143],
    dtype=np.float64
)
LOWER_FREE_WEIGHT_STD = np.array(
    # A_L1  A_L2    A_L3    A_L4    A_L5    A_L6    A_L7
    [0.0222, 0.0584, 0.0547, 0.0356, 0.0351, 0.0868, 0.0784],
    dtype=np.float64
)

# ---------------------------------------------------------------------------
# Hard bounds for each coefficient (derived from dataset min/max with margin)
# These are the outer physical limits — samples outside are immediately rejected
# ---------------------------------------------------------------------------
UPPER_BOUNDS = {
    # (min, max) per coefficient index
    0: ( 0.01,  0.35),   # A_U0
    1: ( 0.05,  0.65),   # A_U1
    2: (-0.15,  0.15),   # A_U2
    3: ( 0.15,  1.00),   # A_U3
    4: (-0.30,  0.10),   # A_U4
    5: ( 0.10,  0.90),   # A_U5
    6: (-0.30,  0.55),   # A_U6
    7: (-0.30,  0.90),   # A_U7
}
LOWER_FREE_BOUNDS = {
    # (min, max) for free lower weights A_L1 ... A_L7 (index 0 = A_L1)
    0: (-0.20,  0.05),   # A_L1
    1: ( 0.05,  0.65),   # A_L2
    2: (-0.65, -0.10),   # A_L3
    3: ( 0.30,  0.65),   # A_L4
    4: (-0.45, -0.05),   # A_L5
    5: (-0.25,  0.60),   # A_L6
    6: (-0.40,  0.40),   # A_L7
}

# ---------------------------------------------------------------------------
# Geometric validity thresholds (dynamic, relative to chord = 1)
# ---------------------------------------------------------------------------
MIN_THICKNESS_RATIO    = 0.002   # minimum local thickness / chord away from LE/TE
MIN_CAMBER_SEPARATION  = 0.002   # upper z must exceed lower z at every x station
MAX_TE_THICKNESS       = 0.05    # trailing edge gap (z_upper - z_lower at x=1)
MIN_LEADING_EDGE_SLOPE = 0.001   # dz/dx near LE must be positive on upper surface

# ---------------------------------------------------------------------------
# Diversity filter
# Rejects a new sample if its L2 distance to ANY existing sample in weight
# space is below this threshold (prevents near-duplicate entries).
# Tune down if dataset generation is too slow.
# ---------------------------------------------------------------------------
MIN_DIVERSITY_DISTANCE = 0.02

# ---------------------------------------------------------------------------
# XFoil validation switch
# True  = validate with XFoil (slow, cleanest dataset)
# False = geometry checks only (fast, recommended for first run)
# ---------------------------------------------------------------------------
USE_XFOIL_VALIDATION = True
NEGATIVE_REWARD      = -50.0

# ---------------------------------------------------------------------------
# Output path
# ---------------------------------------------------------------------------
OUTPUT_FILE = os.path.join(
    os.path.dirname(__file__),
    'Dataset/CST_weights_as_rows.txt'
)


# ===========================================================================
# VALIDATION LAYERS
# ===========================================================================

def check_weight_bounds(w_upper, w_lower_free):
    """
    Layer 1 — Weight-space sanity check.
    Rejects samples with any coefficient outside its physical bound.
    Fast: no coordinate generation needed.
    """
    for i, val in enumerate(w_upper):
        lo, hi = UPPER_BOUNDS[i]
        if not (lo <= val <= hi):
            return False, f"A_U{i}={val:.4f} out of bounds [{lo}, {hi}]"

    for i, val in enumerate(w_lower_free):
        lo, hi = LOWER_FREE_BOUNDS[i]
        if not (lo <= val <= hi):
            return False, f"A_L{i+1}={val:.4f} out of bounds [{lo}, {hi}]"

    return True, "ok"


def decode_and_check_geometry(w_upper, w_lower_free):
    """
    Layer 2 + 3 — Decode CST weights to coordinates, then validate geometry.

    Checks performed:
      a) CST generation succeeds without error
      b) Upper surface z > 0 everywhere (no inverted upper surface)
      c) Lower surface z < 0 everywhere near mid-chord (avoids reflexed camber issues)
      d) Minimum local thickness at every chord station
      e) Upper z > lower z at every station (no self-intersection)
      f) Monotonic thickness distribution — avoids wavy/unrealistic profiles
      g) Leading edge has a positive slope on the upper surface
      h) Trailing edge gap within physical limits

    Returns:
    --------
    coords : np.array or None
    valid  : bool
    reason : str
    """
    try:
        coords = generate_cst_airfoil(
            degree                 = CST_DEGREE,
            num_points_per_surface = NUM_POINTS_PER_SURFACE,
            upper_weights          = w_upper,
            lower_weights_free     = w_lower_free
        )
    except Exception as e:
        return None, False, f"CST generation failed: {e}"

    # coords layout: TE(upper) → LE → TE(lower), shape (2*N-1, 2)
    # Split back into upper (reversed, LE→TE) and lower (LE→TE)
    N = NUM_POINTS_PER_SURFACE
    upper = coords[:N][::-1]    # now LE → TE
    lower = coords[N - 1:]      # LE → TE (shares LE point)

    z_upper = upper[:, 1]
    z_lower = lower[:, 1]
    x_vals  = upper[:, 0]       # same x for both surfaces (cosine-spaced)

    # (a) Upper surface must be positive except at LE and TE
    interior = slice(1, -1)
    if np.any(z_upper[interior] <= 0.0):
        return None, False, "Upper surface has non-positive z"

    # (b) Lower surface must be below zero in the main body (x = 0.05 to 0.95)
    #     Allow small positive values near LE and TE (reflexed trailing edge is ok)
    mid_mask = (x_vals > 0.10) & (x_vals < 0.85)
    if np.any(z_lower[mid_mask] > MIN_CAMBER_SEPARATION):
        return None, False, "Lower surface rises above zero in mid-chord"

    # (c) Local thickness away from LE/TE, where closed airfoils naturally approach zero
    thickness = z_upper - z_lower
    thickness_mask = (x_vals > 0.02) & (x_vals < 0.98)
    if np.any(thickness[thickness_mask] < MIN_THICKNESS_RATIO):
        return None, False, f"Minimum thickness {thickness[thickness_mask].min():.5f} below threshold"

    # (d) No self-intersection away from LE/TE, where the surfaces may meet exactly
    if np.any(z_upper[interior] <= z_lower[interior]):
        return None, False, "Self-intersection detected (upper z <= lower z)"

    # (e) Trailing edge gap check
    te_gap = abs(z_upper[-1] - z_lower[-1])
    if te_gap > MAX_TE_THICKNESS:
        return None, False, f"TE gap {te_gap:.4f} exceeds maximum {MAX_TE_THICKNESS}"

    # (f) Thickness distribution should not have more than 2 local maxima
    #     (avoids wavy/multi-humped profiles that are physically unrealistic)
    t_interior = thickness[1:-1]
    sign_changes = np.sum(np.diff(np.sign(np.diff(t_interior))) != 0)
    if sign_changes > 3:
        return None, False, f"Thickness distribution too wavy ({sign_changes} inflections)"

    # (g) Leading edge slope: upper surface z must increase initially
    le_slope = (z_upper[2] - z_upper[0]) / (x_vals[2] - x_vals[0] + 1e-9)
    if le_slope < MIN_LEADING_EDGE_SLOPE:
        return None, False, f"LE slope {le_slope:.5f} too shallow"

    # (h) Maximum camber must be positive (cambered airfoil, not inverted)
    camber = 0.5 * (z_upper + z_lower)
    if camber.max() < 0.0:
        return None, False, "Airfoil has negative camber throughout"

    return coords, True, "ok"


def check_diversity(w_new, existing_weights, min_distance):
    """
    Layer 4 — Diversity filter.
    Computes L2 distance from w_new to every existing sample.
    Rejects if any neighbour is closer than min_distance.

    Uses vectorised numpy for speed.
    """
    if len(existing_weights) == 0:
        return True

    existing = np.array(existing_weights)   # shape (M, n_weights)
    dists    = np.linalg.norm(existing - w_new, axis=1)
    return dists.min() > min_distance


def check_xfoil(coords):
    """
    Layer 5 (optional) — XFoil aerodynamic convergence check.
    Only called when USE_XFOIL_VALIDATION = True.
    """
    from CFD.Aerodynamics import Aerodynamics
    airfoil_name = 'cst_' + str(np.random.rand(1))[3:-1]
    airfoil      = Aerodynamics.Airfoil(coords, airfoil_name)
    L_by_D       = airfoil.get_L_by_D(Re=1e6)
    if L_by_D is None or L_by_D <= NEGATIVE_REWARD:
        return False, f"XFoil failed or L/D={L_by_D}"
    return True, f"L/D={L_by_D:.2f}"


# ===========================================================================
# PERTURBATION
# ===========================================================================

def perturb_weights(base_upper, base_lower_free, scale):
    """
    Generates a perturbed weight vector by adding independent Gaussian noise
    to each coefficient, scaled by the coefficient's natural std from the
    real dataset. This produces diverse but physically realistic variations.

    Parameters:
    -----------
    base_upper      : np.array - Baseline upper weights
    base_lower_free : np.array - Baseline lower free weights
    scale           : float    - Global multiplier on noise amplitude

    Returns:
    --------
    w_upper, w_lower_free : np.array - Perturbed weight vectors
    """
    noise_upper = np.random.randn(len(base_upper))      * UPPER_WEIGHT_STD      * scale
    noise_lower = np.random.randn(len(base_lower_free)) * LOWER_FREE_WEIGHT_STD * scale

    w_upper      = base_upper      + noise_upper
    w_lower_free = base_lower_free + noise_lower

    return w_upper.astype(np.float64), w_lower_free.astype(np.float64)


# ===========================================================================
# MAIN GENERATION LOOP
# ===========================================================================

def generate_dataset():

    n_upper      = CST_DEGREE + 1
    n_lower_free = CST_DEGREE
    n_weights    = n_upper + n_lower_free

    valid_rows   = []       # list of flat np.arrays, each length n_weights
    weight_cache = []       # list of same arrays, used for diversity checking

    total_attempts    = 0
    fail_bounds       = 0
    fail_geometry     = 0
    fail_diversity    = 0
    fail_xfoil        = 0

    print("\n" + "="*70)
    print("CST Weight Dataset Generator")
    print("="*70)
    print(f"CST degree             : {CST_DEGREE}")
    print(f"Weights per row        : {n_weights}  ({n_upper} upper + {n_lower_free} lower free)")
    print(f"Target valid entries   : {TARGET_VALID_ENTRIES}")
    print(f"Perturbation scale     : {PERTURBATION_SCALE}x natural std")
    print(f"Diversity min distance : {MIN_DIVERSITY_DISTANCE}")
    print(f"XFoil validation       : {'ON' if USE_XFOIL_VALIDATION else 'OFF'}")
    print(f"Output file            : {OUTPUT_FILE}")
    print("="*70)
    print(f"\nBaseline upper weights : {BASELINE_UPPER}")
    print(f"Baseline lower weights : {BASELINE_LOWER_FREE}")
    print("\nStarting generation...\n")

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    while len(valid_rows) < TARGET_VALID_ENTRIES and total_attempts < MAX_ATTEMPTS:

        total_attempts += 1

        # ---- Perturb baseline weights ----
        w_upper, w_lower_free = perturb_weights(
            BASELINE_UPPER, BASELINE_LOWER_FREE, PERTURBATION_SCALE
        )

        # ---- Layer 1: Weight bounds ----
        ok, reason = check_weight_bounds(w_upper, w_lower_free)
        if not ok:
            fail_bounds += 1
            continue

        # ---- Layer 2 + 3: Geometry ----
        coords, ok, reason = decode_and_check_geometry(w_upper, w_lower_free)
        if not ok:
            fail_geometry += 1
            continue

        # ---- Layer 4: Diversity ----
        w_flat = np.concatenate([w_upper, w_lower_free])
        if not check_diversity(w_flat, weight_cache, MIN_DIVERSITY_DISTANCE):
            fail_diversity += 1
            continue

        # ---- Layer 5 (optional): XFoil ----
        if USE_XFOIL_VALIDATION:
            ok, reason = check_xfoil(coords)
            if not ok:
                fail_xfoil += 1
                continue

        # ---- Accept ----
        valid_rows.append(w_flat)
        weight_cache.append(w_flat)

        count = len(valid_rows)
        if count % 500 == 0 or count == TARGET_VALID_ENTRIES:
            rate = count / total_attempts * 100
            print(f"  Valid: {count:5d}/{TARGET_VALID_ENTRIES} | "
                  f"Attempts: {total_attempts:6d} | "
                  f"Accept rate: {rate:5.1f}% | "
                  f"[bounds:{fail_bounds} geom:{fail_geometry} "
                  f"div:{fail_diversity} xfoil:{fail_xfoil}]")

    # ---- Write output ----
    print(f"\nSaving {len(valid_rows)} rows to:\n  {OUTPUT_FILE}")
    with open(OUTPUT_FILE, 'w') as f:
        for row in valid_rows:
            f.write(' '.join(f'{v:.10f}' for v in row) + '\n')

    print("\n" + "="*70)
    print("Dataset generation complete.")
    print(f"  Valid entries written    : {len(valid_rows)}")
    print(f"  Total attempts           : {total_attempts}")
    print(f"  Rejected (bounds)        : {fail_bounds}")
    print(f"  Rejected (geometry)      : {fail_geometry}")
    print(f"  Rejected (diversity)     : {fail_diversity}")
    if USE_XFOIL_VALIDATION:
        print(f"  Rejected (XFoil)         : {fail_xfoil}")
    print(f"  Final accept rate        : {len(valid_rows)/total_attempts*100:.1f}%")
    print("="*70 + "\n")


# ===========================================================================
# ENTRY POINT
# ===========================================================================

if __name__ == '__main__':
    generate_dataset()
