"""
Generate_CST_Dataset.py
-----------------------
Generates Wing_design_vectors_as_rows.txt for the OpenVSP/VSPAERO DRL wing
optimization pipeline.

Each output row follows the shared schema in CFD/Aerodynamics/Aerodynamics.py:

    semi_span semi_area taper sweep root_incidence tip_twist
    section_0_upper_CST section_0_lower_CST
    section_1_upper_CST section_1_lower_CST
    ...

With the default configuration this is a 54-value vector:
    6 geometry variables + 4 sections * 2 surfaces * 6 CST coefficients

Run once before training:
    python Generate_CST_Dataset.py
"""

import os
import sys

import numpy as np
from tqdm import tqdm


SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC_DIR)

from CFD.Aerodynamics import Aerodynamics


# ===========================================================================
# CONFIGURATION
# ===========================================================================

TARGET_VALID_ENTRIES = 100
MAX_ATTEMPTS = 200

# Fast mode validates bounds only. Turn this on if you want the dataset to
# contain only designs that produce a VSPAERO result, but expect it to be slow.
USE_VSPAERO_VALIDATION = True

MIN_DIVERSITY_DISTANCE = 0.025
OUTPUT_FILE = os.path.join(
    os.path.dirname(__file__),
    "Dataset",
    "Wing_design_vectors_as_rows.txt",
)

BASELINE_DESIGN_VECTOR = Aerodynamics.wing_design_to_vector(
    Aerodynamics.default_wing_design()
)
NUM_SECTIONS = Aerodynamics.infer_num_sections_from_vector(BASELINE_DESIGN_VECTOR)
DESIGN_VECTOR_SIZE = Aerodynamics.design_vector_size(NUM_SECTIONS)
LOW_BOUNDS, HIGH_BOUNDS = Aerodynamics.get_design_bounds(NUM_SECTIONS)
ACTION_SCALE_VECTOR = Aerodynamics.get_action_scale_vector(multiplier=1.0, num_sections=NUM_SECTIONS)

# Dataset perturbations are intentionally wider than a single PPO step so reset
# states cover a useful neighbourhood around the rectangular baseline.
PERTURBATION_STD = ACTION_SCALE_VECTOR * 8.0


def check_diversity(w_new, existing_weights, min_distance):
    if len(existing_weights) == 0:
        return True

    existing = np.array(existing_weights)
    dists = np.linalg.norm(existing - w_new, axis=1)
    return dists.min() > min_distance


def perturb_design_vector(rng):
    candidate = BASELINE_DESIGN_VECTOR + rng.normal(
        loc=0.0,
        scale=PERTURBATION_STD,
        size=DESIGN_VECTOR_SIZE,
    ).astype(np.float32)
    return Aerodynamics.clip_design_vector(candidate, num_sections=NUM_SECTIONS)


def validate_design_vector(candidate):
    try:
        design = Aerodynamics.vector_to_wing_design(candidate)
    except ValueError as exc:
        return False, str(exc)

    ok, reason = Aerodynamics.validate_wing_design(design)
    if not ok:
        return False, reason

    if USE_VSPAERO_VALIDATION:
        properties = Aerodynamics.evaluate_wing_design(candidate)
        if properties is None:
            return False, "VSPAERO failed"

    return True, "ok"


def generate_dataset():
    rng = np.random.default_rng(12345)

    valid_rows = []
    diversity_cache = []

    total_attempts = 0
    fail_validation = 0
    fail_diversity = 0

    print("\n" + "=" * 70)
    print("VSP Wing Design Dataset Generator")
    print("=" * 70)
    print(f"Design variables        : {DESIGN_VECTOR_SIZE}")
    print(f"Geometry variables      : {len(Aerodynamics.GEOMETRY_VARIABLES)}")
    print(f"CST sections            : {NUM_SECTIONS}")
    print(f"CST degree              : {Aerodynamics.CST_DEGREE}")
    print(f"Target valid entries    : {TARGET_VALID_ENTRIES}")
    print(f"VSPAERO validation      : {'ON' if USE_VSPAERO_VALIDATION else 'OFF'}")
    print(f"Output file             : {OUTPUT_FILE}")
    print("=" * 70)
    print("\nStarting generation...\n")

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

    with tqdm(total=MAX_ATTEMPTS, desc="Generating dataset", unit="attempt") as pbar:
        while len(valid_rows) < TARGET_VALID_ENTRIES and total_attempts < MAX_ATTEMPTS:
            total_attempts += 1
            candidate = perturb_design_vector(rng)

            ok, reason = validate_design_vector(candidate)
            if not ok:
                fail_validation += 1
                pbar.update(1)
                pbar.set_postfix({
                    "valid": len(valid_rows),
                    "accept_rate": f"{len(valid_rows)/total_attempts*100:.1f}%"
                })
                continue

            if not check_diversity(candidate, diversity_cache, MIN_DIVERSITY_DISTANCE):
                fail_diversity += 1
                pbar.update(1)
                pbar.set_postfix({
                    "valid": len(valid_rows),
                    "accept_rate": f"{len(valid_rows)/total_attempts*100:.1f}%"
                })
                continue

            valid_rows.append(candidate)
            diversity_cache.append(candidate)

            pbar.update(1)
            pbar.set_postfix({
                "valid": len(valid_rows),
                "accept_rate": f"{len(valid_rows)/total_attempts*100:.1f}%"
            })

    print(f"\nSaving {len(valid_rows)} rows to:\n  {OUTPUT_FILE}")
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for row in valid_rows:
            f.write(" ".join(f"{v:.10f}" for v in row) + "\n")

    print("\n" + "=" * 70)
    print("Dataset generation complete.")
    print(f"  Valid entries written : {len(valid_rows)}")
    print(f"  Total attempts        : {total_attempts}")
    print(f"  Rejected validation   : {fail_validation}")
    print(f"  Rejected diversity    : {fail_diversity}")
    if total_attempts:
        print(f"  Final accept rate     : {len(valid_rows) / total_attempts * 100:.1f}%")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    generate_dataset()
