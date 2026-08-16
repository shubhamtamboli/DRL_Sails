"""
Diagnostic script to analyze the CST dataset and XFoil convergence behavior.
This helps identify why the agent learned a risk-averse policy.
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from CFD.Aerodynamics import Aerodynamics
from Shape_Parametrization.airfoil_generator import generate_cst_airfoil

# Configuration (must match Train_PPO.py)
CST_DEGREE = 7
NUM_POINTS_PER_SURFACE = 50
DATASET_PATH = os.path.join(os.path.dirname(__file__), 'Dataset', 'CST_weights_as_rows.txt')

print("\n" + "="*80)
print("DIAGNOSING TRAINING ENVIRONMENT")
print("="*80 + "\n")

# Load dataset
print(f"Loading dataset from: {DATASET_PATH}")
with open(DATASET_PATH, 'r') as f:
    lines = f.readlines()

print(f"Total airfoils in dataset: {len(lines)}\n")

# Evaluate L/D for all airfoils and check XFoil convergence rate
L_by_D_values = []
convergence_failures = 0
cst_generation_failures = 0

for i, line in enumerate(lines):
    weights = np.fromstring(line, dtype=float, sep=' ')
    
    w_upper = weights[:CST_DEGREE + 1]
    w_lower_free = weights[CST_DEGREE + 1:]
    
    # Try to generate airfoil and evaluate
    try:
        airfoil_coordinates = generate_cst_airfoil(
            degree                 = CST_DEGREE,
            num_points_per_surface = NUM_POINTS_PER_SURFACE,
            upper_weights          = w_upper,
            lower_weights_free     = w_lower_free
        )
        
        # Evaluate L/D
        airfoil_name = f'air_{i}'
        airfoil = Aerodynamics.Airfoil(airfoil_coordinates, airfoil_name)
        L_by_D = airfoil.get_L_by_D(Re=1e6)
        
        if L_by_D is None:
            convergence_failures += 1
            L_by_D_values.append(-100.0)  # Simulate the NEGATIVE_REWARD
            status = "CONVERGENCE FAILURE"
        else:
            L_by_D_values.append(float(L_by_D))
            status = f"L/D = {L_by_D:.2f}"
    
    except Exception as e:
        cst_generation_failures += 1
        L_by_D_values.append(-100.0)  # Simulate the NEGATIVE_REWARD
        status = f"CST GENERATION ERROR: {str(e)[:30]}"
    
    if (i + 1) % 100 == 0:
        print(f"Processed {i+1}/{len(lines)} airfoils... {status}")

L_by_D_values = np.array(L_by_D_values)

print("\n" + "="*80)
print("ANALYSIS RESULTS")
print("="*80 + "\n")

# Statistics
valid_L_by_D = L_by_D_values[L_by_D_values > -50]  # Exclude -100 penalties
failed_evaluations = np.sum(L_by_D_values <= -50)

print(f"Total airfoils:              {len(L_by_D_values)}")
print(f"Successful evaluations:      {len(valid_L_by_D)}")
print(f"XFoil convergence failures:  {convergence_failures}")
print(f"CST generation failures:     {cst_generation_failures}")
print(f"Total failures:              {failed_evaluations}")
print(f"Failure rate:                {100.0 * failed_evaluations / len(L_by_D_values):.1f}%\n")

if len(valid_L_by_D) > 0:
    print("L/D STATISTICS (successful evaluations only):")
    print(f"  Min:    {np.min(valid_L_by_D):7.2f}")
    print(f"  Max:    {np.max(valid_L_by_D):7.2f}")
    print(f"  Mean:   {np.mean(valid_L_by_D):7.2f}")
    print(f"  Median: {np.median(valid_L_by_D):7.2f}")
    print(f"  Stdev:  {np.std(valid_L_by_D):7.2f}\n")

print("INTERPRETATION FOR RL TRAINING:")
print("-" * 80)

failure_rate = 100.0 * failed_evaluations / len(L_by_D_values)
if failure_rate > 20:
    print(f"⚠️  CRITICAL: {failure_rate:.1f}% failure rate is TOO HIGH!")
    print("   The agent sees -100 reward frequently, learning to avoid actions.")
    print("   → SOLUTION: Loosen CST constraints, increase a_scaling, or relax action bounds.")
elif failure_rate > 5:
    print(f"⚠️  WARNING: {failure_rate:.1f}% failure rate is concerning.")
    print("   The agent may be overly risk-averse from frequent -100 penalties.")
else:
    print(f"✓ Failure rate {failure_rate:.1f}% is acceptable.")

if len(valid_L_by_D) > 0:
    reward_range = np.max(valid_L_by_D) - np.min(valid_L_by_D)
    print(f"\nReward range: {reward_range:.2f} (min to max L/D)")
    print(f"Mean reward: {np.mean(valid_L_by_D):.2f}")
    
    if reward_range < 5:
        print("⚠️  WARNING: Reward range is very small.")
        print("   The agent has difficulty distinguishing good from bad actions.")
    
    if np.mean(valid_L_by_D) > 50:
        print(f"\n⚠️  UNUSUAL: Mean L/D is {np.mean(valid_L_by_D):.1f} (very high).")
        print("   Check if L/D calculation is correct.")

print("\n" + "="*80)
print("RECOMMENDED ACTIONS")
print("="*80)
print("""
1. If failure rate > 20%:
   - Reduce a_scaling (e.g., 1/2000 instead of 1/1000)
   - Tighten action bounds in CFD_Gym_Env.py action_space
   - Add CST weight clipping to prevent extreme geometries

2. To prevent risk-averse learning:
   - Reduce NEGATIVE_REWARD (e.g., -10 instead of -100)
   - Or implement reward clipping/normalization
   - Use use_delta_r=True to reward improvement rate, not absolute L/D

3. To improve exploration:
   - Increase n_epochs in Train_PPO.py (more policy updates)
   - Decrease learning rate for more stable training
   - Add entropy bonus to encourage exploration
""")

print("="*80 + "\n")
