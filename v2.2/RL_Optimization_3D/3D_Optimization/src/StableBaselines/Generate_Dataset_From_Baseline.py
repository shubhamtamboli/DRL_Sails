import numpy as np
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from CFD.Aerodynamics import Aerodynamics

NEGATIVE_REWARD = -50

# Your baseline geometry
baseline = np.array([
    [1, 0],              # Point 0: Trailing edge (FIXED)
    [0.75, 0.05],        # Point 1: Upper surface
    [0.625, 0.075],      # Point 2: Upper surface
    [0.5, 0.1],          # Point 3: Upper surface
    [0.25, 0.05],        # Point 4: Upper surface
    [0, 0],              # Point 5: Leading edge (FIXED)
    [0.25, -0.05],       # Point 6: Lower surface
    [0.5, -0.1],         # Point 7: Lower surface
    [0.625, -0.075],     # Point 8: Lower surface
    [0.75, -0.05],       # Point 9: Lower surface
    [1, 0]               # Point 10: Trailing edge (FIXED)
])

# Only these points can be modified (exclude 0, 5, 10)
idx_to_change = [1, 2, 3, 4, 6, 7, 8, 9]

# ========== CONFIGURATION ==========
target_valid_entries = 10000
max_attempts = 50000
perturbation_magnitude = 0.05

# SWITCH: Enable/Disable XFOIL validation
# True  = Validate with XFOIL (slow, cleaner dataset, ~2-5 hours)
# False = Skip XFOIL validation (fast, ~5-10 minutes, but some airfoils may fail during training)
USE_XFOIL_VALIDATION = False

output_file = os.path.dirname(__file__) + '/Dataset/baseline_dataset_10k.txt'


def is_valid_airfoil(airfoil):
    """
    Check if airfoil geometry is physically valid
    """
    # Check 1: Leading edge should be at x=0
    if abs(airfoil[5, 0]) > 0.05:  # Allow small tolerance
        return False
    
    # Check 2: Trailing edge should be at x=1
    if abs(airfoil[0, 0] - 1.0) > 0.05 or abs(airfoil[10, 0] - 1.0) > 0.05:
        return False
    
    # Check 3: Upper surface x-coordinates should be monotonically decreasing (1 -> 0)
    for i in range(0, 5):
        if airfoil[i, 0] <= airfoil[i+1, 0]:
            return False
    
    # Check 4: Lower surface x-coordinates should be monotonically increasing (0 -> 1)
    for i in range(5, 10):
        if airfoil[i, 0] >= airfoil[i+1, 0]:
            return False
    
    # Check 5: Upper surface should have y >= 0 (or be very close)
    for i in range(1, 5):
        if airfoil[i, 1] < -0.01:  # Small tolerance for numerical errors
            return False
    
    # Check 6: Lower surface should have y <= 0 (or be very close)
    for i in range(6, 10):
        if airfoil[i, 1] > 0.01:  # Small tolerance
            return False
    
    # Check 7: Avoid extreme thickness changes (self-intersection check)
    for i in range(1, 5):
        thickness = airfoil[i, 1] - airfoil[10-i, 1]
        if thickness < 0.01:  # Minimum thickness
            return False
    
    return True


if __name__ == '__main__':
    
    valid_states = []
    total_attempts = 0
    failed_xfoil = 0
    failed_geometry = 0
    
    print("Generating dataset from baseline...")
    print(f"Target: {target_valid_entries} valid entries")
    print("Constraints:")
    print("  - Trailing edge (points 0, 10) FIXED at x=1, y=0")
    print("  - Leading edge (point 5) FIXED at x=0, y=0")
    print("  - Upper surface (1-4) modified with y >= 0")
    print("  - Lower surface (6-9) modified with y <= 0")
    print(f"  - XFOIL Validation: {'ON (slower, cleaner dataset)' if USE_XFOIL_VALIDATION else 'OFF (faster, but less validated)'}")
    print("=" * 70)
    
    while len(valid_states) < target_valid_entries and total_attempts < max_attempts:
        
        # Generate random perturbation ONLY for changeable points
        perturbation = np.random.randn(len(idx_to_change), 2) * perturbation_magnitude
        
        # Create new airfoil
        airfoil_new = baseline.copy()
        airfoil_new[idx_to_change, :] = airfoil_new[idx_to_change, :] + perturbation
        
        # CONSTRAINT 1: Keep upper surface points (1-4) with y >= 0
        airfoil_new[1:5, 1] = np.maximum(airfoil_new[1:5, 1], 0.001)
        
        # CONSTRAINT 2: Keep lower surface points (6-9) with y <= 0
        airfoil_new[6:10, 1] = np.minimum(airfoil_new[6:10, 1], -0.001)
        
        # CONSTRAINT 3: Ensure x-coordinates remain in valid range
        airfoil_new[1:5, 0] = np.clip(airfoil_new[1:5, 0], 0.01, 0.99)   # Upper surface
        airfoil_new[6:10, 0] = np.clip(airfoil_new[6:10, 0], 0.01, 0.99)  # Lower surface
        
        total_attempts += 1
        
        # Check geometric validity first (faster than XFOIL)
        if not is_valid_airfoil(airfoil_new):
            failed_geometry += 1
            continue
        
        # If XFOIL validation is disabled, accept all geometrically valid airfoils
        if not USE_XFOIL_VALIDATION:
            valid_states.append(airfoil_new.flatten())
            
            current_count = len(valid_states)
            if current_count % 500 == 0:
                print(f"✓ Valid: {current_count:5d}/{target_valid_entries} | "
                      f"Attempts: {total_attempts:6d} | "
                      f"Success rate: {current_count/total_attempts*100:5.1f}%")
            
            if len(valid_states) >= target_valid_entries:
                break
            continue
        
        # If XFOIL validation is enabled, evaluate with XFOIL
        # Generate random name for XFOIL evaluation
        airfoil_name = 'baseline_' + str(np.random.rand(1))[3:-1]
        
        # Create airfoil object and evaluate with XFOIL
        airfoil = Aerodynamics.Airfoil(airfoil_new, airfoil_name)
        Reynolds_num = 1e6
        L_by_D_ratio = airfoil.get_L_by_D(Reynolds_num)
        
        # If XFOIL converged, save the state
        if L_by_D_ratio is not None and L_by_D_ratio > NEGATIVE_REWARD + 1:
            valid_states.append(airfoil_new.flatten())
            
            current_count = len(valid_states)
            if current_count % 500 == 0:
                print(f"✓ Valid: {current_count:5d}/{target_valid_entries} | "
                      f"Attempts: {total_attempts:6d} | "
                      f"Success rate: {current_count/total_attempts*100:5.1f}% | "
                      f"Failed geometry: {failed_geometry:6d}")
        else:
            failed_xfoil += 1
        
        if len(valid_states) >= target_valid_entries:
            break
    
    # Save to file
    print("=" * 70)
    print(f"Saving {len(valid_states)} valid states to file...")
    
    valid_states_array = np.array(valid_states)
    
    np.savetxt(output_file, valid_states_array, fmt='%.18e')
    
    print(f"\n✓ Dataset generated successfully!")
    print(f"  - States file:  {output_file}")
    print(f"  - Valid entries: {len(valid_states)}")
    print(f"  - Total attempts: {total_attempts}")
    if USE_XFOIL_VALIDATION:
        print(f"  - Failed geometry checks: {failed_geometry}")
        print(f"  - Failed XFOIL convergence: {failed_xfoil}")
        print(f"  - Final success rate: {len(valid_states)/total_attempts*100:.1f}%")
    else:
        print(f"  - Failed geometry checks: {failed_geometry}")
        print(f"  - Geometry validation success rate: {len(valid_states)/total_attempts*100:.1f}%")
