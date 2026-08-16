import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.special import comb

# ==========================================
# 1. CST MATHEMATICAL DEFINITIONS
# ==========================================

def bernstein_poly(i, n, x):
    """Calculate the i-th Bernstein polynomial of order n."""
    return comb(n, i) * (x**i) * ((1 - x)**(n - i))

def cst_surface(x, weights, n=7, is_lower=False):
    """
    Computes coordinates for a surface using a 7th-degree CST profile.
    For the lower surface, an explicit negative sign is applied to match 
    the positive sign convention of the shared A0 weight.
    """
    x = np.asarray(x)
    C = np.sqrt(x) * (1.0 - x)  # Round-nose, sharp-tail Class function
    
    S = np.zeros_like(x)
    for i in range(n + 1):
        S += weights[i] * bernstein_poly(i, n, x)
        
    if is_lower:
        return -C * S
    return C * S

# ==========================================
# 2. DATASET LOADING AND SEPARATION
# ==========================================

input_file = "inverted_s1223.dat"

if not os.path.exists(input_file):
    raise FileNotFoundError(f"Could not find '{input_file}'. Ensure it matches your previous output location.")

# Load raw airfoil dataset (skipping header)
coords = np.loadtxt(input_file, skiprows=1)
x_raw = coords[:, 0]
y_raw = coords[:, 1]

# Find the exact leading edge to separate upper vs lower curves
le_idx = np.argmin(x_raw)

# Split into upper and lower surfaces using Selig standard array mapping
x_upper = x_raw[:le_idx+1]
y_upper = y_raw[:le_idx+1]

x_lower = x_raw[le_idx:]
y_lower = y_raw[le_idx:]

# Ensure both surface arrays read sequentially from x=0 to x=1
if x_upper[0] > x_upper[-1]:
    x_upper, y_upper = x_upper[::-1], y_upper[::-1]
if x_lower[0] > x_lower[-1]:
    x_lower, y_lower = x_lower[::-1], y_lower[::-1]

# ==========================================
# 3. JOINT CONSTRAINED OPTIMIZATION
# ==========================================

def objective_function(params):
    """
    Calculates the combined Sum of Squared Errors (SSE) for both surfaces.
    Vector structure: [A0, A1_u..A7_u, A1_l..A7_l] (Total 15 parameters)
    """
    A0 = params[0]
    
    # Reconstruct 8-element weight arrays for degree n=7
    weights_upper = [A0] + list(params[1:8])
    weights_lower = [A0] + list(params[8:15])
    
    # Evaluate current guess profiles
    fit_upper = cst_surface(x_upper, weights_upper, n=7, is_lower=False)
    fit_lower = cst_surface(x_lower, weights_lower, n=7, is_lower=True)
    
    # Compute combined residual errors
    sse_upper = np.sum((fit_upper - y_upper)**2)
    sse_lower = np.sum((fit_lower - y_lower)**2)
    
    return sse_upper + sse_lower

# Initialize initial guesses for the 15 design variables (A0 + 7 upper + 7 lower)
initial_guess = [0.1] * 15

# Execute simultaneous optimization
result = minimize(objective_function, initial_guess, method='BFGS', options={'gtol': 1e-6})

# Extract optimized parameter blocks
opt_A0 = result.x[0]
final_upper_weights = [opt_A0] + list(result.x[1:8])
final_lower_weights = [opt_A0] + list(result.x[8:15])

# Print out your calculated coefficients
print("--- CONSTRAINED JOINT FIT COMPLETE ---")
print(f"Shared Leading Edge Parameter (A0): {opt_A0:.5f}\n")
print("Upper Surface Coefficients (8 total):")
print([round(w, 5) for w in final_upper_weights])
print("\nLower Surface Coefficients (7 additional unique):")
print([round(w, 5) for w in final_lower_weights])

# ==========================================
# 4. PLOTTING RESULT COMPARISON
# ==========================================

x_eval = np.linspace(0, 1, 500)
y_fit_upper = cst_surface(x_eval, final_upper_weights, n=7, is_lower=False)
y_fit_lower = cst_surface(x_eval, final_lower_weights, n=7, is_lower=True)

plt.figure(figsize=(12, 5))
plt.scatter(x_raw, y_raw, color='black', s=12, alpha=0.4, label='Original .dat Points')
plt.plot(x_eval, y_fit_upper, 'r-', linewidth=2, label='Upper CST Fit (Degree 7)')
plt.plot(x_eval, y_fit_lower, 'b-', linewidth=2, label='Lower CST Fit (Degree 7, Shared A0)')

plt.axis('equal')
plt.xlabel('X / Chord')
plt.ylabel('Y / Chord')
plt.title('Simultaneous Joint CST Optimization with Smooth Leading-Edge Constraint')
plt.grid(True, alpha=0.3)
plt.legend()
plt.show()

# ==========================================
# 5. EXPORT CST WEIGHTS TO A TEXT FILE
# ==========================================
output_weights_file = "cst_coefficients.txt"

with open(output_weights_file, 'w') as f:
    f.write(", ".join(f"{w:.8f}" for w in final_upper_weights) + "\n")
    f.write(", ".join(f"{w:.8f}" for w in final_lower_weights) + "\n")

print(f"Optimized CST weights have been successfully saved to: {output_weights_file}")
