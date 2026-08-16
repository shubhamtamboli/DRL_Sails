import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import os

def load_camberline(filename):
    """Loads X and Z coordinates from a tabular file."""
    if not os.path.exists(filename):
        raise FileNotFoundError(f"Could not find the file: {filename}")
    data = np.loadtxt(filename, comments='#')
    x = data[:, 0]
    z = data[:, 1]
    return x, z

def compute_dvm(x_nodes, z_nodes, alpha_deg=5.0):
    """
    Computes Lift Coefficient (Cl) and delta_Cp distribution using DVM.
    Vortices are placed at 25% panel chord, Collocation points at 75% panel chord.
    """
    alpha = np.radians(alpha_deg)
    num_panels = len(x_nodes) - 1
    
    # 1. Compute panel properties
    dx = np.diff(x_nodes)
    dz = np.diff(z_nodes)
    panel_angles = np.arctan2(dz, dx)
    
    # 2. Place Vortices (25%) and Collocation Points (75%)
    x_v = x_nodes[:-1] + 0.25 * dx
    z_v = z_nodes[:-1] + 0.25 * dz
    
    x_c = x_nodes[:-1] + 0.75 * dx
    z_c = z_nodes[:-1] + 0.75 * dz
    
    # 3. Build the Influence Coefficient Matrix (A)
    A = np.zeros((num_panels, num_panels))
    for i in range(num_panels):  # Collocation point loop
        for j in range(num_panels):  # Vortex loop
            rx = x_c[i] - x_v[j]
            rz = z_c[i] - z_v[j]
            r2 = rx**2 + rz**2
            
            # Induced velocities per unit strength
            u_ind =  rz / (2 * np.pi * r2)
            w_ind = -rx / (2 * np.pi * r2)
            
            # Normal vector components of control panel i
            nx = -np.sin(panel_angles[i])
            nz =  np.cos(panel_angles[i])
            
            A[i, j] = u_ind * nx + w_ind * nz
            
    # 4. Right-Hand Side (RHS) vector: Freestream normal velocity component
    u_inf = np.cos(alpha)
    w_inf = np.sin(alpha)
    
    RHS = np.zeros(num_panels)
    for i in range(num_panels):
        nx = -np.sin(panel_angles[i])
        nz =  np.cos(panel_angles[i])
        RHS[i] = -(u_inf * nx + w_inf * nz)
        
    # 5. Solve for vortex strengths (Gammas)
    # The layout satisfies the trailing-edge Kutta condition implicitly.
    gammas = np.linalg.solve(A, RHS)
    
    # 6. Integrated Lift Performance
    total_gamma = np.sum(gammas)
    chord = x_nodes[-1] - x_nodes[0]
    cl = (2.0 * total_gamma) / chord
    
    # 7. Local Pressure Coefficient Difference (Delta Cp)
    delta_cp = 2.0 * gammas / dx
    
    return cl, x_c, delta_cp

def optimization_objective(scale_param, x_orig, z_orig):
    """Objective function: Minimizes negative Cl to maximize lift."""
    # Apply a smooth parabolic deformation mode vanishing at both ends
    deformation_mode = 4.0 * x_orig * (1.0 - x_orig)
    z_modified = z_orig + scale_param[0] * deformation_mode
    
    try:
        cl, _, _ = compute_dvm(x_orig, z_modified, alpha_deg=5.0)
    except np.linalg.LinAlgError:
        return 0.0
        
    return -cl

# --- Execution and Visualization Pipeline ---
if __name__ == "__main__":
    data_file = "designed_camber.dat"
    
    # Load geometry data
    try:
        x, z = load_camberline(data_file)
        print(f"Loaded baseline data successfully.")
    except FileNotFoundError:
        print(f"File not found. Constructing a fallback default profile.")
        x = np.linspace(0, 1, 100)
        z = 0.04 * np.sin(np.pi * x)
        
    # Step 1: Evaluate Baseline performance
    cl_baseline, x_c_base, cp_baseline = compute_dvm(x, z, alpha_deg=5.0)
    
    # Step 2: Run Optimization Routine
    initial_guess = [0.0]
    res = minimize(
        optimization_objective,
        initial_guess,
        args=(x, z),
        method='L-BFGS-B',
        bounds=[(-0.1, 0.2)]  # Set practical structural/aerodynamic boundaries
    )
    
    # Step 3: Reconstruct Optimized System Profile
    opt_scale = res.x[0]
    z_optimized = z + opt_scale * (4.0 * x * (1.0 - x))
    cl_optimized, x_c_opt, cp_optimized = compute_dvm(x, z_optimized, alpha_deg=5.0)
    
    print(f"\nOptimization Convergence Summary:")
    print(f"  Baseline Cl  : {cl_baseline:.4f}")
    print(f"  Optimized Cl : {cl_optimized:.4f}")
    print(f"  Lift Increase: {((cl_optimized - cl_baseline) / cl_baseline) * 100:.2f}%")
    
    # Step 4: Plot and Save Visualizations
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    
    # Subplot A: Geometry Overlay
    ax1.plot(x, z, 'b-', label=f'Baseline Geometry ($C_l$ = {cl_baseline:.4f})', linewidth=2)
    ax1.plot(x, z_optimized, 'r--', label=f'Optimal Geometry ($C_l$ = {cl_optimized:.4f})', linewidth=2)
    ax1.set_xlabel('Chordwise Position ($x/c$)', fontsize=11)
    ax1.set_ylabel('Camber Height ($z/c$)', fontsize=11)
    ax1.set_title('Camberline Geometry Overlay', fontsize=12, fontweight='bold')
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(loc='upper right')
    ax1.axis('equal')
    
    # Subplot B: Pressure Loading Distribution
    ax2.plot(x_c_base, cp_baseline, 'b-', label='Baseline $\\Delta C_p$', linewidth=2)
    ax2.plot(x_c_opt, cp_optimized, 'r--', label='Optimal $\\Delta C_p$', linewidth=2)
    ax2.set_xlabel('Collocation Point Position ($x/c$)', fontsize=11)
    ax2.set_ylabel('Pressure Coefficient Difference ($\\Delta C_p$)', fontsize=11)
    ax2.set_title('Chordwise Aerodynamic Loading Summary', fontsize=12, fontweight='bold')
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend(loc='upper right')
    
    plt.tight_layout()
    output_img = "optimization_results.png"
    plt.savefig(output_img, dpi=300)
    print(f"\nPlot completely compiled and saved to disk as '{output_img}'")