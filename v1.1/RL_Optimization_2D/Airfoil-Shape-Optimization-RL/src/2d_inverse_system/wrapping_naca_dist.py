import os
import numpy as np
import matplotlib.pyplot as plt

# 1. Read the camber line data directly from the external file
input_file = "designed_camber.dat"
output_file = "thickness_wrapped_airfoil.dat"
plot_file = "thickness_wrapped_airfoil.png"

if not os.path.exists(input_file):
    raise FileNotFoundError(f"Could not find '{input_file}' in the current directory.")

# Load coordinates (automatically skips lines starting with #)
camber_data = np.loadtxt(input_file)
xc = camber_data[:, 0]
yc = camber_data[:, 1]
n_points = len(xc)

# 2. Define target thickness (t = 0.12 means a 12% thick airfoil)
t = 0.08 

# 3. Calculate NACA 4-Digit Thickness Distribution (Closed Trailing Edge variant)
yt = 5.0 * t * (0.2969 * np.sqrt(xc) - 
                0.1260 * xc - 
                0.3516 * (xc**2) + 
                0.2843 * (xc**3) - 
                0.1036 * (xc**4))

# 4. Numerical gradient of the camber line (dy/dx)
dy_dx = np.zeros(n_points)
dy_dx[1:-1] = (yc[2:] - yc[:-2]) / (xc[2:] - xc[:-2])
dy_dx[0] = (yc[1] - yc[0]) / (xc[1] - xc[0])
dy_dx[-1] = (yc[-1] - yc[-2]) / (xc[-1] - xc[-2])

# Calculate local camber line angle
theta = np.arctan(dy_dx)

# 5. Project thickness perpendicularly to form upper and lower bounds
xu = xc - yt * np.sin(theta)
yu = yc + yt * np.cos(theta)

xl = xc + yt * np.sin(theta)
yl = yc - yt * np.cos(theta)

# 6. Combine into a continuous loop (Selig format order)
# Trailing edge -> Upper surface -> Leading edge -> Lower surface -> Trailing edge
# Reversing the upper surface list so it travels from x=1 to x=0
x_airfoil = np.concatenate([xu[::-1], xl[1:]])
y_airfoil = np.concatenate([yu[::-1], yl[1:]])

# 7. Write the final coordinates to a new .dat file
with open(output_file, 'w') as f:
    # Header line with the airfoil name (required by solvers like XFOIL)
    f.write(f"Custom_Camber_NACA_{int(t*100):02d}\n")
    
    # Save the columns formatted to 8 decimal places
    for x, y in zip(x_airfoil, y_airfoil):
        f.write(f"  {x:.8f}    {y:.8f}\n")

print(f"Successfully generated and saved coordinates to: {output_file}")

# 8. Optional: Visual Plotting
plt.figure(figsize=(12, 4))
plt.plot(xc, yc, 'k--', label='Loaded Camber Line')
plt.plot(xu, yu, 'r-', label='Upper Surface')
plt.plot(xl, yl, 'b-', label='Lower Surface')
plt.axis('equal')
plt.title(f'Generated Airfoil ({t*100}% Thickness) Saved to File')
plt.xlabel('X / Chord')
plt.ylabel('Y / Chord')
plt.grid(True, alpha=0.3)
plt.legend()
plt.savefig(plot_file, dpi=300, bbox_inches='tight')
plt.close()
print(f"Successfully generated and saved plot to: {plot_file}")
