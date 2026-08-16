import numpy as np
from Shape_Parametrization.Curves import CST_Curve


def generate_cst_airfoil(degree, num_points_per_surface, upper_weights, lower_weights_free):
    """
    Generates a full XFoil-compatible airfoil profile using dynamic-degree CST
    curves and cosine coordinate distribution spacing.

    Parameters:
    -----------
    degree                : int   - Polynomial degree of the CST shape functions (e.g. 7)
    num_points_per_surface: int   - Number of points to generate on each surface (upper/lower)
    upper_weights         : array - Length (degree + 1) weights for the upper surface
    lower_weights_free    : array - Length (degree) free weights for the lower surface
                                    [A_L1, A_L2, ...] — A_L0 is derived automatically

    Returns:
    --------
    full_airfoil_coordinates : np.ndarray of shape (2 * num_points_per_surface - 1, 2)
        XFoil-ready coordinate array ordered:
        Trailing Edge (upper) → Leading Edge → Trailing Edge (lower)
    """

    # 1. Verification checks for proper DRL action matching
    assert len(upper_weights) == degree + 1, \
        f"Upper weights must have length {degree + 1}, got {len(upper_weights)}"
    assert len(lower_weights_free) == degree, \
        f"Free lower weights must have length {degree}, got {len(lower_weights_free)}"

    # 2. Enforce the smooth leading edge constraint: A_L0 = -A_U0
    #    This ensures the upper and lower surfaces meet tangentially at the nose
    a_u0 = upper_weights[0]
    lower_weights = np.insert(lower_weights_free, 0, -a_u0)

    # 3. Initialise upper and lower CST surface instances
    upper_surface = CST_Curve(upper_weights)
    lower_surface = CST_Curve(lower_weights)

    # 4. Generate cosine spacing over the chord interval [0, 1]
    #    This clusters points tightly at the leading edge (0) and trailing edge (1)
    #    for better aerodynamic resolution in XFoil
    beta = np.linspace(0, np.pi, num_points_per_surface)
    x_cosine = 0.5 * (1.0 - np.cos(beta))

    # 5. Evaluate both surfaces at the cosine-spaced x-locations
    #    Each output has shape (num_points_per_surface, 2)
    pts_upper = upper_surface.generate_points_at_tvals(x_cosine)
    pts_lower = lower_surface.generate_points_at_tvals(x_cosine)

    # 6. Re-arrange into a continuous XFoil coordinate loop:
    #    XFoil expects: Trailing Edge → (over upper surface) → Leading Edge
    #                               → (along lower surface) → Trailing Edge
    #    Since x_cosine runs 0 → 1, upper surface is nose-to-tail, so we reverse it
    pts_upper_reversed = pts_upper[::-1]

    # Drop the duplicate leading edge point (0, 0) where both surfaces meet
    full_airfoil_coordinates = np.vstack((pts_upper_reversed, pts_lower[1:]))

    return full_airfoil_coordinates


def save_to_dat_file(filename, coordinates, label="DRL_CST_Airfoil"):
    """
    Writes the airfoil coordinate array into standard XFoil space-delimited
    text format (.dat file).

    Parameters:
    -----------
    filename    : str        - Output file path
    coordinates : np.ndarray - Shape (N, 2) array of (x, z) coordinate pairs
    label       : str        - Airfoil name written on the first line of the file
    """
    with open(filename, 'w') as file:
        file.write(f"{label}\n")
        for x, z in coordinates:
            file.write(f"  {x:10.7f}   {z:10.7f}\n")
    print(f"Airfoil coordinates saved successfully to: {filename}")


# =============================================================================
# STANDALONE TEST — run this file directly to verify the CST pipeline
# =============================================================================
if __name__ == "__main__":

    # CST degree 7: upper has 8 weights, lower has 7 free weights
    TARGET_DEGREE    = 7
    NODES_PER_SIDE   = 50

    # 8 upper surface weight parameters (A_U0 ... A_U7)
    mock_upper_actions = [0.15, 0.24, 0.13, 0.31, 0.22, 0.10, 0.12, 0.05]

    # 7 free lower surface weight parameters (A_L1 ... A_L7)
    # A_L0 is automatically set to -A_U0 inside generate_cst_airfoil()
    mock_lower_actions = [-0.10, -0.06, -0.15, -0.09, -0.05, -0.01, -0.02]

    # Generate airfoil
    airfoil_data = generate_cst_airfoil(
        degree                 = TARGET_DEGREE,
        num_points_per_surface = NODES_PER_SIDE,
        upper_weights          = mock_upper_actions,
        lower_weights_free     = mock_lower_actions
    )

    # Verification output
    print(f"Total coordinate array shape : {airfoil_data.shape}")
    print(f"Leading edge node (index {NODES_PER_SIDE - 1}): {airfoil_data[NODES_PER_SIDE - 1]}")

    # Save to disk
    save_to_dat_file("cst_7_airfoil.dat", airfoil_data, label=f"CST_DEG{TARGET_DEGREE}_N{NODES_PER_SIDE}")
