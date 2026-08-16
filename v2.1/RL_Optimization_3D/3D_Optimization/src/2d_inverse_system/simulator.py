import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import make_lsq_spline

# ==============================================================================
# GLOBAL CONFIGURATION PARAMETERS (Change your simulation variables here)
# ==============================================================================
# 1. Aerodynamic Parameters
ALPHA_DEG = 0.0          # Angle of attack in degrees
V_INF = 10.0              # Freestream velocity magnitude

# 2. Discretization Parameters
NUM_POINTS = None        # None uses the same point count as the camber geometry file

# 3. Designed camber-line geometry file
DESIGNED_CAMBER_FILE = "designed_camber.dat"

# 4. Number of cubic B-spline terms/control coefficients used for curve fitting.
spline_terms = 12
CUBIC_BSPLINE_DEGREE = 3


def load_designed_camber(filename):
    """
    Reads a two-column camber-line geometry file and returns x,z coordinates
    sorted by x/c. Header/comment lines are ignored by np.loadtxt.
    """
    data = np.loadtxt(filename, comments="#")
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(f"Expected at least two columns in '{filename}'.")

    x_data = data[:, 0]
    z_data = data[:, 1]

    sort_idx = np.argsort(x_data)
    x_data = x_data[sort_idx]
    z_data = z_data[sort_idx]

    unique_x, unique_idx = np.unique(x_data, return_index=True)
    unique_z = z_data[unique_idx]

    if len(unique_x) < 2:
        raise ValueError(f"Need at least two unique x/c points in '{filename}'.")

    return unique_x, unique_z


def fit_bspline_camber(x_values, z_values, spline_terms):
    """Fit a least-squares cubic B-spline camber curve."""
    degree = CUBIC_BSPLINE_DEGREE

    if degree >= len(x_values):
        raise ValueError(
            f"Cubic B-spline fitting requires more than {degree} camber points."
        )
    if spline_terms is None:
        spline_terms = len(x_values)
    if spline_terms < degree + 1:
        raise ValueError(
            f"spline_terms={spline_terms} must be at least {degree + 1} "
            "for cubic B-spline fitting."
        )
    if spline_terms > len(x_values):
        raise ValueError(
            f"spline_terms={spline_terms} cannot exceed the number of camber points "
            f"({len(x_values)}) for this least-squares fit."
        )

    x_min = x_values[0]
    x_max = x_values[-1]
    internal_count = spline_terms - degree - 1
    if internal_count > 0:
        internal_knots = np.linspace(x_min, x_max, internal_count + 2)[1:-1]
    else:
        internal_knots = np.array([])

    knots = np.r_[
        np.full(degree + 1, x_min),
        internal_knots,
        np.full(degree + 1, x_max),
    ]

    weights = np.ones_like(x_values)
    weights[0] = 1000.0
    weights[-1] = 1000.0
    return make_lsq_spline(x_values, z_values, knots, k=degree, w=weights)


def run_simulation(alpha_deg=ALPHA_DEG,
                   v_inf=V_INF,
                   num_points=NUM_POINTS,
                   spline_terms=spline_terms,
                   designed_camber_file=DESIGNED_CAMBER_FILE,
                   camber_geometry=None,
                   show_plots=True,
                   save_plots=True,
                   export_files=False,
                   plot_filename="forward_opt_baseline.png",
                   cp_filename="curr_cp_dist.dat",
                   geom_filename="camber_line.dat",
                   verbose=True):
    """
    Executes a complete 2D Curved Camber Line Discrete Vortex Method simulation.
    Satisfies no-penetration and Kutta boundary conditions without x-axis simplifications.
    Optionally exports the delta Cp distribution and camber line geometry to
    separate .dat files.

    Parameters
    ----------
    show_plots : bool
        If True, call plt.show() to display figures interactively.
    save_plots : bool
        If True, always save the figure to plot_filename regardless of show_plots.
        This allows the optimizer to produce plot files without blocking on a GUI.
    """
    # --------------------------------------------------------------------------
    # STEP 1: READ CAMBER LINE AND FIT A SPLINE THROUGH THE DESIGN POINTS
    # --------------------------------------------------------------------------
    if camber_geometry is None:
        x_geom, z_geom = load_designed_camber(designed_camber_file)
    else:
        camber_geometry = np.asarray(camber_geometry, dtype=float)
        if camber_geometry.ndim != 2 or camber_geometry.shape[1] < 2:
            raise ValueError("camber_geometry must be an Nx2 array of x,z coordinates.")
        x_geom = camber_geometry[:, 0]
        z_geom = camber_geometry[:, 1]
        sort_idx = np.argsort(x_geom)
        x_geom = x_geom[sort_idx]
        z_geom = z_geom[sort_idx]
        x_geom, unique_idx = np.unique(x_geom, return_index=True)
        z_geom = z_geom[unique_idx]

    x_min = x_geom[0]
    x_max = x_geom[-1]
    if x_max <= x_min:
        raise ValueError("Designed camber x/c coordinates must span a positive chord.")
    if num_points is None:
        num_points = len(x_geom)
    if num_points < 3:
        raise ValueError("At least three camber points are required to form panels.")

    camber_spline = fit_bspline_camber(x_geom, z_geom, spline_terms)

    # --------------------------------------------------------------------------
    # STEP 2: GENERATE THE SAME NUMBER OF POINTS ON THE SPLINE
    # --------------------------------------------------------------------------
    theta_b = np.linspace(0, np.pi, num_points)
    x_b = x_min + (x_max - x_min) * 0.5 * (1.0 - np.cos(theta_b))
    z_b = camber_spline(x_b)
    z_b[0] = z_geom[0]
    z_b[-1] = z_geom[-1]

    # --------------------------------------------------------------------------
    # STEP 3: CALCULATE VORTICES & COLLOCATION POINTS
    # --------------------------------------------------------------------------
    N = num_points - 1
    dx_panel = np.diff(x_b)
    dz_panel = np.diff(z_b)

    x_v = x_b[:-1] + 0.25 * dx_panel
    z_v = z_b[:-1] + 0.25 * dz_panel
    x_c = x_b[:-1] + 0.75 * dx_panel
    z_c = z_b[:-1] + 0.75 * dz_panel

    # --------------------------------------------------------------------------
    # STEP 4: SOLVE DISCRETE VORTEX EQUATIONS
    # --------------------------------------------------------------------------
    alpha_rad = np.radians(alpha_deg)
    V_inf_x = v_inf * np.cos(alpha_rad)
    V_inf_z = v_inf * np.sin(alpha_rad)

    # BUG FIX 1: Use arctan2(dz, dx) instead of arctan(dz/dx).
    # arctan(slope) is ambiguous in quadrant and fails when dx <= 0 (reversed
    # panels near the LE under aggressive cosine spacing), producing normals
    # that point inward and silently corrupting the influence matrix.
    # arctan2 resolves the full four-quadrant angle correctly.
    panel_angle = np.arctan2(dz_panel, dx_panel)

    A = np.zeros((N, N))
    RHS = np.zeros(N)

    for i in range(N):
        nx = -np.sin(panel_angle[i])
        nz =  np.cos(panel_angle[i])
        RHS[i] = -(V_inf_x * nx + V_inf_z * nz)

        for j in range(N):
            dx_ij = x_c[i] - x_v[j]
            dz_ij = z_c[i] - z_v[j]
            r_sq = dx_ij**2 + dz_ij**2

            u_induced = (-1.0 / (2.0 * np.pi)) * (dz_ij / r_sq)
            v_induced = ( 1.0 / (2.0 * np.pi)) * (dx_ij / r_sq)

            A[i, j] = (u_induced * nx) + (v_induced * nz)

    gamma = np.linalg.solve(A, RHS)

    # Terminal Boundary Condition Verification Check
    residual_normal_velocity = np.dot(A, gamma) - RHS
    max_residual = np.max(np.abs(residual_normal_velocity))

    ds_panel = np.sqrt(dx_panel**2 + dz_panel**2)

    # Lift loading: ΔCp = Cp_lower − Cp_upper = −2γ / (V∞ · Δs)
    delta_Cp = -(2.0 * gamma) / (v_inf * ds_panel)

    # BUG FIX 2: Cp_upper / Cp_lower sign convention was swapped.
    # By definition ΔCp = Cp_lower − Cp_upper, so for a symmetric split about
    # the mean-camber-line reference:
    #   Cp_lower = +ΔCp / 2   (positive → pressure side, as expected)
    #   Cp_upper = −ΔCp / 2   (negative → suction side, as expected)
    # The original code had these reversed, causing the upper-surface curve to
    # display as positive (pressure) and the lower as negative (suction) in
    # every plot — physically backwards for a lifting camber line.
    Cp_upper = -0.5 * delta_Cp   # suction side  (negative values for ΔCp > 0)
    Cp_lower =  0.5 * delta_Cp   # pressure side (positive values for ΔCp > 0)

    # Total Integrated Lift Coefficient
    Cl = np.sum(delta_Cp * ds_panel)

    # --------------------------------------------------------------------------
    # OPTIONAL EXPORT FILES (.dat format)
    # --------------------------------------------------------------------------
    if export_files:
        # File 1: Export Pressure Distribution Data
        export_cp_data = np.vstack((x_c, delta_Cp)).T
        cp_header = "Chord_Location(x/c)\tDelta_Cp"
        np.savetxt(cp_filename, export_cp_data, fmt="%.6f", delimiter="\t", header=cp_header)

        # File 2: Export Camber Line Geometry Coordinates
        export_geom_data = np.vstack((x_b, z_b)).T
        geom_header = "X_Coordinate\tZ_Coordinate"
        np.savetxt(geom_filename, export_geom_data, fmt="%.6f", delimiter="\t", header=geom_header)

    if verbose:
        print("\n" + "="*50)
        print("             SIMULATOR.PY VALIDATION            ")
        print("="*50)
        print(f"1. No-Penetration Residual Error : {max_residual:.2e} (Pass if < 1e-12)")
        print(f"2. Delta_Cp at Trailing Edge     : {delta_Cp[-1]:.4f} (Pass if ~0.0)")
        print(f"3. Calculated Lift Coeff. (Cl)   : {Cl:.4f}")
        if export_files:
            print(f"4. Pressure Data Exported To     : '{cp_filename}'")
            print(f"5. Geometry Data Exported To     : '{geom_filename}'")
        else:
            print("4. File Export                  : disabled")
        print("="*50 + "\n")

    # --------------------------------------------------------------------------
    # STEP 5: VISUALISATION (THREE-PLOT DASHBOARD)
    # BUG FIX 3: Plot saving was gated inside `if show_plots`, so calling
    # run_simulation(..., show_plots=False, plot_filename=...) silently produced
    # no file.  Saving is now always performed when save_plots=True (the
    # default), and show_plots only controls whether plt.show() is called.
    # --------------------------------------------------------------------------
    if save_plots or show_plots:
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

        # Subplot 1: Geometry
        ax1.plot(x_geom, z_geom, 'k.', label='designed_camber.dat', alpha=0.45)
        ax1.plot(
            x_b,
            z_b,
            'b-',
            label=f'Cubic B-spline fit: terms {spline_terms}',
            alpha=0.8
        )
        ax1.scatter(x_b, z_b, color='red', s=20, zorder=5, label=f'{num_points} Cosine Points')
        ax1.set_title('Plot 1: Camber Line Geometry')
        ax1.set_xlabel('Normalized Chord (x/c)')
        ax1.set_ylabel('Camber Height (z/c)')
        ax1.axis('equal')
        ax1.grid(True, linestyle='--', alpha=0.5)
        ax1.legend()

        # Subplot 2: Upper vs Lower Surface Cp
        ax2.plot(x_c, Cp_upper, 'r-', label='Upper Surface (Suction)', lw=2)
        ax2.plot(x_c, Cp_lower, 'b-', label='Lower Surface (Pressure)', lw=2)
        ax2.invert_yaxis()
        ax2.set_title('Plot 2: Surface Pressures ($C_p$)')
        ax2.set_xlabel('Normalized Chord Location (x/c)')
        ax2.set_ylabel(r'Pressure Coefficient ($C_p$)')
        ax2.grid(True, linestyle='--', alpha=0.5)
        ax2.legend()

        # Subplot 3: Net Delta Cp
        ax3.plot(x_c, delta_Cp, 'g-', label=r'$\Delta C_p$', lw=2)
        ax3.invert_yaxis()
        ax3.set_title(r'Plot 3: Net Pressure Distribution ($\Delta C_p$)')
        ax3.set_xlabel('Normalized Chord Location (x/c)')
        ax3.set_ylabel(r'Net Loading ($\Delta C_p$)')
        ax3.grid(True, linestyle='--', alpha=0.5)
        ax3.legend(loc='upper right')

        text_box_props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax3.text(0.05, 0.05, f'$C_l$: {Cl:.4f}', transform=ax3.transAxes,
                 fontsize=12, fontweight='bold', verticalalignment='bottom',
                 horizontalalignment='left', bbox=text_box_props)

        plt.tight_layout()

        if save_plots:
            plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
            if verbose:
                print(f"Final plot saved to '{plot_filename}'")

        if show_plots:
            plt.show()
        else:
            plt.close(fig)

    return {
        "x_boundary": x_b,
        "z_boundary": z_b,
        "x_collocation": x_c,
        "delta_cp": delta_Cp,
        "cp_upper": Cp_upper,
        "cp_lower": Cp_lower,
        "cl": Cl,
        "max_residual": max_residual
    }


if __name__ == "__main__":
    # Execute default simulation pipeline
    run_simulation()
