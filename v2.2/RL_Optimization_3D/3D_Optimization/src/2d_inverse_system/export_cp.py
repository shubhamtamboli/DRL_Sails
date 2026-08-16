"""
================================================================================
AERODYNAMIC PRESSURE EXPORT ENGINE (TARGET GENERATOR)
================================================================================
Objective:
    Load any standard Selig .dat airfoil file, invoke XFOIL in inviscid mode
    to solve for its surface pressure distribution, extract the upper/lower
    Cp profiles, calculate Delta Cp (representing the net loading distribution
    along the mean camber line), and store it relative to non-dimensional
    chord lengths (x/c).

Output:
    cp_distribution.dat — Two-column tabular format: [x/c, Delta_Cp]
                          BUG FIX 6: The original docstring incorrectly
                          described a three-column format [x/c, y/c, Delta_Cp].
                          The file has always been written with only two columns.
                          Correcting the docstring prevents downstream consumers
                          from reading the wrong column index for Delta_Cp.
                          Ready to be read by the stage 1 inverse design loop
                          (inv_dvm.py reads column 0 for x/c, column 1 for ΔCp).
================================================================================
"""

import os
import sys
import subprocess
import shutil
import numpy as np

# Global Configurations
N_POINTS    = 200        # Number of camber boundary points (panels = N_POINTS-1)
AOA         = 0.0       # Angle of attack [degrees] to generate lift gradients
XFOIL_EXE   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "xfoil.exe")
INPUT_DAT   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inverted_s1223.dat")  # Change to any airfoil file
OUTPUT_CP   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cp_distribution.dat")
WORK_DIR    = "./xfoil_export_tmp"


def cosine_spacing(n: int) -> np.ndarray:
    """Generate chord-wise stations clustered tightly at LE and TE."""
    theta = np.linspace(0.0, np.pi, n)
    return 0.5 * (1.0 - np.cos(theta))


def get_camber_line(dat_file: str, x_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Parses a Selig .dat file to calculate the geometric mean camber line (y/c)
    interpolated onto the standard reference chordwise positions (x/c).
    """
    if not os.path.exists(dat_file):
        raise FileNotFoundError(f"Airfoil file not found: {dat_file}")

    rows = []
    with open(dat_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                try:
                    rows.append([float(p) for p in parts])
                except ValueError:
                    continue

    data = np.array(rows)
    x_all, y_all = data[:, 0], data[:, 1]

    # Split upper/lower at minimum x (leading edge)
    le_idx = int(np.argmin(x_all))
    x_upper, y_upper = x_all[:le_idx + 1][::-1], y_all[:le_idx + 1][::-1]
    x_lower, y_lower = x_all[le_idx:], y_all[le_idx:]

    # Sort arrays ascending for np.interp
    idx_u = np.argsort(x_upper); x_upper = x_upper[idx_u]; y_upper = y_upper[idx_u]
    idx_l = np.argsort(x_lower); x_lower = x_lower[idx_l]; y_lower = y_lower[idx_l]

    y_upper_interp = np.interp(x_ref, x_upper, y_upper)
    y_lower_interp = np.interp(x_ref, x_lower, y_lower)

    # Camber Line = 0.5 * (Y_upper + Y_lower)
    y_camber = 0.5 * (y_upper_interp + y_lower_interp)
    return x_ref, y_camber


def run_xfoil_raw_cp(dat_file: str, aoa: float) -> str | None:
    """Automates XFOIL to extract raw un-subtracted surface Cp points."""
    os.makedirs(WORK_DIR, exist_ok=True)

    # Extract filenames to isolate relative paths (avoids Fortran space/length path limits)
    short_input_name = "input_airfoil.dat"
    short_cp_name    = "raw_xfoil_cp.dat"

    shutil.copyfile(dat_file, os.path.join(WORK_DIR, short_input_name))
    cp_out_path = os.path.join(WORK_DIR, short_cp_name)

    xfoil_commands = (
        f"LOAD {short_input_name}\n"
        f"PANE\n"
        f"OPER\n"
        f"VPAR\n"
        f"\n"
        f"ALFA {aoa:.2f}\n"
        f"CPWR {short_cp_name}\n"
        f"\n"
        f"QUIT\n"
    )

    startupinfo = None
    if sys.platform == "win32":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = 0

    try:
        result = subprocess.run(
            [XFOIL_EXE],
            input=xfoil_commands,
            capture_output=True,
            text=True,
            timeout=20,
            cwd=WORK_DIR,
            startupinfo=startupinfo
        )
        if "VISCAL" in result.stdout or "FATAL" in result.stdout:
            print(f"[XFOIL WARNING] Solver output: {result.stdout[-300:]}")
    except Exception as e:
        print(f"XFOIL subprocess failure: {e}")
        return None

    return cp_out_path


def compute_delta_cp(raw_cp_file: str, x_ref: np.ndarray) -> np.ndarray | None:
    """Parses XFOIL's output file, clusters surfaces, and takes the net loading difference."""
    if not os.path.exists(raw_cp_file):
        return None

    rows = []
    with open(raw_cp_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 3:
                try:
                    rows.append([float(p) for p in parts])
                except ValueError:
                    continue

    if len(rows) < 5:
        return None

    data = np.array(rows)
    x_all, y_all, cp_all = data[:, 0], data[:, 1], data[:, 2]

    # Split on LE apex index to avoid double-counting flat-bottom y=0 points.
    le_idx = int(np.argmin(x_all))
    x_upper, cp_upper = x_all[:le_idx + 1], cp_all[:le_idx + 1]
    x_lower, cp_lower = x_all[le_idx:],     cp_all[le_idx:]

    # Re-sort for safe monotonicity matching
    iu = np.argsort(x_upper)
    x_upper, cp_upper = x_upper[iu], cp_upper[iu]
    il = np.argsort(x_lower)
    x_lower, cp_lower = x_lower[il], cp_lower[il]

    # Grid mapping via linear interpolation
    cp_upper_interp = np.interp(x_ref, np.array(x_upper), np.array(cp_upper))
    cp_lower_interp = np.interp(x_ref, np.array(x_lower), np.array(cp_lower))

    # Delta Cp = Cp_lower - Cp_upper  (net camber-line loading)
    return cp_lower_interp - cp_upper_interp


def main():
    print("Executing Aerodynamic Data Extraction Profile...")
    if not os.path.exists(XFOIL_EXE):
        print("[ERROR] xfoil.exe must share the directory path with this script.")
        return

    # 1. Establish panel geometry x-grid consistent with simulator.py
    #    simulator.py uses boundary points x_b and defines collocation points:
    #       x_c = x_b[:-1] + 0.75 * (x_b[1:] - x_b[:-1])
    x_b  = cosine_spacing(N_POINTS)
    dx_b = np.diff(x_b)
    x_c  = x_b[:-1] + 0.75 * dx_b

    # 2. Derive reference coordinates along the geometric camber line
    print(f"Extracting geometric baseline from: {os.path.basename(INPUT_DAT)}")
    xc, yc = get_camber_line(INPUT_DAT, x_c)

    # 3. Spin up XFOIL core process
    print(f"Running inviscid panel calculations inside XFOIL at Alpha = {AOA}...")
    raw_cp_output = run_xfoil_raw_cp(INPUT_DAT, AOA)

    if raw_cp_output is None or not os.path.exists(raw_cp_output):
        print("[ERROR] XFOIL failed to output pressure data mapping configurations.")
        return

    # 4. Filter text stream to generate Delta Cp arrays
    delta_cp = compute_delta_cp(raw_cp_output, x_c)
    if delta_cp is None:
        print("[ERROR] Could not parse or align surface configurations cleanly.")
        return

    # 5. Write two-column output: x/c and Delta_Cp.
    #    BUG FIX 6: header and loop now match the actual two-column format.
    #    inv_dvm.py reads col 0 = x/c, col 1 = Delta_Cp — this is consistent.
    print("Writing aligned distributions directly into target destination file...")
    with open(OUTPUT_CP, "w") as f:
        f.write("Chord_Location(x/c)\tDelta_Cp\n")
        for i in range(len(x_c)):
            f.write(f"{xc[i]:.8f}\t{delta_cp[i]:.8f}\n")

    # Cleanup temporary workspace files
    if os.path.exists(WORK_DIR):
        shutil.rmtree(WORK_DIR)

    print(f"Success! Target loading distribution stored in: {os.path.basename(OUTPUT_CP)}")


if __name__ == "__main__":
    main()
