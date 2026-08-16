"""
Standalone OpenVSP/VSPAERO wing simulation script.

Edit the constants in the "User inputs" section, then run:

    python Wing_geometry.py

The script:
  1. Builds a single symmetric wing in OpenVSP.
  2. Runs VSPAERO meshing and a one-point aerodynamic sweep.
  3. Reads the generated .polar file.
  4. Prints the requested aerodynamic coefficients.
"""

import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import openvsp as vsp #type: ignore
except ImportError:
    print("Error: Could not import openvsp. Activate the OpenVSP Python environment.")
    sys.exit(1)


# =============================================================================
# User inputs
# =============================================================================

# Geometry is entered as a semi-wing. VSPAERO reference area/span are doubled.
SEMI_SPAN = 5.0          # m
SEMI_AREA = 4.5          # m^2
TAPER = 0.6              # tip chord / root chord
SWEEP = 5.0              # deg
TIP_TWIST = -2.0         # deg
ROOT_INCIDENCE = 2.0     # deg

# Mesh controls.
SPANWISE_PANELS = 16
CHORDWISE_PANELS = 8
LE_CLUSTER = 0.2
TE_CLUSTER = 0.2

# Operating point.
RHO = 1.225              # kg/m^3
VELOCITY = 25.0          # m/s
VISCOSITY = 1.789e-5     # kg/(m*s)
MACH = 0.0
AOA = 5.0                # deg
BETA = 0.0               # deg
NCPU = 4

# Number of spanwise airfoil cross-sections used to define the semi-wing.
# OpenVSP starts a wing with two airfoil sections, so values above 2 split the
# wing into additional sections.
NUM_SECTIONS = 4

# CST airfoil definitions for each spanwise section, from root to tip.
# The number of coefficients must be CST_DEGREE + 1.
CST_DEGREE = 5
CST_AIRFOIL_SECTIONS = [
    {
        "name": "root",
        "upper": [0.190, 0.180, 0.155, 0.130, 0.105, 0.080],
        "lower": [-0.165, -0.155, -0.135, -0.115, -0.095, -0.075],
    },
    {
        "name": "inboard",
        "upper": [0.180, 0.170, 0.148, 0.124, 0.102, 0.078],
        "lower": [-0.160, -0.150, -0.130, -0.110, -0.092, -0.072],
    },
    {
        "name": "outboard",
        "upper": [0.165, 0.155, 0.136, 0.116, 0.096, 0.074],
        "lower": [-0.150, -0.140, -0.122, -0.104, -0.086, -0.068],
    },
    {
        "name": "tip",
        "upper": [0.145, 0.136, 0.120, 0.102, 0.085, 0.066],
        "lower": [-0.132, -0.124, -0.108, -0.092, -0.077, -0.060],
    },
]

# Coefficients to print from the VSPAERO polar file.
COEFFICIENTS_TO_PRINT = [
    "CLtot",
    "CDtot",
    "CMytot",
    "L/D",
    "CLi",
    "CDi",
    "LoDw",
]

# Output files.
SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "vspaero_wing_run"
VSP_FILE = OUTPUT_DIR / "single_wing.vsp3"


# =============================================================================
# Helpers
# =============================================================================

def find_vspaero_path() -> Optional[str]:
    """Returns a directory containing vspaero/vspaero.exe, if one can be found."""
    executable = "vspaero.exe" if os.name == "nt" else "vspaero"

    package_dir = Path(vsp.__file__).resolve().parent
    if (package_dir / executable).exists():
        return str(package_dir)

    executable_path = shutil.which(executable)
    if executable_path:
        return str(Path(executable_path).resolve().parent)

    return None


def validate_cst_sections() -> None:
    """Checks that each requested airfoil section has valid CST data."""
    if NUM_SECTIONS < 2:
        raise ValueError("NUM_SECTIONS must be at least 2.")
    if len(CST_AIRFOIL_SECTIONS) != NUM_SECTIONS:
        raise ValueError("CST_AIRFOIL_SECTIONS must contain NUM_SECTIONS entries.")

    for section_index, section in enumerate(CST_AIRFOIL_SECTIONS):
        upper_coefs = section["upper"]
        lower_coefs = section["lower"]

        if len(upper_coefs) != CST_DEGREE + 1:
            raise ValueError(
                f"Section {section_index} upper CST coefficient count must "
                "equal CST_DEGREE + 1."
            )
        if len(lower_coefs) != CST_DEGREE + 1:
            raise ValueError(
                f"Section {section_index} lower CST coefficient count must "
                "equal CST_DEGREE + 1."
            )


def split_wing_sections(wing_id: str) -> None:
    """Splits the wing until it has NUM_SECTIONS spanwise airfoil sections."""
    for section_index in range(1, NUM_SECTIONS - 1):
        vsp.SplitWingXSec(wing_id, section_index)
        vsp.Update()


def chord_at_span_fraction(span_fraction: float) -> float:
    """Returns the chord at a normalized semi-span location for a linear taper."""
    root_chord = 2.0 * SEMI_AREA / (SEMI_SPAN * (1.0 + TAPER))
    tip_chord = TAPER * root_chord
    return root_chord + span_fraction * (tip_chord - root_chord)


def twist_at_span_fraction(span_fraction: float) -> float:
    """Returns linearly interpolated section twist from root to tip."""
    return ROOT_INCIDENCE + span_fraction * (TIP_TWIST - ROOT_INCIDENCE)


def set_wing_section_geometry(wing_id: str) -> None:
    """Sets each OpenVSP wing section so the total wing matches user inputs."""
    segment_count = NUM_SECTIONS - 1
    segment_span = SEMI_SPAN / segment_count
    panels_per_segment = max(1, round(SPANWISE_PANELS / segment_count))

    vsp.SetParmVal(wing_id, "Twist", "XSec_0", ROOT_INCIDENCE)

    for section_index in range(1, NUM_SECTIONS):
        start_fraction = (section_index - 1) / segment_count
        end_fraction = section_index / segment_count
        start_chord = chord_at_span_fraction(start_fraction)
        end_chord = chord_at_span_fraction(end_fraction)
        section_area = 0.5 * (start_chord + end_chord) * segment_span
        section_taper = end_chord / start_chord

        vsp.SetDriverGroup(
            wing_id,
            section_index,
            vsp.SPAN_WSECT_DRIVER,
            vsp.AREA_WSECT_DRIVER,
            vsp.TAPER_WSECT_DRIVER,
        )
        vsp.Update()

        section_name = f"XSec_{section_index}"
        vsp.SetParmVal(wing_id, "Span", section_name, segment_span)
        vsp.SetParmVal(wing_id, "Area", section_name, section_area)
        vsp.SetParmVal(wing_id, "Taper", section_name, section_taper)
        vsp.SetParmVal(wing_id, "Sweep", section_name, SWEEP)
        vsp.SetParmVal(wing_id, "Twist", section_name, twist_at_span_fraction(end_fraction))
        vsp.SetParmVal(wing_id, "SectTess_U", section_name, panels_per_segment)


def set_cst_airfoils(wing_id: str) -> None:
    """Defines every spanwise airfoil section using independent CST curves."""
    validate_cst_sections()
    xsec_surf = vsp.GetXSecSurf(wing_id, 0)

    for index, section in enumerate(CST_AIRFOIL_SECTIONS):
        upper_coefs = section["upper"]
        lower_coefs = section["lower"]

        vsp.ChangeXSecShape(xsec_surf, index, vsp.XS_CST_AIRFOIL)
        xsec_id = vsp.GetXSec(xsec_surf, index)
        vsp.SetUpperCST(xsec_id, CST_DEGREE, upper_coefs)
        vsp.SetLowerCST(xsec_id, CST_DEGREE, lower_coefs)


def build_geometry() -> Tuple[str, float]:
    """Creates the wing geometry and returns (wing_id, MAC)."""
    vsp.ClearVSPModel()
    wing_id = vsp.AddGeom("WING", "")

    split_wing_sections(wing_id)
    set_wing_section_geometry(wing_id)
    vsp.SetParmVal(wing_id, "Tess_W", "Shape", CHORDWISE_PANELS)
    vsp.SetParmVal(wing_id, "LECluster", "WingGeom", LE_CLUSTER)
    vsp.SetParmVal(wing_id, "TECluster", "WingGeom", TE_CLUSTER)
    vsp.Update()

    set_cst_airfoils(wing_id)
    vsp.Update()

    mac = vsp.GetParmVal(wing_id, "MAC", "WingGeom")
    vsp.WriteVSPFile(str(VSP_FILE))
    return wing_id, mac


def run_vspaero(mac: float) -> None:
    """Runs VSPAERO geometry computation and a single operating-point sweep."""
    reynolds = RHO * VELOCITY * mac / VISCOSITY

    mesh_name = "VSPAEROComputeGeometry"
    vsp.SetAnalysisInputDefaults(mesh_name)
    vsp.SetIntAnalysisInput(mesh_name, "Symmetry", [2])
    vsp.ExecAnalysis(mesh_name)

    sweep_name = "VSPAEROSweep"
    vsp.SetAnalysisInputDefaults(sweep_name)
    vsp.SetIntAnalysisInput(sweep_name, "Symmetry", [2])
    vsp.SetIntAnalysisInput(sweep_name, "NCPU", [NCPU])
    vsp.SetIntAnalysisInput(sweep_name, "GeomSet", [0])

    vsp.SetDoubleAnalysisInput(sweep_name, "Rho", [RHO])
    vsp.SetDoubleAnalysisInput(sweep_name, "Sref", [2.0 * SEMI_AREA])
    vsp.SetDoubleAnalysisInput(sweep_name, "bref", [2.0 * SEMI_SPAN])
    vsp.SetDoubleAnalysisInput(sweep_name, "cref", [mac])

    vsp.SetDoubleAnalysisInput(sweep_name, "AlphaStart", [AOA])
    vsp.SetDoubleAnalysisInput(sweep_name, "AlphaEnd", [AOA])
    vsp.SetIntAnalysisInput(sweep_name, "AlphaNpts", [1])

    vsp.SetDoubleAnalysisInput(sweep_name, "BetaStart", [BETA])
    vsp.SetDoubleAnalysisInput(sweep_name, "BetaEnd", [BETA])
    vsp.SetIntAnalysisInput(sweep_name, "BetaNpts", [1])

    vsp.SetDoubleAnalysisInput(sweep_name, "MachStart", [MACH])
    vsp.SetDoubleAnalysisInput(sweep_name, "MachEnd", [MACH])
    vsp.SetIntAnalysisInput(sweep_name, "MachNpts", [1])

    vsp.SetDoubleAnalysisInput(sweep_name, "ReCref", [reynolds])
    vsp.SetDoubleAnalysisInput(sweep_name, "ReCrefEnd", [reynolds])
    vsp.SetIntAnalysisInput(sweep_name, "ReCrefNpts", [1])

    vsp.ExecAnalysis(sweep_name)


def parse_polar_file(polar_file: Path) -> List[Dict[str, float]]:
    """Parses a VSPAERO .polar file into a list of row dictionaries."""
    lines = polar_file.read_text().splitlines()

    header_index = None
    for i, line in enumerate(lines):
        if line.strip().startswith("Beta"):
            header_index = i
            break

    if header_index is None:
        raise RuntimeError(f"Could not find polar header in {polar_file}")

    headers = lines[header_index].split()
    rows = []

    for line in lines[header_index + 1:]:
        values = line.split()
        if len(values) != len(headers):
            continue
        try:
            rows.append({name: float(value) for name, value in zip(headers, values)})
        except ValueError:
            continue

    return rows


def find_latest_polar_file() -> Path:
    """Returns the newest .polar file generated in OUTPUT_DIR."""
    polar_files = list(OUTPUT_DIR.glob("*.polar"))
    if not polar_files:
        raise FileNotFoundError(f"No .polar file was generated in {OUTPUT_DIR}")
    return max(polar_files, key=lambda path: path.stat().st_mtime)


def cleanup_old_outputs() -> None:
    """Removes old VSPAERO polar outputs so the parser reads this run's result."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    for polar_file in OUTPUT_DIR.glob("*.polar"):
        polar_file.unlink()


def print_results(row: Dict[str, float], mac: float, polar_file: Path) -> None:
    """Prints geometry references and requested aerodynamic coefficients."""
    print("\nVSPAERO wing simulation complete")
    print(f"VSP file   : {VSP_FILE}")
    print(f"Polar file : {polar_file}")
    print(f"Sref       : {2.0 * SEMI_AREA:.6g} m^2")
    print(f"bref       : {2.0 * SEMI_SPAN:.6g} m")
    print(f"cref/MAC   : {mac:.6g} m")
    print(f"AoA        : {AOA:.6g} deg")
    print(f"Beta       : {BETA:.6g} deg")

    print("\nRequested aerodynamic coefficients")
    for name in COEFFICIENTS_TO_PRINT:
        if name in row:
            print(f"{name:8s}: {row[name]: .8f}")
        else:
            print(f"{name:8s}: not found in polar file")


def main() -> None:
    vspaero_path = find_vspaero_path()
    if vspaero_path is None:
        print("Error: Could not find vspaero. Add it to PATH or install OpenVSP tools.")
        sys.exit(1)

    vsp.SetVSPAEROPath(vspaero_path)
    cleanup_old_outputs()

    old_cwd = Path.cwd()
    try:
        # VSPAERO writes output files into the current working directory.
        os.chdir(OUTPUT_DIR)
        _, mac = build_geometry()
        run_vspaero(mac)
        polar_file = find_latest_polar_file()
        rows = parse_polar_file(polar_file)
    finally:
        os.chdir(old_cwd)

    if not rows:
        print("Error: The polar file was created, but no valid result rows were found.")
        sys.exit(1)

    print_results(rows[0], mac, polar_file)


if __name__ == "__main__":
    main()
