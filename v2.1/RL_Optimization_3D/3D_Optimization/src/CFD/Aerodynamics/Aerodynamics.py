import os
import shutil
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import openvsp as vsp  # type: ignore
except ImportError:
    vsp = None


# =============================================================================
# VSP wing design schema shared by the DRL environment, dataset generator, and
# export scripts.
# =============================================================================

NUM_SECTIONS = 4
CST_DEGREE = 5
CST_COEFFICIENTS_PER_SURFACE = CST_DEGREE + 1
GEOMETRY_VARIABLES = (
    "semi_span",
    "semi_area",
    "taper",
    "sweep",
    "root_incidence",
    "tip_twist",
)
N_GEOMETRY_VARIABLES = len(GEOMETRY_VARIABLES)
N_CST_VARIABLES = NUM_SECTIONS * 2 * CST_COEFFICIENTS_PER_SURFACE
DESIGN_VECTOR_SIZE = N_GEOMETRY_VARIABLES + N_CST_VARIABLES

# Fixed operating point and solver settings. The agent does not control these.
RHO = 1.225
VELOCITY = 25.0
VISCOSITY = 1.789e-5
MACH = 0.0
AOA = 5.0
BETA = 0.0
NCPU = 4

# Mesh controls.
SPANWISE_PANELS = 6
CHORDWISE_PANELS = 4
LE_CLUSTER = 0.2
TE_CLUSTER = 0.2

# Geometry bounds for agent-controlled wing variables.
GEOMETRY_BOUNDS = {
    "semi_span": (3.0, 8.0),
    "semi_area": (3.0, 8.0),
    "taper": (0.4, 1.2),
    "sweep": (-10.0, 15.0),
    "root_incidence": (-3.0, 5.0),
    "tip_twist": (-6.0, 4.0),
}

# CST bounds are deliberately conservative enough to keep VSP sections sane
# while still giving PPO useful shape authority.
UPPER_CST_BOUNDS = np.array(
    [(0.06, 0.28), (0.06, 0.28), (0.04, 0.24), (0.03, 0.22), (0.02, 0.20), (0.01, 0.18)],
    dtype=np.float64,
)
LOWER_CST_BOUNDS = np.array(
    [(-0.26, -0.04), (-0.25, -0.04), (-0.22, -0.03), (-0.20, -0.02), (-0.18, -0.01), (-0.16, -0.005)],
    dtype=np.float64,
)

# Per-step design update scales used by CFD_Env. Geometry variables need larger
# physical increments than CST coefficients.
GEOMETRY_ACTION_SCALES = np.array([0.05, 0.05, 0.01, 0.25, 0.15, 0.15], dtype=np.float32)
CST_ACTION_SCALE = 0.002

DEFAULT_SECTION = {
    "upper": [0.180, 0.170, 0.148, 0.124, 0.102, 0.078],
    "lower": [-0.160, -0.150, -0.130, -0.110, -0.092, -0.072],
}


def design_vector_size(num_sections: int) -> int:
    """Returns the flat design-vector length for a given section count."""
    return N_GEOMETRY_VARIABLES + num_sections * 2 * CST_COEFFICIENTS_PER_SURFACE


def infer_num_sections_from_vector(design_vector: Union[np.ndarray, List[float]]) -> int:
    """Infers wing section count from a flat design vector length."""
    vector_length = len(np.array(design_vector).flatten())
    cst_values = vector_length - N_GEOMETRY_VARIABLES
    values_per_section = 2 * CST_COEFFICIENTS_PER_SURFACE
    if cst_values <= 0 or cst_values % values_per_section != 0:
        raise ValueError(
            f"Cannot infer section count from design vector length {vector_length}. "
            f"Expected {N_GEOMETRY_VARIABLES} + N * {values_per_section} values."
        )
    return cst_values // values_per_section


def infer_num_sections_from_design(design: Dict[str, object]) -> int:
    """Infers wing section count from a design dictionary."""
    sections = design.get("sections", [])
    if len(sections) < 2:
        raise ValueError("At least 2 CST sections are required.")
    return len(sections)


def default_wing_design(num_sections: int = NUM_SECTIONS) -> Dict[str, object]:
    """
    Returns the baseline rectangular wing used by the DRL architecture.

    The planform is rectangular by setting taper=1 and sweep=0. All spanwise
    sections start from the same CST airfoil, so the agent can learn both
    planform and section-shape changes from a simple baseline.
    """
    sections = []
    for section_index in range(num_sections):
        sections.append(
            {
                "name": f"section_{section_index}",
                "upper": list(DEFAULT_SECTION["upper"]),
                "lower": list(DEFAULT_SECTION["lower"]),
            }
        )

    return {
        "semi_span": 5.0,
        "semi_area": 5.0,
        "taper": 1.0,
        "sweep": 0.0,
        "root_incidence": 0.0,
        "tip_twist": 0.0,
        "cst_degree": CST_DEGREE,
        "sections": sections,
    }


def get_design_bounds(num_sections: int = NUM_SECTIONS) -> Tuple[np.ndarray, np.ndarray]:
    """Returns low/high vectors matching the flat wing design vector schema."""
    lows = []
    highs = []

    for name in GEOMETRY_VARIABLES:
        lo, hi = GEOMETRY_BOUNDS[name]
        lows.append(lo)
        highs.append(hi)

    for _ in range(num_sections):
        lows.extend(UPPER_CST_BOUNDS[:, 0])
        highs.extend(UPPER_CST_BOUNDS[:, 1])
        lows.extend(LOWER_CST_BOUNDS[:, 0])
        highs.extend(LOWER_CST_BOUNDS[:, 1])

    return np.array(lows, dtype=np.float32), np.array(highs, dtype=np.float32)


def get_action_scale_vector(multiplier: float = 1.0, num_sections: int = NUM_SECTIONS) -> np.ndarray:
    """Returns per-variable action scaling for the wing design vector."""
    scales = list(GEOMETRY_ACTION_SCALES)
    scales.extend([CST_ACTION_SCALE] * (num_sections * 2 * CST_COEFFICIENTS_PER_SURFACE))
    return (np.array(scales, dtype=np.float32) * float(multiplier)).astype(np.float32)


def clip_design_vector(design_vector: np.ndarray, num_sections: Optional[int] = None) -> np.ndarray:
    if num_sections is None:
        num_sections = infer_num_sections_from_vector(design_vector)
    low, high = get_design_bounds(num_sections)
    return np.clip(np.array(design_vector, dtype=np.float32), low, high).astype(np.float32)


def wing_design_to_vector(design: Dict[str, object]) -> np.ndarray:
    """Flattens a wing design dictionary into the PPO observation/action schema."""
    values = [float(design[name]) for name in GEOMETRY_VARIABLES]
    sections = design["sections"]
    num_sections = infer_num_sections_from_design(design)

    for section in sections:
        upper = np.asarray(section["upper"], dtype=np.float64)
        lower = np.asarray(section["lower"], dtype=np.float64)
        if len(upper) != CST_COEFFICIENTS_PER_SURFACE:
            raise ValueError("Upper CST coefficient count does not match CST_DEGREE + 1")
        if len(lower) != CST_COEFFICIENTS_PER_SURFACE:
            raise ValueError("Lower CST coefficient count does not match CST_DEGREE + 1")
        values.extend(upper.tolist())
        values.extend(lower.tolist())

    return clip_design_vector(np.array(values, dtype=np.float32), num_sections=num_sections)


def vector_to_wing_design(
    design_vector: Union[np.ndarray, List[float]],
    clip: bool = True,
    num_sections: Optional[int] = None,
) -> Dict[str, object]:
    """Converts a flat PPO design vector back into a VSP wing design dictionary."""
    vector = np.array(design_vector, dtype=np.float32).flatten()
    if num_sections is None:
        num_sections = infer_num_sections_from_vector(vector)
    expected_size = design_vector_size(num_sections)
    if len(vector) != expected_size:
        raise ValueError(f"Expected design vector length {expected_size}, got {len(vector)}")
    if clip:
        vector = clip_design_vector(vector, num_sections=num_sections)

    design = default_wing_design(num_sections=num_sections)
    cursor = 0
    for name in GEOMETRY_VARIABLES:
        design[name] = float(vector[cursor])
        cursor += 1

    sections = []
    for section_index in range(num_sections):
        upper = vector[cursor : cursor + CST_COEFFICIENTS_PER_SURFACE].astype(float).tolist()
        cursor += CST_COEFFICIENTS_PER_SURFACE
        lower = vector[cursor : cursor + CST_COEFFICIENTS_PER_SURFACE].astype(float).tolist()
        cursor += CST_COEFFICIENTS_PER_SURFACE
        sections.append(
            {
                "name": f"section_{section_index}",
                "upper": upper,
                "lower": lower,
            }
        )

    design["sections"] = sections
    return design


def validate_wing_design(design: Dict[str, object]) -> Tuple[bool, str]:
    """Fast sanity checks before OpenVSP/VSPAERO is called."""
    try:
        for name in GEOMETRY_VARIABLES:
            value = float(design[name])
            lo, hi = GEOMETRY_BOUNDS[name]
            if not np.isfinite(value) or not (lo <= value <= hi):
                return False, f"{name}={value} outside [{lo}, {hi}]"

        sections = design["sections"]
        if len(sections) < 2:
            return False, "At least 2 CST sections are required."

        for section_index, section in enumerate(sections):
            upper = np.asarray(section["upper"], dtype=np.float64)
            lower = np.asarray(section["lower"], dtype=np.float64)
            if upper.shape != (CST_COEFFICIENTS_PER_SURFACE,):
                return False, f"Section {section_index} has invalid upper CST length"
            if lower.shape != (CST_COEFFICIENTS_PER_SURFACE,):
                return False, f"Section {section_index} has invalid lower CST length"
            if np.any(upper < UPPER_CST_BOUNDS[:, 0]) or np.any(upper > UPPER_CST_BOUNDS[:, 1]):
                return False, f"Section {section_index} upper CST out of bounds"
            if np.any(lower < LOWER_CST_BOUNDS[:, 0]) or np.any(lower > LOWER_CST_BOUNDS[:, 1]):
                return False, f"Section {section_index} lower CST out of bounds"
    except (KeyError, TypeError, ValueError) as exc:
        return False, str(exc)

    return True, "ok"


def find_vspaero_path() -> Optional[str]:
    """Returns a directory containing vspaero/vspaero.exe, if available."""
    if vsp is None:
        return None

    executable = "vspaero.exe" if os.name == "nt" else "vspaero"
    package_dir = Path(vsp.__file__).resolve().parent
    if (package_dir / executable).exists():
        return str(package_dir)

    executable_path = shutil.which(executable)
    if executable_path:
        return str(Path(executable_path).resolve().parent)

    return None


@contextmanager
def _suppress_native_output(enabled: bool = True):
    """
    Suppress stdout/stderr from native OpenVSP/VSPAERO calls.

    contextlib.redirect_stdout only catches Python-level writes. VSPAERO writes
    from compiled code, so temporarily redirect the process file descriptors.
    """
    if not enabled:
        yield
        return

    stdout_fd = 1
    stderr_fd = 2
    saved_stdout = os.dup(stdout_fd)
    saved_stderr = os.dup(stderr_fd)
    devnull = os.open(os.devnull, os.O_WRONLY)

    try:
        os.dup2(devnull, stdout_fd)
        os.dup2(devnull, stderr_fd)
        yield
    finally:
        os.dup2(saved_stdout, stdout_fd)
        os.dup2(saved_stderr, stderr_fd)
        os.close(saved_stdout)
        os.close(saved_stderr)
        os.close(devnull)


def _split_wing_sections(wing_id: str, num_sections: int) -> None:
    for section_index in range(1, num_sections - 1):
        vsp.SplitWingXSec(wing_id, section_index)
        vsp.Update()


def _chord_at_span_fraction(design: Dict[str, object], span_fraction: float) -> float:
    semi_span = float(design["semi_span"])
    semi_area = float(design["semi_area"])
    taper = float(design["taper"])
    root_chord = 2.0 * semi_area / (semi_span * (1.0 + taper))
    tip_chord = taper * root_chord
    return root_chord + span_fraction * (tip_chord - root_chord)


def _twist_at_span_fraction(design: Dict[str, object], span_fraction: float) -> float:
    root_incidence = float(design["root_incidence"])
    tip_twist = float(design["tip_twist"])
    return root_incidence + span_fraction * (tip_twist - root_incidence)


def _set_wing_section_geometry(wing_id: str, design: Dict[str, object]) -> None:
    num_sections = infer_num_sections_from_design(design)
    segment_count = num_sections - 1
    segment_span = float(design["semi_span"]) / segment_count
    panels_per_segment = max(1, round(SPANWISE_PANELS / segment_count))

    vsp.SetParmVal(wing_id, "Twist", "XSec_0", float(design["root_incidence"]))

    for section_index in range(1, num_sections):
        start_fraction = (section_index - 1) / segment_count
        end_fraction = section_index / segment_count
        start_chord = _chord_at_span_fraction(design, start_fraction)
        end_chord = _chord_at_span_fraction(design, end_fraction)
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
        vsp.SetParmVal(wing_id, "Sweep", section_name, float(design["sweep"]))
        vsp.SetParmVal(wing_id, "Twist", section_name, _twist_at_span_fraction(design, end_fraction))
        vsp.SetParmVal(wing_id, "SectTess_U", section_name, panels_per_segment)


def _set_cst_airfoils(wing_id: str, design: Dict[str, object]) -> None:
    xsec_surf = vsp.GetXSecSurf(wing_id, 0)
    for index, section in enumerate(design["sections"]):
        vsp.ChangeXSecShape(xsec_surf, index, vsp.XS_CST_AIRFOIL)
        xsec_id = vsp.GetXSec(xsec_surf, index)
        vsp.SetUpperCST(xsec_id, CST_DEGREE, [float(v) for v in section["upper"]])
        vsp.SetLowerCST(xsec_id, CST_DEGREE, [float(v) for v in section["lower"]])


def build_vsp_geometry(design: Dict[str, object], output_dir: Union[str, Path], wing_name: str = "drl_wing") -> Tuple[str, float, Path]:
    """Creates a VSP wing geometry and returns (wing_id, MAC, vsp_file_path)."""
    if vsp is None:
        raise RuntimeError("Could not import openvsp. Activate the OpenVSP Python environment.")

    num_sections = infer_num_sections_from_design(design)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    vsp.ClearVSPModel()
    wing_id = vsp.AddGeom("WING", "")
    vsp.SetGeomName(wing_id, wing_name)

    _split_wing_sections(wing_id, num_sections)
    _set_wing_section_geometry(wing_id, design)
    vsp.SetParmVal(wing_id, "Tess_W", "Shape", CHORDWISE_PANELS)
    vsp.SetParmVal(wing_id, "LECluster", "WingGeom", LE_CLUSTER)
    vsp.SetParmVal(wing_id, "TECluster", "WingGeom", TE_CLUSTER)
    vsp.Update()

    _set_cst_airfoils(wing_id, design)
    vsp.Update()

    mac = vsp.GetParmVal(wing_id, "MAC", "WingGeom")
    vsp_file = output_dir / f"{wing_name}.vsp3"
    vsp.WriteVSPFile(str(vsp_file))
    return wing_id, mac, vsp_file


def _run_vspaero(design: Dict[str, object], mac: float) -> None:
    reynolds = RHO * VELOCITY * mac / VISCOSITY

    mesh_name = "VSPAEROComputeGeometry"
    vsp.SetAnalysisInputDefaults(mesh_name)
    vsp.SetIntAnalysisInput(mesh_name, "Symmetry", [2])
    with _suppress_native_output():
        vsp.ExecAnalysis(mesh_name)

    sweep_name = "VSPAEROSweep"
    vsp.SetAnalysisInputDefaults(sweep_name)
    vsp.SetIntAnalysisInput(sweep_name, "Symmetry", [2])
    vsp.SetIntAnalysisInput(sweep_name, "NCPU", [NCPU])
    vsp.SetIntAnalysisInput(sweep_name, "GeomSet", [0])

    vsp.SetDoubleAnalysisInput(sweep_name, "Rho", [RHO])
    vsp.SetDoubleAnalysisInput(sweep_name, "Sref", [2.0 * float(design["semi_area"])])
    vsp.SetDoubleAnalysisInput(sweep_name, "bref", [2.0 * float(design["semi_span"])])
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

    with _suppress_native_output():
        vsp.ExecAnalysis(sweep_name)


def parse_polar_file(polar_file: Union[str, Path]) -> List[Dict[str, float]]:
    """Parses a VSPAERO .polar file into row dictionaries."""
    lines = Path(polar_file).read_text().splitlines()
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


def _find_latest_polar_file(output_dir: Union[str, Path]) -> Path:
    polar_files = list(Path(output_dir).glob("*.polar"))
    if not polar_files:
        raise FileNotFoundError(f"No .polar file was generated in {output_dir}")
    return max(polar_files, key=lambda path: path.stat().st_mtime)


def _polar_row_to_properties(row: Dict[str, float]) -> Optional[Dict[str, float]]:
    cl = row.get("CLtot", row.get("CL"))
    cd = row.get("CDtot", row.get("CD"))
    if cl is None or cd is None or not np.isfinite(cl) or not np.isfinite(cd) or cd == 0.0:
        return None

    properties = {
        "CL": float(cl),
        "CD": float(cd),
        "L/D": float(row.get("L/D", cl / cd)),
    }

    for key, value in row.items():
        if np.isfinite(value):
            properties[key] = float(value)

    return properties


def evaluate_wing_design(
    design: Union[Dict[str, object], np.ndarray, List[float]],
    run_name: Optional[str] = None,
    output_dir: Optional[Union[str, Path]] = None,
    keep_files: bool = False,
) -> Optional[Dict[str, float]]:
    """
    Builds the OpenVSP wing, runs VSPAERO, and returns aerodynamic properties.

    Returns None when OpenVSP/VSPAERO is unavailable, the geometry is invalid,
    VSPAERO fails, or no valid polar row can be parsed.
    """
    if vsp is None:
        return None

    if not isinstance(design, dict):
        try:
            design = vector_to_wing_design(design)
        except ValueError:
            return None

    valid, _ = validate_wing_design(design)
    if not valid:
        return None

    vspaero_path = find_vspaero_path()
    if vspaero_path is None:
        return None
    vsp.SetVSPAEROPath(vspaero_path)

    root_dir = Path(output_dir) if output_dir is not None else Path(__file__).resolve().parent / "VSPAERO_Runs"
    run_name = run_name or f"wing_{uuid.uuid4().hex[:10]}"
    run_dir = root_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    old_cwd = Path.cwd()
    try:
        os.chdir(run_dir)
        _, mac, _ = build_vsp_geometry(design, run_dir, wing_name=run_name)
        _run_vspaero(design, mac)
        polar_file = _find_latest_polar_file(run_dir)
        rows = parse_polar_file(polar_file)
        if not rows:
            return None
        return _polar_row_to_properties(rows[0])
    except Exception:
        return None
    finally:
        os.chdir(old_cwd)
        if not keep_files:
            try:
                shutil.rmtree(run_dir)
            except Exception:
                pass


class Wing:
    """Aerodynamic wrapper used by the DRL environment."""

    def __init__(self, wing_design: Union[Dict[str, object], np.ndarray, List[float]], wing_name: str = "drl_wing"):
        self.design = wing_design
        self.name = wing_name

    def get_aerodynamic_properties(self, Re=None, angle_of_attack=None):
        return evaluate_wing_design(self.design, run_name=self.name)

    def get_L_by_D(self, Re=None, angle_of_attack=None):
        aerodynamic_properties = self.get_aerodynamic_properties(Re, angle_of_attack)
        if aerodynamic_properties is None:
            return None
        return aerodynamic_properties.get("L/D")

    def get_CL(self, Re=None, angle_of_attack=None):
        aerodynamic_properties = self.get_aerodynamic_properties(Re, angle_of_attack)
        if aerodynamic_properties is None:
            return None
        return aerodynamic_properties.get("CL")

    def get_CD(self, Re=None, angle_of_attack=None):
        aerodynamic_properties = self.get_aerodynamic_properties(Re, angle_of_attack)
        if aerodynamic_properties is None:
            return None
        return aerodynamic_properties.get("CD")

    def export_vsp3(self, output_path: Union[str, Path]) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        design = self.design if isinstance(self.design, dict) else vector_to_wing_design(self.design)
        _, _, vsp_file = build_vsp_geometry(design, output_path.parent, output_path.stem)
        if vsp_file != output_path:
            shutil.copyfile(vsp_file, output_path)
        return output_path


def get_metric_from_properties(properties: Optional[Dict[str, float]], objective: str) -> Optional[float]:
    if properties is None:
        return None
    if objective == "L/D":
        return properties.get("L/D")
    if objective == "lift":
        return properties.get("CL")
    if objective == "drag":
        return properties.get("CD")
    raise ValueError(f"Unknown objective: {objective}. Must be 'L/D', 'lift', or 'drag'.")
