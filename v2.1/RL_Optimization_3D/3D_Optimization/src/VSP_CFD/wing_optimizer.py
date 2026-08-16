"""
wing_optimizer.py  —  v5.0
==========================
Fully dynamic multi-objective optimisation.
Objectives and constraints are defined entirely in optimizer_config.json —
no code changes needed to switch between aerodynamic goals.

Supported quantities  : all 47 VSPAERO polar columns  +  6 derived quantities
                        (endurance, glide, stability, induced_frac,
                         wake_glide, wake_endurance)
Objective directions  : "max" or "min"
Constraint operators  : "<="  ">="  "=="  (== uses ±0.001 tolerance band)

CALL FLOW
---------
__main__
    │
    ├─► OptimizationConfig.__init__(config_path)
    │       ├─► _load()             reads JSON file
    │       ├─► _validate()         checks all fields + objectives/constraints
    │       └─► _parse()            maps raw dict → typed attributes
    │
    ├─► WingSimulator.__init__(cfg)
    │       ├─► _find_vspaero_path()      searches config / package dir / PATH
    │       ├─► _validate_environment()   exits if exe or airfoil missing
    │       └─► vsp.SetVSPAEROPath()
    │
    ├─► WingOptimizer.__init__(cfg, sim)
    │
    └─► WingOptimizer.run()
            ├─► random.seed()              (if random_seed is set)
            ├─► _build_problem()           defines Platypus Problem dynamically
            │       └─► _objective()       registered as problem.function
            │               └─► WingSimulator.analyse()
            │                       ├─► build_geometry()
            │                       │       └─► vsp.WriteVSPFile()
            │                       ├─► _suppress_stdout_log_stderr()
            │                       │       ├─► _run_mesh()
            │                       │       └─► _run_solver()
            │                       └─► _parse_results()
            │                               └─► parse_polar()  [static]
            ├─► SMPSO.run()                repeated for max_evaluations steps
            └─► _report()
                    └─► WingSimulator.save_geometry()
                                └─► build_geometry()
"""

# =============================================================================
# Imports
# =============================================================================
import os
import sys
import csv
import json
import math
import random
import shutil
import tempfile
import contextlib
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm
from platypus import Problem, Real, SMPSO, PM, nondominated

try:
    import openvsp as vsp  # type: ignore
except ImportError:
    print("Error: Could not import 'openvsp'. "
          "Activate the vsppytools conda environment first.")
    sys.exit(1)


# =============================================================================
# Constants
# =============================================================================

# Large positive value returned when a VSPAERO run fails.
# The minimiser always prefers any real design over a penalised one.
FAILED_RUN_PENALTY: float = 9999.0

# Tolerance used for the "==" constraint operator.
# abs(val - target) <= EQUALITY_TOL  is treated as satisfied.
EQUALITY_TOL: float = 1e-3

# ── All 47 raw column names that VSPAERO writes to the .polar file ──────────
POLAR_QUANTITIES: set = {
    "Beta", "Mach", "AoA", "Re/1e6",
    "CLo", "CLi", "CLtot",
    "CDo", "CDi", "CDtot",
    "CSo", "CSi", "CStot",
    "L/D", "E",
    "CMox", "CMoy", "CMoz",
    "CMix", "CMiy", "CMiz",
    "CMxtot", "CMytot", "CMztot",
    "CFox", "CFoy", "CFoz",
    "CFix", "CFiy", "CFiz",
    "CFxtot", "CFytot", "CFztot",
    "CLwtot", "CDwtot", "CSwtot",
    "CLiw",   "CDiw",   "CSiw",
    "CFwxtot", "CFwytot", "CFwztot",
    "CFiwx",  "CFiwy",  "CFiwz",
    "LoDw", "Ew", "StallFactor",
}

# ── Derived quantities — computed from the raw polar row dict ────────────────
# Each lambda receives the full row dict and returns a scalar float.
# ZeroDivisionError is caught in _parse_results(); result is set to 0.0.
DERIVED_QUANTITIES: Dict[str, object] = {
    # Breguet endurance parameter  Cl^1.5 / Cd  (electric UAV)
    "endurance":      lambda r: (r["CLtot"] ** 1.5) / r["CDtot"],

    # Glide ratio — identical to L/D column but computed explicitly
    "glide":          lambda r: r["CLtot"] / r["CDtot"],

    # Pitch stability margin — higher (more positive) means more stable nose-down
    "stability":      lambda r: -r["CMytot"],

    # Induced drag fraction — how much of total drag is lift-induced
    "induced_frac":   lambda r: r["CDi"] / r["CDtot"],

    # Trefftz-plane (far-field wake) glide ratio — often more accurate than near-field
    "wake_glide":     lambda r: r["LoDw"],

    # Trefftz-plane endurance parameter
    "wake_endurance": lambda r: (r["CLwtot"] ** 1.5) / r["CDwtot"],
}

# Union of all names a user can reference in objectives / constraints
VALID_QUANTITIES: set = POLAR_QUANTITIES | set(DERIVED_QUANTITIES.keys())


# =============================================================================
# Class 1 — OptimizationConfig
# =============================================================================

class OptimizationConfig:
    """Loads optimizer_config.json and exposes every parameter as a typed attribute."""

    def __init__(self, config_path: str = "optimizer_config.json"):
        self._path = config_path
        self._raw  = self._load()
        self._validate()
        self._parse()

    # ------------------------------------------------------------------
    def _load(self) -> dict:
        if not os.path.exists(self._path):
            print(f"Error: Config file '{self._path}' not found.")
            sys.exit(1)
        with open(self._path, "r") as f:
            return json.load(f)

    # ------------------------------------------------------------------
    def _validate(self) -> None:
        """Validates every field; collects all errors before exiting."""
        errors: List[str] = []
        cfg = self._raw

        # ── aircraft ──────────────────────────────────────────────────
        weight = cfg["aircraft"].get("weight_kg", 0)
        wl_min = cfg["aircraft"].get("wing_loading_min", 0)
        wl_max = cfg["aircraft"].get("wing_loading_max", 0)

        if weight <= 0:
            errors.append("aircraft.weight_kg must be > 0.")
        if wl_min <= 0 or wl_max <= 0:
            errors.append("aircraft.wing_loading_min and wing_loading_max must be > 0.")
        if wl_min >= wl_max:
            errors.append("aircraft.wing_loading_min must be < wing_loading_max.")

        if weight > 0 and wl_min > 0 and wl_max > wl_min:
            area_min = weight / (2 * wl_max)
            area_max = weight / (2 * wl_min)
            if area_min < 0.01:
                errors.append(
                    f"Derived semi_area_min ({area_min:.4f} m²) is unrealistically small. "
                    "Check aircraft.weight_kg and wing_loading_max."
                )
            if area_max > 50.0:
                errors.append(
                    f"Derived semi_area_max ({area_max:.4f} m²) is unrealistically large. "
                    "Check aircraft.weight_kg and wing_loading_min."
                )

        # ── simulation ────────────────────────────────────────────────
        sim = cfg["simulation"]
        if sim.get("rho_kg_m3", 0) <= 0:
            errors.append("simulation.rho_kg_m3 must be > 0.")
        if sim.get("velocity_m_s", 0) <= 0:
            errors.append("simulation.velocity_m_s must be > 0.")
        if sim.get("viscosity", 0) <= 0:
            errors.append("simulation.viscosity must be > 0.")
        if sim.get("mach", 0) < 0:
            errors.append("simulation.mach must be >= 0.")
        ncpu = sim.get("ncpu", 1)
        if not isinstance(ncpu, int) or ncpu < 1:
            errors.append("simulation.ncpu must be a positive integer.")

        # ── design variables ──────────────────────────────────────────
        dv = cfg["design_variables"]
        for varname in ["semi_span", "taper", "sweep", "twist", "root_incidence"]:
            lo = dv[varname]["min"]
            hi = dv[varname]["max"]
            if not isinstance(lo, (int, float)) or not isinstance(hi, (int, float)):
                errors.append(f"design_variables.{varname}: min and max must be numbers.")
            elif lo >= hi:
                errors.append(f"design_variables.{varname}: min ({lo}) must be < max ({hi}).")

        # ── mesh ──────────────────────────────────────────────────────
        mesh = cfg.get("mesh", {})
        for panel_param in ["spanwise_panels", "chordwise_panels"]:
            val = mesh.get(panel_param)
            if not isinstance(val, int) or val < 1:
                errors.append(f"mesh.{panel_param} must be a positive integer.")
        for cluster_param in ["le_cluster", "te_cluster"]:
            val = mesh.get(cluster_param)
            if not isinstance(val, (int, float)) or not (0.0 < val <= 1.0):
                errors.append(
                    f"mesh.{cluster_param} must be a number between 0 (exclusive) and 1 (inclusive)."
                )

        # ── optimization ──────────────────────────────────────────────
        opt = cfg["optimization"]
        if opt.get("swarm_size", 0) < 2:
            errors.append("optimization.swarm_size must be >= 2.")
        if opt.get("max_evaluations", 0) < 1:
            errors.append("optimization.max_evaluations must be >= 1.")
        if opt.get("step_size", 0) < 1:
            errors.append("optimization.step_size must be >= 1.")
        seed = opt.get("random_seed", None)
        if seed is not None and not isinstance(seed, int):
            errors.append("optimization.random_seed must be an integer or null.")

        # ── objectives ────────────────────────────────────────────────
        objs = cfg.get("objectives", [])
        if not objs:
            errors.append(
                "objectives: must define at least one objective. "
                "Example: {\"quantity\": \"CLtot\", \"direction\": \"max\"}"
            )
        seen_obj_quantities: set = set()
        for i, obj in enumerate(objs):
            q = obj.get("quantity", "")
            d = obj.get("direction", "")
            if q not in VALID_QUANTITIES:
                errors.append(
                    f"objectives[{i}]: unknown quantity '{q}'. "
                    f"Valid polar columns: see POLAR_QUANTITIES in code. "
                    f"Valid derived names: {sorted(DERIVED_QUANTITIES.keys())}."
                )
            if q in seen_obj_quantities:
                errors.append(f"objectives[{i}]: duplicate quantity '{q}'.")
            seen_obj_quantities.add(q)
            if d not in ("min", "max"):
                errors.append(
                    f"objectives[{i}]: direction must be 'min' or 'max', got '{d}'."
                )

        # ── constraints ───────────────────────────────────────────────
        cons = cfg.get("constraints", [])
        for i, con in enumerate(cons):
            q  = con.get("quantity", "")
            op = con.get("operator", "")
            v  = con.get("value",    None)
            if q not in VALID_QUANTITIES:
                errors.append(
                    f"constraints[{i}]: unknown quantity '{q}'. "
                    f"Valid polar columns: see POLAR_QUANTITIES in code. "
                    f"Valid derived names: {sorted(DERIVED_QUANTITIES.keys())}."
                )
            if op not in ("<=", ">=", "=="):
                errors.append(
                    f"constraints[{i}]: operator must be '<=', '>=' or '==', got '{op}'."
                )
            if op == "==" :
                errors.append(
                    f"constraints[{i}]: operator '==' uses a ±{EQUALITY_TOL} tolerance band. "
                    f"This is rarely achievable by a continuous optimiser — "
                    f"consider using '<=' or '>=' instead."
                )
            if not isinstance(v, (int, float)):
                errors.append(
                    f"constraints[{i}]: value must be a number, got '{v}'."
                )

        if errors:
            print("Configuration errors found:")
            for e in errors:
                print(f"  - {e}")
            sys.exit(1)

    # ------------------------------------------------------------------
    def _parse(self) -> None:
        """Maps validated raw dict values to typed instance attributes."""
        cfg = self._raw
        env = cfg["environment"]
        air = cfg["aircraft"]
        sim = cfg["simulation"]
        dv  = cfg["design_variables"]
        opt = cfg["optimization"]
        msh = cfg["mesh"]

        self.vsp_path:          str = env.get("vsp_path", "AUTO")
        self.airfoil_file:      str = env["airfoil_file"]
        self.aero_results_file: str = env["aero_results_file"]
        self.opt_results_file:  str = env["opt_results_file"]
        self.debug_vsp_file:    str = env["debug_vsp_file"]
        self.polar_file:        str = env["polar_file"]

        self.weight_kg:        float = air["weight_kg"]
        self.wing_loading_min: float = air["wing_loading_min"]
        self.wing_loading_max: float = air["wing_loading_max"]

        self.rho:       float = sim["rho_kg_m3"]
        self.velocity:  float = sim["velocity_m_s"]
        self.viscosity: float = sim["viscosity"]
        self.mach:      float = sim["mach"]
        self.aoa:       float = sim["aoa_deg"]
        self.beta:      float = sim["beta_deg"]
        self.ncpu:      int   = sim["ncpu"]

        self.swarm_size:      int           = opt["swarm_size"]
        self.max_evaluations: int           = opt["max_evaluations"]
        self.step_size:       int           = opt["step_size"]
        self.random_seed:     Optional[int] = opt.get("random_seed", None)

        area_min = self.weight_kg / (2 * self.wing_loading_max)
        area_max = self.weight_kg / (2 * self.wing_loading_min)

        self.bounds: Dict[str, Tuple[float, float]] = {
            "semi_span": (dv["semi_span"]["min"],      dv["semi_span"]["max"]),
            "semi_area": (area_min,                    area_max),
            "taper":     (dv["taper"]["min"],          dv["taper"]["max"]),
            "sweep":     (dv["sweep"]["min"],          dv["sweep"]["max"]),
            "twist":     (dv["twist"]["min"],          dv["twist"]["max"]),
            "root_inc":  (dv["root_incidence"]["min"], dv["root_incidence"]["max"]),
        }

        self.n_vars:        int   = len(self.bounds)
        self.mutation_prob: float = 1.0 / self.n_vars

        self.spanwise_panels:  int   = msh["spanwise_panels"]
        self.chordwise_panels: int   = msh["chordwise_panels"]
        self.le_cluster:       float = msh["le_cluster"]
        self.te_cluster:       float = msh["te_cluster"]

        # ── Dynamic objectives and constraints ────────────────────────
        # Each objective  : {"quantity": str, "direction": "min"|"max"}
        # Each constraint : {"quantity": str, "operator": str, "value": float}
        self.objectives:    List[dict] = cfg["objectives"]
        self.constraints:   List[dict] = cfg.get("constraints", [])
        self.n_objectives:  int        = len(self.objectives)
        self.n_constraints: int        = len(self.constraints)

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        obj_summary = ", ".join(
            f"{o['direction']}({o['quantity']})" for o in self.objectives
        )
        return (
            f"OptimizationConfig('{self._path}', "
            f"objectives=[{obj_summary}], "
            f"constraints={self.n_constraints}, "
            f"swarm={self.swarm_size}, evals={self.max_evaluations})"
        )


# =============================================================================
# Class 2 — WingSimulator
# =============================================================================

class WingSimulator:
    """Owns all OpenVSP geometry building and VSPAERO CFD interactions."""

    _STDERR_LOG: str = os.path.join(tempfile.gettempdir(), "vspaero_stderr.log")

    def __init__(self, cfg: OptimizationConfig):
        self.cfg          = cfg
        self.call_count   = 0
        self.aero_writer  = None
        self.progress_bar = None

        self._vsp_path = self._find_vspaero_path()
        self._validate_environment()
        vsp.SetVSPAEROPath(self._vsp_path)

    # ------------------------------------------------------------------
    # Environment setup
    # ------------------------------------------------------------------

    def _find_vspaero_path(self) -> Optional[str]:
        if self.cfg.vsp_path != "AUTO":
            if os.path.exists(self.cfg.vsp_path):
                return self.cfg.vsp_path
            print(f"Warning: Configured vsp_path '{self.cfg.vsp_path}' not found. "
                  "Falling back to auto-discovery.")

        if "openvsp" in sys.modules:
            pkg_dir    = os.path.dirname(vsp.__file__)
            executable = "vspaero.exe" if os.name == "nt" else "vspaero"
            if os.path.exists(os.path.join(pkg_dir, executable)):
                print(f"Found VSPAERO in package directory: {pkg_dir}")
                return pkg_dir

        cmd      = "vspaero.exe" if os.name == "nt" else "vspaero"
        path_loc = shutil.which(cmd)
        if path_loc:
            found = os.path.dirname(path_loc)
            print(f"Found VSPAERO in system PATH: {found}")
            return found

        return None

    def _validate_environment(self) -> None:
        if self._vsp_path is None:
            print("Error: VSPAERO executable not found. "
                  "Set 'vsp_path' explicitly in optimizer_config.json.")
            sys.exit(1)
        print(f"Using VSPAERO path: {self._vsp_path}")

        if not os.path.exists(self.cfg.airfoil_file):
            print(f"Error: Airfoil file '{self.cfg.airfoil_file}' not found.")
            sys.exit(1)

    # ------------------------------------------------------------------
    # Output handling
    # ------------------------------------------------------------------

    @contextlib.contextmanager
    def _suppress_stdout_log_stderr(self):
        with open(os.devnull, "w") as devnull, \
             open(self._STDERR_LOG, "w") as errlog:
            old_out = os.dup(1)
            old_err = os.dup(2)
            try:
                os.dup2(devnull.fileno(), 1)
                os.dup2(errlog.fileno(),  2)
                yield
            finally:
                os.dup2(old_out, 1)
                os.dup2(old_err, 2)
                os.close(old_out)
                os.close(old_err)

    def _print_stderr_log(self, tail: int = 20) -> None:
        if not os.path.exists(self._STDERR_LOG):
            print("  (no stderr log found)")
            return
        with open(self._STDERR_LOG, "r") as f:
            lines = f.readlines()
        if not lines:
            print("  (stderr log is empty)")
            return
        snippet = lines[-tail:]
        print(f"  --- VSPAERO stderr (last {len(snippet)} lines) ---")
        for line in snippet:
            print("  " + line, end="")
        print("  --- end of log ---")

    # ------------------------------------------------------------------
    # Polar parser
    # ------------------------------------------------------------------

    @staticmethod
    def parse_polar(filepath: str) -> List[dict]:
        """Parses a VSPAERO .polar file; returns list of row dicts or [] on failure."""
        if not os.path.exists(filepath):
            return []

        with open(filepath, "r") as f:
            lines = f.readlines()

        header_idx = None
        for i, line in enumerate(lines):
            if line.strip().startswith("Beta"):
                header_idx = i
                break

        if header_idx is None:
            return []

        headers = lines[header_idx].split()
        col_idx = {name: idx for idx, name in enumerate(headers)}
        results = []

        for line in lines[header_idx + 1:]:
            cols = line.split()
            if len(cols) != len(headers):
                continue
            try:
                row = {name: float(cols[idx]) for name, idx in col_idx.items()}
                results.append(row)
            except ValueError:
                continue

        return results

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------

    def build_geometry(
        self,
        semi_span: float,
        semi_area: float,
        taper:     float,
        sweep:     float,
        twist:     float,
        root_inc:  float,
    ) -> Tuple[str, float]:
        vsp.ClearVSPModel()
        wing_id = vsp.AddGeom("WING", "")

        vsp.SetDriverGroup(
            wing_id, 1,
            vsp.SPAN_WSECT_DRIVER,
            vsp.AREA_WSECT_DRIVER,
            vsp.TAPER_WSECT_DRIVER,
        )
        vsp.Update()

        vsp.SetParmVal(wing_id, "Span",  "XSec_1", semi_span)
        vsp.SetParmVal(wing_id, "Area",  "XSec_1", semi_area)
        vsp.SetParmVal(wing_id, "Taper", "XSec_1", taper)
        vsp.SetParmVal(wing_id, "Sweep", "XSec_1", sweep)
        vsp.SetParmVal(wing_id, "Twist", "XSec_1", twist)
        vsp.SetParmVal(wing_id, "Twist", "XSec_0", root_inc)

        vsp.SetParmVal(wing_id, "SectTess_U", "XSec_1",    self.cfg.spanwise_panels)
        vsp.SetParmVal(wing_id, "Tess_W",     "Shape",     self.cfg.chordwise_panels)
        vsp.SetParmVal(wing_id, "LECluster",  "WingGeom",  self.cfg.le_cluster)
        vsp.SetParmVal(wing_id, "TECluster",  "WingGeom",  self.cfg.te_cluster)
        vsp.Update()

        mac = vsp.GetParmVal(wing_id, "MAC", "WingGeom")

        xsec_surf = vsp.GetXSecSurf(wing_id, 0)
        vsp.ChangeXSecShape(xsec_surf, 0, vsp.XS_FILE_AIRFOIL)
        vsp.ChangeXSecShape(xsec_surf, 1, vsp.XS_FILE_AIRFOIL)
        vsp.ReadFileAirfoil(vsp.GetXSec(xsec_surf, 0), self.cfg.airfoil_file)
        vsp.ReadFileAirfoil(vsp.GetXSec(xsec_surf, 1), self.cfg.airfoil_file)
        vsp.Update()

        vsp.WriteVSPFile(self.cfg.debug_vsp_file)
        return wing_id, mac

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def analyse(
        self,
        semi_span: float,
        semi_area: float,
        taper:     float,
        sweep:     float,
        twist:     float,
        root_inc:  float,
    ) -> dict:
        """
        Runs one full build → mesh → solve → parse cycle.
        Returns the complete polar row dict (all 47 raw columns + 6 derived quantities).
        Returns an empty dict {} on failure — caller must handle this.
        """
        self.call_count += 1

        if os.path.exists(self.cfg.polar_file):
            os.remove(self.cfg.polar_file)

        _, mac   = self.build_geometry(semi_span, semi_area, taper, sweep, twist, root_inc)
        reynolds = (self.cfg.rho * self.cfg.velocity * mac) / self.cfg.viscosity

        with self._suppress_stdout_log_stderr():
            self._run_mesh()
            self._run_solver(semi_span, semi_area, mac, reynolds)

        results = self._parse_results()

        # Always log the 4 key aero quantities to aero_results.csv
        if self.aero_writer is not None:
            self.aero_writer.writerow([
                self.call_count,
                results.get("CLtot",  0.0),
                results.get("CDtot",  0.0),
                results.get("CMytot", 0.0),
                results.get("L/D",    0.0),
            ])

        if self.progress_bar is not None:
            self.progress_bar.update(1)

        return results

    def save_geometry(
        self,
        semi_span: float,
        semi_area: float,
        taper:     float,
        sweep:     float,
        twist:     float,
        root_inc:  float,
    ) -> None:
        self.build_geometry(semi_span, semi_area, taper, sweep, twist, root_inc)

    # ------------------------------------------------------------------
    # Private VSPAERO steps
    # ------------------------------------------------------------------

    def _run_mesh(self) -> None:
        mesh = "VSPAEROComputeGeometry"
        vsp.SetAnalysisInputDefaults(mesh)
        vsp.SetIntAnalysisInput(mesh, "Symmetry", [2])
        vsp.ExecAnalysis(mesh)

    def _run_solver(
        self,
        semi_span: float,
        semi_area: float,
        mac:       float,
        reynolds:  float,
    ) -> None:
        name = "VSPAEROSweep"
        vsp.SetAnalysisInputDefaults(name)

        vsp.SetIntAnalysisInput(   name, "Symmetry", [2])
        vsp.SetIntAnalysisInput(   name, "NCPU",     [self.cfg.ncpu])
        vsp.SetIntAnalysisInput(   name, "GeomSet",  [0])
        vsp.SetDoubleAnalysisInput(name, "Rho",      [self.cfg.rho])

        vsp.SetDoubleAnalysisInput(name, "Sref", [2 * semi_area])
        vsp.SetDoubleAnalysisInput(name, "bref", [2 * semi_span])
        vsp.SetDoubleAnalysisInput(name, "cref", [mac])

        vsp.SetDoubleAnalysisInput(name, "AlphaStart", [self.cfg.aoa])
        vsp.SetDoubleAnalysisInput(name, "AlphaEnd",   [self.cfg.aoa])
        vsp.SetIntAnalysisInput(   name, "AlphaNpts",  [1])

        vsp.SetDoubleAnalysisInput(name, "BetaStart",  [self.cfg.beta])
        vsp.SetDoubleAnalysisInput(name, "BetaEnd",    [self.cfg.beta])
        vsp.SetIntAnalysisInput(   name, "BetaNpts",   [1])

        vsp.SetDoubleAnalysisInput(name, "MachStart",  [self.cfg.mach])
        vsp.SetDoubleAnalysisInput(name, "MachEnd",    [self.cfg.mach])
        vsp.SetIntAnalysisInput(   name, "MachNpts",   [1])

        vsp.SetDoubleAnalysisInput(name, "ReCref",     [reynolds])
        vsp.SetDoubleAnalysisInput(name, "ReCrefEnd",  [reynolds])
        vsp.SetIntAnalysisInput(   name, "ReCrefNpts", [1])

        vsp.ExecAnalysis(name)

    def _parse_results(self) -> dict:
        """
        Reads the polar file and returns the full row dict with derived quantities injected.
        Returns {} on any failure — _objective() treats an empty dict as a failed run.
        """
        if not os.path.exists(self.cfg.polar_file):
            print(f"Warning: VSPAERO produced no output for iteration {self.call_count}.")
            self._print_stderr_log()
            return {}

        rows = self.parse_polar(self.cfg.polar_file)
        if not rows:
            print(f"Warning: Polar file parse failed for iteration {self.call_count}.")
            return {}

        row = rows[0]  # single operating point — always one data row

        # Inject all derived quantities into the same dict
        for name, fn in DERIVED_QUANTITIES.items():
            try:
                row[name] = fn(row)
            except (ZeroDivisionError, KeyError, ValueError):
                row[name] = 0.0

        return row

    def __repr__(self) -> str:
        return (
            f"WingSimulator(vsp_path='{self._vsp_path}', "
            f"airfoil='{self.cfg.airfoil_file}', "
            f"calls={self.call_count})"
        )


# =============================================================================
# Class 3 — WingOptimizer
# =============================================================================

class WingOptimizer:
    """Runs the SMPSO optimisation loop and manages all result logging."""

    def __init__(self, cfg: OptimizationConfig, simulator: WingSimulator):
        self.cfg = cfg
        self.sim = simulator

    # ------------------------------------------------------------------
    # Objective function
    # ------------------------------------------------------------------

    def _objective(self, variables: list) -> Tuple[list, list]:
        """
        Fully dynamic Platypus objective function.

        Objectives and constraints are read entirely from cfg — no quantity
        names are hardcoded here. Platypus always minimises, so:
          - "min" objectives are passed as-is
          - "max" objectives are negated before passing

        Failed runs (empty results dict) are penalised with FAILED_RUN_PENALTY
        on every objective. The penalty is always positive so Platypus (which
        minimises) steers the swarm away regardless of direction.

        Constraints are expressed as  f(x) <= 0  for Platypus:
          <=  :  val - limit  <= 0
          >=  :  limit - val  <= 0
          ==  :  |val - limit| - EQUALITY_TOL  <= 0
        """
        semi_span, semi_area, taper, sweep, twist, root_inc = variables

        results = self.sim.analyse(semi_span, semi_area, taper, sweep, twist, root_inc)

        # ── Failed run ────────────────────────────────────────────────
        if not results:
            penalties_obj = [FAILED_RUN_PENALTY] * self.cfg.n_objectives
            penalties_con = [FAILED_RUN_PENALTY] * self.cfg.n_constraints
            return penalties_obj, penalties_con

        # ── Objectives ────────────────────────────────────────────────
        objectives = []
        for obj in self.cfg.objectives:
            val = results.get(obj["quantity"], 0.0)
            # Negate maximisation objectives so Platypus minimises correctly
            objectives.append(-val if obj["direction"] == "max" else val)

        # ── Constraints ───────────────────────────────────────────────
        # All expressed as  g(x) <= 0  (Platypus convention)
        constraints = []
        for con in self.cfg.constraints:
            val   = results.get(con["quantity"], 0.0)
            limit = con["value"]
            op    = con["operator"]
            if op == "<=":
                constraints.append(val - limit)           # val <= limit
            elif op == ">=":
                constraints.append(limit - val)           # val >= limit
            elif op == "==":
                constraints.append(abs(val - limit) - EQUALITY_TOL)  # |val - limit| <= tol

        return objectives, constraints

    # ------------------------------------------------------------------
    # Problem setup
    # ------------------------------------------------------------------

    def _build_problem(self) -> Problem:
        """Constructs the Platypus Problem from config — fully dynamic."""
        problem = Problem(
            self.cfg.n_vars,
            self.cfg.n_objectives,
            self.cfg.n_constraints,
        )
        problem.types[:]       = [Real(*b) for b in self.cfg.bounds.values()]
        problem.constraints[:] = ["<=0"] * self.cfg.n_constraints
        problem.function       = self._objective
        return problem

    # ------------------------------------------------------------------
    # Helpers — display labels
    # ------------------------------------------------------------------

    def _obj_display_label(self, obj: dict) -> str:
        """Human-readable label for an objective, e.g. 'max(CLtot)' → 'CLtot ↑'."""
        arrow = "↑" if obj["direction"] == "max" else "↓"
        return f"{obj['quantity']} {arrow}"

    def _obj_display_value(self, obj: dict, raw_platypus_value: float) -> float:
        """Recover the true physical value from the Platypus-internal (possibly negated) value."""
        return -raw_platypus_value if obj["direction"] == "max" else raw_platypus_value

    # ------------------------------------------------------------------
    # Main optimisation loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Runs SMPSO, logs results to two CSVs, and reports the Pareto front."""

        if self.cfg.random_seed is not None:
            random.seed(self.cfg.random_seed)
            print(f"Random seed: {self.cfg.random_seed}")

        total_runs = self.cfg.swarm_size * self.cfg.max_evaluations

        # ── Startup banner ────────────────────────────────────────────
        print("\n" + "=" * 62)
        print("Wing Optimization  —  SMPSO / VSPAERO Panel Method")
        print("=" * 62)

        print(f"\nObjectives ({self.cfg.n_objectives}):")
        for o in self.cfg.objectives:
            direction_word = "Maximise" if o["direction"] == "max" else "Minimise"
            print(f"  {direction_word:9s}  {o['quantity']}")

        if self.cfg.constraints:
            print(f"\nConstraints ({self.cfg.n_constraints}):")
            for c in self.cfg.constraints:
                eq_note = f"  [±{EQUALITY_TOL} tolerance]" if c["operator"] == "==" else ""
                print(f"  {c['quantity']}  {c['operator']}  {c['value']}{eq_note}")
        else:
            print("\nConstraints: none")

        print(f"\nDesign variables  : {list(self.cfg.bounds.keys())}")
        print(f"N variables       : {self.cfg.n_vars}")
        print(f"Swarm size        : {self.cfg.swarm_size}")
        print(f"Max evaluations   : {self.cfg.max_evaluations}")
        print(f"Total VSPAERO runs: {total_runs}  (~{total_runs * 7 // 60} min at 7 s/run)")
        print(f"Mutation prob.    : {self.cfg.mutation_prob:.4f}  (= 1/{self.cfg.n_vars})")
        print(f"NCPU per run      : {self.cfg.ncpu}")
        print("=" * 62 + "\n")

        pareto_front: list = []

        with open(self.cfg.aero_results_file, "w", newline="") as aero_f, \
             open(self.cfg.opt_results_file,  "w", newline="") as opt_f:

            aero_writer = csv.writer(aero_f)
            opt_writer  = csv.writer(opt_f)

            # aero CSV always logs the same 4 key quantities regardless of objectives
            aero_writer.writerow(["Iteration", "CLtot", "CDtot", "CMytot", "L/D"])

            # opt CSV header is built dynamically from config
            obj_headers = [self._obj_display_label(o) for o in self.cfg.objectives]
            con_headers = [
                f"con_{c['quantity']}_{c['operator']}_{c['value']}"
                for c in self.cfg.constraints
            ]
            opt_writer.writerow([
                "iteration", "pareto_size",
                *obj_headers,
                *con_headers,
                "semi_span", "semi_area", "taper",
                "sweep", "twist", "root_inc",
            ])

            self.sim.aero_writer  = aero_writer
            self.sim.progress_bar = tqdm(total=total_runs, desc="VSPAERO Runs", unit="run")

            problem   = self._build_problem()
            algorithm = SMPSO(
                problem,
                swarm_size=self.cfg.swarm_size,
                leader_size=self.cfg.swarm_size,
                mutation=PM(
                    probability=self.cfg.mutation_prob,
                    distribution_index=5,
                ),
            )

            try:
                for i in range(0, self.cfg.max_evaluations, self.cfg.step_size):
                    algorithm.run(self.cfg.step_size)

                    feasible = [
                        s for s in algorithm.result
                        if getattr(s, "feasible", False)
                    ]
                    pareto_front = nondominated(feasible) if feasible else []

                    for sol in pareto_front:
                        # Display-corrected objective values (undo negation for max objectives)
                        obj_vals = [
                            f"{self._obj_display_value(o, sol.objectives[j]):.6f}"
                            for j, o in enumerate(self.cfg.objectives)
                        ]
                        # Raw constraint slack values (<=0 means satisfied)
                        con_vals = [
                            f"{sol.constraints[k]:.6f}"
                            for k in range(self.cfg.n_constraints)
                        ]
                        opt_writer.writerow([
                            i + self.cfg.step_size,
                            len(pareto_front),
                            *obj_vals,
                            *con_vals,
                            *[f"{v:.6f}" for v in sol.variables],
                        ])
                    opt_f.flush()
                    aero_f.flush()

            except KeyboardInterrupt:
                print("\nOptimization interrupted by user.")
            finally:
                self.sim.progress_bar.close()

        self._report(pareto_front)

    # ------------------------------------------------------------------
    # Final report
    # ------------------------------------------------------------------

    def _report(self, pareto_front: list) -> None:
        """
        Prints the full Pareto front as a table, highlights the best solution
        on each individual objective, and saves one geometry per extreme point.
        """
        print("\nOptimization Complete.")

        if not pareto_front:
            print("\nNo feasible solution found satisfying all constraints.")
            print("  - Widen design variable bounds in optimizer_config.json")
            print("  - Relax constraint values")
            print("  - Increase swarm_size or max_evaluations")
            return

        # Sort by first objective ascending (Platypus internal value)
        front = sorted(pareto_front, key=lambda s: s.objectives[0])

        # ── Build dynamic table header ─────────────────────────────
        obj_labels = [self._obj_display_label(o) for o in self.cfg.objectives]
        dv_labels  = ["Span(m)", "Area(m²)", "Taper", "Sweep°", "Twist°", "RootInc°"]
        extra_labels = ["AR", "WL(kg/m²)"]
        all_labels = ["#"] + obj_labels + ["L/D"] + dv_labels + extra_labels

        # Fixed column width of 11 for all columns
        col_w = 11
        header_str = "".join(f"{h:>{col_w}}" for h in all_labels)

        print(f"\n=== Pareto Front  ({len(front)} non-dominated solutions) ===")
        print(header_str)
        print("-" * len(header_str))

        for idx, sol in enumerate(front, 1):
            p  = sol.variables
            ar = (2 * p[0]) ** 2 / (2 * p[1])
            wl = self.cfg.weight_kg / (2 * p[1])
            cl = sol_result_dict(sol, self.cfg).get("CLtot", float("nan"))
            cd = sol_result_dict(sol, self.cfg).get("CDtot", float("nan"))
            ld = cl / cd if cd > 0 else float("nan")

            obj_vals = [
                f"{self._obj_display_value(o, sol.objectives[j]):.4f}"
                for j, o in enumerate(self.cfg.objectives)
            ]
            dv_vals = [
                f"{p[0]:.4f}", f"{p[1]:.4f}", f"{p[2]:.4f}",
                f"{p[3]:.3f}", f"{p[4]:.3f}", f"{p[5]:.3f}",
            ]
            row_vals = (
                [str(idx)]
                + obj_vals
                + [f"{ld:.3f}"]
                + dv_vals
                + [f"{ar:.3f}", f"{wl:.4f}"]
            )
            print("".join(f"{v:>{col_w}}" for v in row_vals))

        # ── Anchor points — best on each individual objective ──────
        print("\n=== Best Solution per Objective ===")
        for j, obj in enumerate(self.cfg.objectives):
            # Best = lowest Platypus internal value on objective j
            best_sol = min(front, key=lambda s: s.objectives[j])
            label = self._obj_display_label(obj)
            print(f"\n  Best  {label}")
            self._print_solution(best_sol)

        # Save the geometry of the solution best on the FIRST objective
        primary = min(front, key=lambda s: s.objectives[0])
        p = primary.variables
        first_obj_label = self._obj_display_label(self.cfg.objectives[0])
        print(f"\nSaving geometry (best {first_obj_label}) to '{self.cfg.debug_vsp_file}'...")
        self.sim.save_geometry(p[0], p[1], p[2], p[3], p[4], p[5])
        print("Done.")

    # ------------------------------------------------------------------

    def _print_solution(self, sol) -> None:
        """Pretty-prints objectives and design variables for a single solution."""
        p  = sol.variables
        ar = (2 * p[0]) ** 2 / (2 * p[1])
        wl = self.cfg.weight_kg / (2 * p[1])

        for j, obj in enumerate(self.cfg.objectives):
            val = self._obj_display_value(obj, sol.objectives[j])
            print(f"    {self._obj_display_label(obj):20s}: {val:.6f}")

        print(f"    {'Semi-Span':20s}: {p[0]:.4f} m   (Full: {2*p[0]:.4f} m)")
        print(f"    {'Semi-Area':20s}: {p[1]:.4f} m²  (Full: {2*p[1]:.4f} m²)")
        print(f"    {'Taper Ratio':20s}: {p[2]:.4f}")
        print(f"    {'Sweep':20s}: {p[3]:.4f} deg")
        print(f"    {'Twist':20s}: {p[4]:.4f} deg")
        print(f"    {'Root Incidence':20s}: {p[5]:.4f} deg")
        print(f"    {'Aspect Ratio':20s}: {ar:.4f}")
        print(f"    {'Wing Loading':20s}: {wl:.4f} kg/m²")

    def __repr__(self) -> str:
        obj_summary = ", ".join(self._obj_display_label(o) for o in self.cfg.objectives)
        return (
            f"WingOptimizer(objectives=[{obj_summary}], "
            f"constraints={self.cfg.n_constraints}, "
            f"swarm={self.cfg.swarm_size}, "
            f"evals={self.cfg.max_evaluations}, "
            f"sim_calls={self.sim.call_count})"
        )


# =============================================================================
# Utility — reconstruct display values from a Pareto solution
# =============================================================================

def sol_result_dict(sol, cfg: OptimizationConfig) -> dict:
    """
    Reconstructs a minimal result dict from a Platypus solution for display
    purposes (L/D, AR etc. in _report table).
    Since Platypus stores only the objective values, not the full polar row,
    we can only recover the quantities that are objectives.
    CLtot and CDtot are returned if they are objectives; otherwise nan is used.
    """
    result = {}
    for j, obj in enumerate(cfg.objectives):
        q = obj["quantity"]
        result[q] = -sol.objectives[j] if obj["direction"] == "max" else sol.objectives[j]
    return result


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    cfg = OptimizationConfig("optimizer_config.json")
    sim = WingSimulator(cfg)
    opt = WingOptimizer(cfg, sim)
    opt.run()
