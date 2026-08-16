"""
export_wing_from_vector.py
==========================
Reads a design vector from a text file and exports the corresponding VSP wing geometry.

Usage:
    python export_wing_from_vector.py <design_vector_file> [output_dir]

Examples:
    python export_wing_from_vector.py optimal_wing_PPO_VSPWing_DeltaR_PolicyArch64_64_design_vector.txt
    python export_wing_from_vector.py design_vector.txt ./output/
"""

import sys
import os
from pathlib import Path

import numpy as np

# Add parent directory to path to enable imports from src
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from CFD.Aerodynamics import Aerodynamics


def read_design_vector(file_path: str) -> np.ndarray:
    """Reads a design vector from a space-separated text file."""
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Design vector file not found: {file_path}")
    
    with open(file_path, "r") as f:
        line = f.read().strip()
    
    design_vector = np.array(line.split(), dtype=np.float32)
    return design_vector


def export_wing_from_vector(design_vector_file: str, output_dir: str = None) -> Path:
    """
    Reads a design vector from a file and exports the wing geometry as a .vsp3 file.
    
    Args:
        design_vector_file: Path to the design vector text file (space-separated floats)
        output_dir: Directory to save the .vsp3 file. Defaults to the script's directory.
    
    Returns:
        Path to the generated .vsp3 file
    """
    design_vector = read_design_vector(design_vector_file)
    
    if output_dir is None:
        output_dir = Path(__file__).parent
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    wing_design = Aerodynamics.vector_to_wing_design(design_vector, clip=True)
    
    wing_name = Path(design_vector_file).stem.replace("_design_vector", "")
    wing_id, mac, vsp_file = Aerodynamics.build_vsp_geometry(
        wing_design,
        output_dir=output_dir,
        wing_name=wing_name
    )
    
    return vsp_file


def main():
    """Command-line interface."""
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    
    design_vector_file = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None
    
    try:
        vsp_file = export_wing_from_vector(design_vector_file, output_dir)
        print(f"✓ Wing geometry exported: {vsp_file}")
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
