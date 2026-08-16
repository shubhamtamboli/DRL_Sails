import subprocess
import numpy as np
import os
import time


class Airfoil:
    def __init__(self, airfoil_coordinates, airfoil_name):
        """
        Parameters:
        -----------
        airfoil_coordinates : np.ndarray
            Shape (N, 2) array of (x, z) coordinate pairs in XFoil ordering:
            Trailing Edge (upper) → Leading Edge → Trailing Edge (lower).
            These are produced directly by generate_cst_airfoil().
        airfoil_name : str
            Unique name used as the XFoil label and temp-file identifier.
        """
        self.coordinates = np.array(airfoil_coordinates)
        self.name = airfoil_name

    def get_aerodynamic_properties(self, Re, angle_of_attack=0):
        aerodynamic_properties = CFD(self, Re, angle_of_attack)
        return aerodynamic_properties

    def get_L_by_D(self, Re, angle_of_attack=0):
        aerodynamic_properties = self.get_aerodynamic_properties(Re, angle_of_attack)
        if aerodynamic_properties is None:
            return None
        try:
            CL_by_CD = aerodynamic_properties['CL'] / aerodynamic_properties['CD']
        except ZeroDivisionError:
            CL_by_CD = None
        return CL_by_CD

    def get_CL(self, Re, angle_of_attack=0):
        aerodynamic_properties = self.get_aerodynamic_properties(Re, angle_of_attack)
        if aerodynamic_properties is None:
            return None
        return aerodynamic_properties['CL']

    def get_CD(self, Re, angle_of_attack=0):
        aerodynamic_properties = self.get_aerodynamic_properties(Re, angle_of_attack)
        if aerodynamic_properties is None:
            return None
        return aerodynamic_properties['CD']

    def visualize(self):
        CFD(self, 1e6, angle_of_attack=0, visualize=True)


def CFD(airfoil, Re, angle_of_attack=0, visualize=False):
    """
    Runs XFoil on the given airfoil and returns aerodynamic coefficients.

    The coordinate array passed in via airfoil.coordinates can come from
    any source — raw control points or CST-decoded coordinates from
    generate_cst_airfoil(). This function is parametrization-agnostic.

    Parameters:
    -----------
    airfoil         : Airfoil  - Airfoil object with .coordinates and .name
    Re              : float    - Reynolds number (e.g. 1e6)
    angle_of_attack : float    - Angle of attack in degrees (default 0)
    visualize       : bool     - If True, launches XFoil in display mode

    Returns:
    --------
    aerodynamic_properties : dict or None
        {'CL': float, 'CD': float} on success, None on convergence failure
    """

    coordinate_file_directory = 'Airfoil_Coordinates'
    aerodynamics_module_directory = os.path.dirname(__file__)

    airfoil_coord_filename = airfoil.name + '.dat'
    coordinate_dir = os.path.join(aerodynamics_module_directory, coordinate_file_directory)
    os.makedirs(coordinate_dir, exist_ok=True)

    airfoil_save_path = os.path.join(
        coordinate_dir,
        airfoil_coord_filename
    )
    xfoil_file_path = os.path.join(coordinate_file_directory, airfoil_coord_filename)

    # Save the airfoil coordinate file for XFoil to load
    # Space-delimited format is required; generate_cst_airfoil() already produces
    # the correct (x, z) ordering so no further transformation is needed here
    np.savetxt(airfoil_save_path, airfoil.coordinates)

    # Launch XFoil as a subprocess
    xfoil_path = os.path.join(os.path.dirname(__file__), 'xfoil.exe')
    try:
        xfoil = subprocess.Popen(
            [xfoil_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=aerodynamics_module_directory
        )
    except Exception:
        try:
            os.remove(airfoil_save_path)
        except Exception:
            pass
        return None

    # CFD solver parameters
    panel_count              = 120
    LE_TE_panel_density_ratio = 1
    Reynolds_num             = Re
    max_iter_count           = 100

    # XFoil command sequence
    command_list = [
        'PLOP\n',                                   # Go to plotting options menu
        'G\n',                                      # Switch off graphical display
        '\n',
        f'load {xfoil_file_path}\n',                # Load the airfoil coordinate file
        f'{airfoil.name}\n',                        # Set airfoil name in XFoil
        'PPAR\n',                                   # Go to panel refinement menu
        f'n {panel_count}\n',                       # Set panel count
        f't {LE_TE_panel_density_ratio}\n',         # Set LE/TE panel density ratio
        '\n',
        '\n',
        'OPER\n',                                   # Go to operations menu
        'visc\n'
        f'{Reynolds_num}\n'
        f'iter {max_iter_count}\n'
        'PACC\n'                                    # Enable polar accumulation
        '\n',
        '\n',
        f'alfa {angle_of_attack}\n',                # Set angle of attack and run
        'PLIS\n',                                   # Print polar list
        '\n',
        'QUIT\n'
    ]

    if visualize:
        command_list = command_list[3:-1]

    # Send commands to XFoil
    xfoil.stdin.write(''.join(command_list))
    xfoil.stdin.flush()
    xfoil.stdin.close()

    if visualize:
        time.sleep(2)

    # Collect XFoil output; kill if stuck on convergence
    try:
        try:
            xfoil_stdout, xfoil_stderr = xfoil.communicate(timeout=5.0)
        except subprocess.TimeoutExpired:
            xfoil.kill()
            try:
                xfoil.communicate(timeout=1.0)
            except Exception:
                pass
            aerodynamic_properties = None
        else:
            aerodynamic_properties = parse_xfoil_coefficients(xfoil_stdout)
    finally:
        try:
            os.remove(airfoil_save_path)
        except Exception:
            pass
        return aerodynamic_properties


def parse_xfoil_coefficients(xfoil_stdout):
    """
    Extract CL and CD from XFoil polar output.

    Returns None when the output is incomplete, malformed, or did not contain
    a converged polar row.
    """
    lines = xfoil_stdout.splitlines()

    # Polar rows begin with alpha and contain at least alpha, CL, and CD.
    # Search from the end to avoid relying on a fixed output line offset.
    for line in reversed(lines):
        fields = line.split()
        if len(fields) < 3:
            continue
        try:
            alpha = float(fields[0])
            cl = float(fields[1])
            cd = float(fields[2])
        except ValueError:
            continue
        if np.isfinite(alpha) and np.isfinite(cl) and np.isfinite(cd):
            return {'CL': cl, 'CD': cd}

    return None
