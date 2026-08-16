import numpy as np
from scipy.special import comb


class CST_Curve:
    def __init__(self, coefficients, N1=0.5, N2=1.0):
        """
        Initialises a dynamic-degree CST surface curve.

        Parameters:
        - coefficients: List or 1D array of weight variables (A_0, A_1, ..., A_n).
        - N1, N2: Class function exponents. Default (0.5, 1.0) is for a rounded nose
                  and sharp trailing edge (standard airfoil).
        """
        self.A = np.array(coefficients)
        self.K = len(self.A)        # Number of control points / weights
        self.degree = self.K - 1    # Polynomial degree (N)
        self.N1 = N1
        self.N2 = N2

        # Precompute the fixed Bernstein Basis Matrix for this specific degree
        self.Basis_mat = self._generate_basis_matrix(self.degree)

    def _generate_basis_matrix(self, degree):
        """
        Dynamically generates the characteristic/basis matrix for any Bernstein
        polynomial degree. Maps exactly to your Cubic_Bezier layout where
        T_mat goes [t**0, t**1, t**2, t**3].
        """
        n = degree
        M = np.zeros((n + 1, n + 1))

        # Fill the matrix using the binomial expansion of the Bernstein Polynomial:
        # B_{i,n}(t) = comb(n, i) * t^i * (1-t)^(n-i)
        for i in range(n + 1):
            c_ni = comb(n, i)
            for j in range(n - i + 1):
                sign = (-1) ** j
                c_nj = comb(n - i, j)
                # The power of t is (i + j)
                M[i + j, i] += c_ni * c_nj * sign
        return M

    def generate_points_at_tvals(self, t):
        """
        Generates coordinates at specific parametric values (t can be an array
        or a float). For an airfoil, 't' represents the chordwise coordinate
        (x/c) from 0 to 1.
        """
        t = np.atleast_1d(t)

        # 1. Evaluate the Class Function envelope using instance variables
        Class_fn = (t ** self.N1) * ((1.0 - t) ** self.N2)

        # 2. Dynamically build the Vandermonde-like parametric time matrix
        #    [t**0, t**1, ..., t**n]
        T_mat = np.vstack([t ** p for p in range(self.degree + 1)]).T

        # 3. Calculate the Shape Function component using matrix multiplication
        Shape_fn = T_mat @ self.Basis_mat @ self.A

        # 4. Multiply Class Function by Shape Function to get vertical coordinate (z/c)
        generated_z = Class_fn * Shape_fn

        # Return both coordinates as a stacked array (x, z)
        return np.vstack((t, generated_z)).T

    def generate_points(self, total_points):
        """Generates an evenly spaced array of surface points from nose to tail."""
        t = np.linspace(0, 1, total_points)
        return self.generate_points_at_tvals(t)


class Quadratic_Bezier:

    Characteristic_mat = np.array([[1, 0, 0], [-2, 2, 0], [1, -2, 1]])

    def __init__(self, P0, P1, P2):
        self.P0 = np.array(P0)
        self.P1 = np.array(P1)
        self.P2 = np.array(P2)
        self.ControlPoints_mat = np.vstack((self.P0, self.P1, self.P2))

    def generate_points(self, total_points):
        t = np.linspace(0, 1, total_points)
        T_mat = np.vstack((t ** 0, t, t ** 2)).T
        generated_points = T_mat @ Quadratic_Bezier.Characteristic_mat @ self.ControlPoints_mat
        return generated_points

    def generate_points_at_tvals(self, t):
        T_mat = np.vstack((t ** 0, t, t ** 2)).T
        generated_points = T_mat @ Quadratic_Bezier.Characteristic_mat @ self.ControlPoints_mat
        return generated_points


class Cubic_Bezier:

    Characteristic_mat = np.array([[1, 0, 0, 0], [-3, 3, 0, 0], [3, -6, 3, 0], [-1, 3, -3, 1]])

    def __init__(self, P0, P1, P2, P3):
        self.P0 = np.array(P0)
        self.P1 = np.array(P1)
        self.P2 = np.array(P2)
        self.P3 = np.array(P3)
        self.ControlPoints_mat = np.vstack((self.P0, self.P1, self.P2, self.P3))

    def generate_points(self, total_points):
        t = np.linspace(0, 1, total_points)
        T_mat = np.vstack((t ** 0, t, t ** 2, t ** 3)).T
        generated_points = T_mat @ Cubic_Bezier.Characteristic_mat @ self.ControlPoints_mat
        return generated_points

    def generate_points_at_tvals(self, t):
        T_mat = np.vstack((t ** 0, t, t ** 2, t ** 3)).T
        generated_points = T_mat @ Cubic_Bezier.Characteristic_mat @ self.ControlPoints_mat
        return generated_points


class CatmullRom_curve:

    Characteristic_mat = (1 / 2) * np.array([[0, 2, 0, 0], [-1, 0, 1, 0],
                                               [2, -5, 4, -1], [-1, 3, -3, 1]])

    def __init__(self, P0, P1, P2, P3):
        self.P0 = np.array(P0)
        self.P1 = np.array(P1)
        self.P2 = np.array(P2)
        self.P3 = np.array(P3)
        self.ControlPoints_mat = np.vstack((self.P0, self.P1, self.P2, self.P3))

    def generate_points(self, total_points):
        t = np.linspace(0, 1, total_points)
        T_mat = np.vstack((t ** 0, t, t ** 2, t ** 3)).T
        generated_points = T_mat @ CatmullRom_curve.Characteristic_mat @ self.ControlPoints_mat
        return generated_points

    def generate_points_at_tvals(self, t):
        T_mat = np.vstack((t ** 0, t, t ** 2, t ** 3)).T
        generated_points = T_mat @ CatmullRom_curve.Characteristic_mat @ self.ControlPoints_mat
        return generated_points


class B_Spline_curve:

    Characteristic_mat = (1 / 6) * np.array([[1, 4, 1, 0], [-3, 0, 3, 0],
                                               [3, -6, 3, 0], [-1, 3, -3, 1]])

    def __init__(self, P0, P1, P2, P3):
        self.P0 = np.array(P0)
        self.P1 = np.array(P1)
        self.P2 = np.array(P2)
        self.P3 = np.array(P3)
        self.ControlPoints_mat = np.vstack((self.P0, self.P1, self.P2, self.P3))

    def generate_points(self, total_points):
        t = np.linspace(0, 1, total_points)
        T_mat = np.vstack((t ** 0, t, t ** 2, t ** 3)).T
        generated_points = T_mat @ B_Spline_curve.Characteristic_mat @ self.ControlPoints_mat
        return generated_points

    def generate_points_at_tvals(self, t):
        T_mat = np.vstack((t ** 0, t, t ** 2, t ** 3)).T
        generated_points = T_mat @ B_Spline_curve.Characteristic_mat @ self.ControlPoints_mat
        return generated_points
