import sys
import os

# Add parent directory to path to enable imports from src
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym
from gymnasium import spaces

import numpy as np

from CFD.Aerodynamics import Aerodynamics
from Shape_Parametrization.airfoil_generator import generate_cst_airfoil


# Penalty reward returned when XFoil fails to converge or CST generation errors
NEGATIVE_REWARD = -1.0


class CFD_Env(gym.Env):
    """
    Custom Gymnasium environment for CST-parametrized airfoil shape optimization.

    The RL agent no longer manipulates raw (x, y) coordinates directly.
    Instead, it controls the CST (Class-Shape Transformation) weight vectors
    that parametrize the upper and lower surfaces of the airfoil.

    At every step:
      1. Agent outputs a delta for each CST weight.
      2. Deltas are added to the current weight vectors.
      3. generate_cst_airfoil() decodes weights → XFoil-ready coordinates.
      4. XFoil evaluates the objective metric, which becomes the reward.

    State  (observation): flat vector of all CST weights
                          [w_upper (degree+1,) | w_lower_free (degree,)]
                          total length = 2*degree + 1  (e.g. 15 for degree=7)

    Action              : flat delta vector of same shape as state
                          total length = 2*degree + 1  (e.g. 15 for degree=7)

    Reward              : Depends on objective parameter ('L/D', 'lift', or 'drag'),
                          or NEGATIVE_REWARD on failure
    """

    metadata = {"render_modes": ["human", "no_display"], "render_fps": 4}

    def __init__(self, cst_degree, num_points_per_surface,
                 w0_upper, w0_lower_free,
                 max_iterations, a_scaling,
                 valid_states_file_path, use_delta_r, objective='L/D'):
        """
        Parameters:
        -----------
        cst_degree             : int       - CST polynomial degree (e.g. 7)
        num_points_per_surface : int       - Points per surface for coordinate decoding (e.g. 50)
        w0_upper               : np.array  - Baseline upper surface weights, shape (degree+1,)
        w0_lower_free          : np.array  - Baseline lower surface free weights, shape (degree,)
                                             (A_L0 is derived internally as -A_U0)
        max_iterations         : int       - Steps per episode before termination
        a_scaling              : float     - Scalar multiplied with each action delta
        valid_states_file_path : str       - Path to dataset of valid CST weight rows
                                             (used only during training resets)
                                             Each row: [u0..u_d | l1..l_d], length = 2*degree+1
        use_delta_r            : bool      - If True, reward = change in metric rather than absolute metric
        objective              : str       - Reward objective: 'L/D', 'lift', or 'drag' (default: 'L/D')
        """
        super(CFD_Env, self).__init__()

        # CST parametrization dimensions
        self.cst_degree             = cst_degree
        self.num_points_per_surface = num_points_per_surface
        self.n_upper                = cst_degree + 1            # e.g. 8  for degree=7
        self.n_lower_free           = cst_degree                # e.g. 7  for degree=7
        self.n_weights              = self.n_upper + self.n_lower_free  # e.g. 15

        # Store baseline weights (used only at inference time via export_optimal_airfoil)
        self.w0_upper      = np.array(w0_upper,      dtype=np.float32)
        self.w0_lower_free = np.array(w0_lower_free, dtype=np.float32)

        # Current working weights — initialised to baseline, overwritten by reset() during training
        self.w_upper      = self.w0_upper.copy()
        self.w_lower_free = self.w0_lower_free.copy()

        # Gymnasium spaces
        # Action: one continuous delta per CST weight, normalised to [-1, 1] then scaled by a_scaling
        self.action_space = spaces.Box(
            low=-1, high=1, shape=(self.n_weights,), dtype=np.float32
        )
        # Observation: the flat CST weight vector; bounds are generous to allow exploration
        self.observation_space = spaces.Box(
            low=-2, high=2, shape=(self.n_weights,), dtype=np.float32
        )

        # Hyperparameters
        self.a_scaling             = a_scaling
        self.valid_states_file_path = valid_states_file_path
        self.max_iterations        = max_iterations
        self.use_delta_r           = use_delta_r
        self.objective             = objective  # 'L/D', 'lift', or 'drag'

        # Episode state
        self.iter        = 0
        self.prev_reward = 0.0
        self.new_reward  = 0.0
        self.prev_metric = None
        self.new_metric  = None

    # -------------------------------------------------------------------------
    # INTERNAL HELPERS
    # -------------------------------------------------------------------------

    def _weights_to_observation(self):
        """Concatenate current upper and lower_free weights into the observation vector."""
        return np.concatenate([self.w_upper, self.w_lower_free]).astype(np.float32)

    def _evaluate_metric(self, w_upper, w_lower_free):
        """
        Decode CST weights into XFoil coordinates and evaluate the objective metric.

        Returns (metric, valid), where valid is False if:
          - generate_cst_airfoil() raises any exception (e.g. assertion error)
          - XFoil fails to converge (returns None)
        
        Supported objectives:
          - 'L/D': Lift-to-drag ratio
          - 'lift': Lift coefficient (CL)
          - 'drag': Drag coefficient (CD)
        """
        try:
            airfoil_coordinates = generate_cst_airfoil(
                degree                 = self.cst_degree,
                num_points_per_surface = self.num_points_per_surface,
                upper_weights          = w_upper,
                lower_weights_free     = w_lower_free
            )
        except Exception:
            return None, False

        airfoil_name = 'air' + str(np.random.rand(1))[3:-1]
        airfoil      = Aerodynamics.Airfoil(airfoil_coordinates, airfoil_name)
        
        # Calculate reward based on objective
        if self.objective == 'L/D':
            metric = airfoil.get_L_by_D(Re=1e6)
        elif self.objective == 'lift':
            metric = airfoil.get_CL(Re=1e6)
        elif self.objective == 'drag':
            metric = airfoil.get_CD(Re=1e6)
        else:
            raise ValueError(f"Unknown objective: {self.objective}. Must be 'L/D', 'lift', or 'drag'.")

        if metric is None or not np.isfinite(metric):
            return None, False

        return float(metric), True

    def _metric_to_reward(self, metric):
        """Convert an aerodynamic metric to the scalar objective PPO maximizes."""
        if self.objective == 'drag':
            return -metric
        return metric

    def _generate_reward(self, w_upper, w_lower_free):
        """Backward-compatible scalar reward helper for external callers."""
        metric, valid = self._evaluate_metric(w_upper, w_lower_free)
        if not valid:
            return NEGATIVE_REWARD
        return self._metric_to_reward(metric)

    # -------------------------------------------------------------------------
    # GYMNASIUM INTERFACE
    # -------------------------------------------------------------------------

    def step(self, action):
        """
        Apply the agent's action (CST weight deltas) and return the new state.

        Parameters:
        -----------
        action : np.array, shape (n_weights,)
            Normalised deltas in [-1, 1] for each CST weight.
            Split into upper deltas (first n_upper) and lower_free deltas (remaining).

        Returns:
        --------
        observation : np.array  - Updated flat CST weight vector
        reward      : float     - L/D or delta-L/D with optional shaping
        terminated  : bool      - True when max_iterations reached
        truncated   : bool      - Always False (no early truncation)
        info        : dict      - Contains invalid_action=True when XFoil fails
        """
        action = np.array(action, dtype=np.float32)

        # Split action vector and apply scaled deltas to the CST weights
        delta_upper     = action[:self.n_upper]     * self.a_scaling
        delta_lower     = action[self.n_upper:]     * self.a_scaling

        old_w_upper      = self.w_upper.copy()
        old_w_lower_free = self.w_lower_free.copy()

        candidate_w_upper      = self.w_upper      + delta_upper
        candidate_w_lower_free = self.w_lower_free + delta_lower

        # Evaluate the candidate before committing it. Failed XFoil/CST states
        # are terminal boundary hits, not valid states to continue optimizing from.
        candidate_metric, candidate_valid = self._evaluate_metric(
            candidate_w_upper,
            candidate_w_lower_free
        )

        invalid_action = not candidate_valid
        if invalid_action:
            self.w_upper      = old_w_upper
            self.w_lower_free = old_w_lower_free
            reward = NEGATIVE_REWARD
            self.new_reward = NEGATIVE_REWARD
            self.new_metric = None
        else:
            self.w_upper      = candidate_w_upper
            self.w_lower_free = candidate_w_lower_free
            self.new_metric = candidate_metric
            self.new_reward = self._metric_to_reward(candidate_metric)

            # Absolute or delta reward
            if self.use_delta_r:
                reward = self.new_reward - self.prev_reward
                # Scale delta reward to reasonable range (typically -1 to +1 per step is good for PPO)
                reward = reward * 10.0  # Normalize to prevent large variance
            else:
                reward = self.new_reward
        
            self.prev_metric = self.new_metric
            self.prev_reward = self.new_reward

        observation = self._weights_to_observation()
        info        = {
            "invalid_action": invalid_action,
            "metric": self.new_metric,
            "objective_reward": self.new_reward,
        }

        self.iter += 1
        terminated = invalid_action or (self.iter >= self.max_iterations)
        truncated  = False

        return observation, reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        """
        Reset the environment for a new training episode.

        Loads a random valid CST weight vector from the dataset file.
        The dataset rows must be space-delimited with exactly (2*degree + 1) values:
            [A_U0, A_U1, ..., A_Ud, A_L1, A_L2, ..., A_Ld]

        NOTE: This method is called only during TRAINING (by the vectorised
        environment wrappers). It is intentionally NOT called during inference
        in export_optimal_airfoil.py, so that the agent always starts from the
        user-defined baseline weights w0_upper / w0_lower_free at inference time.
        """
        np.random.seed(seed)

        # Sample a random valid weight vector from the dataset
        raw = None
        metric = None
        for _ in range(100):
            candidate = read_random_line(self.valid_states_file_path)
            candidate_upper = candidate[:self.n_upper].astype(np.float32)
            candidate_lower_free = candidate[self.n_upper : self.n_upper + self.n_lower_free].astype(np.float32)
            metric, valid = self._evaluate_metric(candidate_upper, candidate_lower_free)
            if valid:
                raw = candidate
                break

        if raw is None:
            raise RuntimeError(
                "Could not sample a valid converged CST state from the dataset after 100 attempts."
            )

        self.w_upper      = raw[:self.n_upper].astype(np.float32)
        self.w_lower_free = raw[self.n_upper : self.n_upper + self.n_lower_free].astype(np.float32)

        # Initialise reward tracking for this episode
        self.prev_metric = metric
        self.prev_reward = self._metric_to_reward(metric)
        self.new_metric  = None
        self.new_reward  = 0.0
        self.iter        = 0

        return self._weights_to_observation(), {}

    def render(self):
        pass

    def close(self):
        pass


# =============================================================================
# UTILITY
# =============================================================================

def read_random_line(file_path):
    """
    Reads a uniformly random line from a text file and returns it as a
    NumPy float32 vector.

    The dataset file (CST_weights_as_rows.txt) must have one CST weight
    vector per line, space-delimited, with (2*degree + 1) values per row:
        A_U0  A_U1  ...  A_Ud  A_L1  A_L2  ...  A_Ld
    """
    with open(file_path, 'r') as f:
        num_lines = sum(1 for _ in f)

    if num_lines == 0:
        raise ValueError(f"No valid states found in dataset file: {file_path}")

    random_line_number = np.random.randint(0, num_lines)

    with open(file_path, 'r') as f:
        for line_num, line in enumerate(f):
            if line_num == random_line_number:
                return np.fromstring(line, dtype=float, sep=' ')
