import sys
import os

# Add parent directory to path to enable imports from src
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gymnasium as gym
from gymnasium import spaces

import numpy as np

from CFD.Aerodynamics import Aerodynamics


# Penalty reward returned when VSP geometry creation or VSPAERO evaluation fails.
NEGATIVE_REWARD = -1.0


class CFD_Env(gym.Env):
    """
    Gymnasium environment for OpenVSP/VSPAERO wing optimization.

    The agent controls a flat wing design vector:

        [semi_span, semi_area, taper, sweep, root_incidence, tip_twist,
         section_0 upper CST, section_0 lower CST,
         section_1 upper CST, section_1 lower CST, ...]

    Flight condition, mesh settings, and solver settings are fixed inside
    CFD.Aerodynamics.Aerodynamics. Each valid step builds a VSP wing, runs
    VSPAERO, and returns the requested aerodynamic objective.
    """

    metadata = {"render_modes": ["human", "no_display"], "render_fps": 4}

    def __init__(
        self,
        baseline_design_vector,
        max_iterations,
        a_scaling,
        valid_states_file_path,
        use_delta_r,
        objective="L/D",
    ):
        super(CFD_Env, self).__init__()

        self.num_sections = Aerodynamics.infer_num_sections_from_vector(baseline_design_vector)
        self.baseline_design_vector = Aerodynamics.clip_design_vector(
            np.array(baseline_design_vector, dtype=np.float32),
            num_sections=self.num_sections,
        )
        self.design_vector = self.baseline_design_vector.copy()
        self.n_design_variables = Aerodynamics.design_vector_size(self.num_sections)

        if len(self.baseline_design_vector) != self.n_design_variables:
            raise ValueError(
                f"Expected baseline design length {self.n_design_variables}, "
                f"got {len(self.baseline_design_vector)}"
            )

        low, high = Aerodynamics.get_design_bounds(self.num_sections)
        self.observation_space = spaces.Box(low=low, high=high, shape=(self.n_design_variables,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1, high=1, shape=(self.n_design_variables,), dtype=np.float32)

        if np.isscalar(a_scaling):
            self.action_scale_vector = Aerodynamics.get_action_scale_vector(
                float(a_scaling),
                num_sections=self.num_sections,
            )
        else:
            self.action_scale_vector = np.array(a_scaling, dtype=np.float32)
            if len(self.action_scale_vector) != self.n_design_variables:
                raise ValueError(
                    f"Expected action scaling length {self.n_design_variables}, "
                    f"got {len(self.action_scale_vector)}"
                )

        self.valid_states_file_path = valid_states_file_path
        self.max_iterations = max_iterations
        self.use_delta_r = use_delta_r
        self.objective = objective

        self.iter = 0
        self.prev_reward = 0.0
        self.new_reward = 0.0
        self.prev_metric = None
        self.new_metric = None

    # -------------------------------------------------------------------------
    # INTERNAL HELPERS
    # -------------------------------------------------------------------------

    def _design_to_observation(self):
        return self.design_vector.astype(np.float32)

    def _evaluate_metric(self, design_vector):
        properties = Aerodynamics.evaluate_wing_design(design_vector)
        metric = Aerodynamics.get_metric_from_properties(properties, self.objective)

        if metric is None or not np.isfinite(metric):
            return None, False

        return float(metric), True

    def _metric_to_reward(self, metric):
        if self.objective == "drag":
            return -metric
        return metric

    def _generate_reward(self, design_vector):
        metric, valid = self._evaluate_metric(design_vector)
        if not valid:
            return NEGATIVE_REWARD
        return self._metric_to_reward(metric)

    # -------------------------------------------------------------------------
    # GYMNASIUM INTERFACE
    # -------------------------------------------------------------------------

    def step(self, action):
        action = np.array(action, dtype=np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)

        old_design_vector = self.design_vector.copy()
        candidate_design_vector = Aerodynamics.clip_design_vector(
            self.design_vector + action * self.action_scale_vector,
            num_sections=self.num_sections,
        )

        candidate_metric, candidate_valid = self._evaluate_metric(candidate_design_vector)

        invalid_action = not candidate_valid
        if invalid_action:
            self.design_vector = old_design_vector
            reward = NEGATIVE_REWARD
            self.new_reward = NEGATIVE_REWARD
            self.new_metric = None
        else:
            self.design_vector = candidate_design_vector
            self.new_metric = candidate_metric
            self.new_reward = self._metric_to_reward(candidate_metric)

            if self.use_delta_r:
                reward = (self.new_reward - self.prev_reward) * 10.0
            else:
                reward = self.new_reward

            self.prev_metric = self.new_metric
            self.prev_reward = self.new_reward

        observation = self._design_to_observation()
        info = {
            "invalid_action": invalid_action,
            "metric": self.new_metric,
            "objective_reward": self.new_reward,
            "design_vector": self.design_vector.copy(),
        }

        self.iter += 1
        terminated = invalid_action or (self.iter >= self.max_iterations)
        truncated = False

        return observation, reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = np.random.default_rng(seed)

        raw = None
        metric = None
        if self.valid_states_file_path:
            for _ in range(100):
                candidate = read_random_line(self.valid_states_file_path)
                if len(candidate) != self.n_design_variables:
                    continue
                candidate = Aerodynamics.clip_design_vector(candidate, num_sections=self.num_sections)
                metric, valid = self._evaluate_metric(candidate)
                if valid:
                    raw = candidate
                    break

        if raw is None:
            # Fallback for first runs before a validated dataset exists.
            for _ in range(100):
                candidate = self.baseline_design_vector + rng.normal(
                    loc=0.0,
                    scale=self.action_scale_vector * 3.0,
                    size=self.n_design_variables,
                ).astype(np.float32)
                candidate = Aerodynamics.clip_design_vector(candidate, num_sections=self.num_sections)
                metric, valid = self._evaluate_metric(candidate)
                if valid:
                    raw = candidate
                    break

        if raw is None:
            raise RuntimeError(
                "Could not sample a valid converged VSPAERO wing state after 100 attempts."
            )

        self.design_vector = raw.astype(np.float32)
        self.prev_metric = metric
        self.prev_reward = self._metric_to_reward(metric)
        self.new_metric = None
        self.new_reward = 0.0
        self.iter = 0

        return self._design_to_observation(), {}

    def render(self):
        pass

    def close(self):
        pass


def read_random_line(file_path):
    """Reads a uniformly random space-delimited design-vector row."""
    with open(file_path, "r") as f:
        num_lines = sum(1 for _ in f)

    if num_lines == 0:
        raise ValueError(f"No valid states found in dataset file: {file_path}")

    random_line_number = np.random.randint(0, num_lines)

    with open(file_path, "r") as f:
        for line_num, line in enumerate(f):
            if line_num == random_line_number:
                return np.fromstring(line, dtype=np.float32, sep=" ")

    raise RuntimeError(f"Could not read random line {random_line_number} from {file_path}")
