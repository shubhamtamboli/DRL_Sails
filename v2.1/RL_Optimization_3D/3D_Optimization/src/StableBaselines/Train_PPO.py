import sys
import os

# Add current directory to Python path for local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from CFD_Gym_Env import CFD_Env

# Add parent directory to path so shared modules can be found
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from CFD.Aerodynamics import Aerodynamics
from ExportOptAirfoil.export_optimal_airfoil import export_optimal_airfoil


# =============================================================================
# USER CONFIGURATION
# Edit this section to change training behavior.
# =============================================================================

# ---------- Run naming ----------
# Base name used for model folders, TensorBoard logs, and exported wing files.
ALGORITHM_NAME = "PPO_VSPWing"

# ---------- Baseline wing geometry ----------
# Geometry is entered as a semi-wing. VSPAERO reference area/span are doubled
# inside Aerodynamics.py.
# Initial wing planform and twist variables used before the agent starts modifying the design.
BASELINE_GEOMETRY = {
    "semi_span": 5.0,
    "semi_area": 5.0,
    "taper": 1.0,
    "sweep": 0.0,
    "root_incidence": 0.0,
    "tip_twist": 0.0,
}

# ---------- Baseline CST airfoil sections ----------
# Define one section per spanwise station from root to tip.
# Each upper/lower list must contain Aerodynamics.CST_DEGREE + 1 values.
# Initial CST airfoil sections; the number of dictionaries here defines wing section count.
BASELINE_CST_SECTIONS = [
    {
        "name": "root",
        "upper": [0.180, 0.170, 0.148, 0.124, 0.102, 0.078],
        "lower": [-0.160, -0.150, -0.130, -0.110, -0.092, -0.072],
    },
    {
        "name": "inboard",
        "upper": [0.180, 0.170, 0.148, 0.124, 0.102, 0.078],
        "lower": [-0.160, -0.150, -0.130, -0.110, -0.092, -0.072],
    },
    {
        "name": "outboard",
        "upper": [0.180, 0.170, 0.148, 0.124, 0.102, 0.078],
        "lower": [-0.160, -0.150, -0.130, -0.110, -0.092, -0.072],
    },
    {
        "name": "tip",
        "upper": [0.180, 0.170, 0.148, 0.124, 0.102, 0.078],
        "lower": [-0.160, -0.150, -0.130, -0.110, -0.092, -0.072],
    },
]

# ---------- Design variable bounds ----------
# Bounds are managed centrally in CFD.Aerodynamics.Aerodynamics.
# To override bounds for a specific training run, modify Aerodynamics.py
# or pass custom bounds via environment configuration.

# ---------- Environment and reward ----------
# Maximum number of agent actions allowed in one episode.
MAX_ITERATIONS = 50
# Multiplier applied to the default per-variable action step sizes.
ACTION_SCALE_MULTIPLIER = 1.0
# If True, reward is the improvement from the previous valid state instead of the absolute metric.
USE_DELTA_REWARD = True
# Aerodynamic target optimized by PPO; valid options are "L/D", "lift", and "drag".
OBJECTIVE = "L/D"  # options: "L/D", "lift", "drag"
# Dataset file used for random episode resets inside StableBaselines/Dataset.
VALID_STATES_FILENAME = "Wing_design_vectors_as_rows.txt"

# ---------- Parallelization ----------
# VSPAERO runs are much heavier than XFoil. Start single-process by default
# to avoid nested CPU over-subscription; increase only after a smoke test.
# If True, collect rollouts using multiple environment worker processes.
PARALLELIZE = False
# Number of parallel environment workers used when PARALLELIZE=True.
NUM_CPU = 1

# ---------- PPO policy and training ----------
# If True, use NETWORK_ARCH for both policy and value networks.
USE_CUSTOM_POLICY = True
# Hidden-layer sizes for the PPO policy and value MLPs.
NETWORK_ARCH = [256,256,256]
# Number of rollout steps collected before each PPO update.
CHECKPOINT_TIMESTEPS = 512
# Number of PPO rollout/update cycles to run.
TRAINING_UPDATES = 100
# Number of gradient epochs PPO performs per collected rollout batch.
PPO_N_EPOCHS = 10
# Entropy bonus coefficient that encourages policy exploration.
ENTROPY_COEF = 0.01
# Optimizer learning rate for PPO.
LEARNING_RATE = 3e-4
# Stable-Baselines verbosity level.
VERBOSE = 1
# If True, show Stable-Baselines progress bars during training.
SHOW_PROGRESS_BAR = True

# ---------- Output paths and export ----------
# Root directory where trained PPO checkpoints are saved.
MODELS_ROOT = os.path.join(os.path.dirname(__file__), "Models")
# Directory where TensorBoard logs are saved.
LOG_DIR = os.path.join(os.path.dirname(__file__), "Logs")
# If True, run deterministic inference after training and export the best wing.
EXPORT_AFTER_TRAINING = True
# Filename pattern for the exported optimized VSP wing.
EXPORT_FILENAME_TEMPLATE = "optimal_wing_{algorithm_name}.vsp3"





def build_baseline_wing_design():
    """Builds the baseline wing design from the editable config above."""
    design = Aerodynamics.default_wing_design()
    design.update(BASELINE_GEOMETRY)
    design["sections"] = BASELINE_CST_SECTIONS
    return design


def make_env(
    baseline_design_vector,
    max_iterations,
    a_scaling,
    valid_states_file_path,
    use_delta_r,
    objective="L/D",
) -> gym.Env:
    """Factory used by Stable-Baselines vectorized environment wrappers."""
    env = CFD_Env(
        baseline_design_vector=baseline_design_vector,
        max_iterations=max_iterations,
        a_scaling=a_scaling,
        valid_states_file_path=valid_states_file_path,
        use_delta_r=use_delta_r,
        objective=objective,
    )
    env.reset()
    return env


if __name__ == "__main__":

    baseline_wing_design = build_baseline_wing_design()
    baseline_design_vector = Aerodynamics.wing_design_to_vector(baseline_wing_design)

    valid_states_file_path = os.path.join(
        os.path.dirname(__file__),
        "Dataset",
        VALID_STATES_FILENAME,
    )

    algorithm_name = ALGORITHM_NAME
    policy_kwargs = dict(net_arch=dict(pi=NETWORK_ARCH, vf=NETWORK_ARCH))
    if not USE_CUSTOM_POLICY:
        policy_kwargs = None

    if USE_DELTA_REWARD:
        algorithm_name = algorithm_name + "_DeltaR"

    if PARALLELIZE:
        algorithm_name = algorithm_name + "_Parallel"
        training_env = make_vec_env(
            lambda: make_env(
                baseline_design_vector,
                MAX_ITERATIONS,
                ACTION_SCALE_MULTIPLIER,
                valid_states_file_path,
                USE_DELTA_REWARD,
                OBJECTIVE,
            ),
            n_envs=NUM_CPU,
            vec_env_cls=SubprocVecEnv,
        )
    else:
        training_env = CFD_Env(
            baseline_design_vector=baseline_design_vector,
            max_iterations=MAX_ITERATIONS,
            a_scaling=ACTION_SCALE_MULTIPLIER,
            valid_states_file_path=valid_states_file_path,
            use_delta_r=USE_DELTA_REWARD,
            objective=OBJECTIVE,
        )
        training_env.reset()

    if USE_CUSTOM_POLICY:
        algorithm_name = algorithm_name + "_PolicyArch" + "_".join(map(str, NETWORK_ARCH))

    models_dir = os.path.join(MODELS_ROOT, algorithm_name)
    os.makedirs(models_dir, exist_ok=True)

    model = PPO(
        "MlpPolicy",
        training_env,
        verbose=VERBOSE,
        tensorboard_log=LOG_DIR,
        policy_kwargs=policy_kwargs,
        n_steps=CHECKPOINT_TIMESTEPS,
        n_epochs=PPO_N_EPOCHS,
        ent_coef=ENTROPY_COEF,
        learning_rate=LEARNING_RATE,
    )

    print("\n" + "=" * 80)
    print(f"Starting PPO training - {TRAINING_UPDATES} updates x {CHECKPOINT_TIMESTEPS} timesteps")
    print(f"VSP wing design variables: {len(baseline_design_vector)}")
    print(f"CST sections: {len(BASELINE_CST_SECTIONS)}  |  CST degree: {Aerodynamics.CST_DEGREE}")
    print(f"Parallel envs: {NUM_CPU if PARALLELIZE else 1}")
    print(f"Dataset: {valid_states_file_path}")
    print("=" * 80 + "\n")

    for i in range(1, TRAINING_UPDATES + 1):
        model.learn(
            total_timesteps=CHECKPOINT_TIMESTEPS,
            reset_num_timesteps=False,
            tb_log_name=algorithm_name,
            progress_bar=SHOW_PROGRESS_BAR,
        )
        total_env_steps = CHECKPOINT_TIMESTEPS * (NUM_CPU if PARALLELIZE else 1) * i
        model.save(f"{models_dir}/{total_env_steps}")

    if not EXPORT_AFTER_TRAINING:
        print("\nTraining complete. Export skipped because EXPORT_AFTER_TRAINING=False.")
        raise SystemExit(0)

    print("\n" + "=" * 80)
    print("Training complete. Exporting optimized VSP wing from baseline...")
    print("=" * 80 + "\n")

    final_env_steps = CHECKPOINT_TIMESTEPS * (NUM_CPU if PARALLELIZE else 1) * TRAINING_UPDATES
    final_model_path = f"{models_dir}/{final_env_steps}.zip"

    export_optimal_airfoil(
        model_path=final_model_path,
        baseline_design_vector=baseline_design_vector,
        max_iterations=MAX_ITERATIONS,
        a_scaling=ACTION_SCALE_MULTIPLIER,
        use_delta_r=USE_DELTA_REWARD,
        objective=OBJECTIVE,
        output_filename=EXPORT_FILENAME_TEMPLATE.format(algorithm_name=algorithm_name),
    )

    print("\n" + "=" * 80)
    print("Optimized VSP wing exported successfully.")
    print("=" * 80)
