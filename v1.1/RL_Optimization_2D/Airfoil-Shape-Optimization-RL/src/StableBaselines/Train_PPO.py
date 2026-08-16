import sys   # Module for system-specific parameters and functions
import os    # Module for operating system interactions and file path operations

# Add current directory to Python path for local imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gymnasium as gym                                          # Standard RL environment toolkit
from stable_baselines3 import PPO                               # PPO algorithm from Stable Baselines3
from stable_baselines3.common.env_util import make_vec_env      # Vectorised environment utility
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv  # Vectorisation wrappers

from CFD_Gym_Env import CFD_Env                                 # CST-parametrized CFD environment

# Add parent directory to path so ExportOptAirfoil can be found
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ExportOptAirfoil.export_optimal_airfoil import (
    export_optimal_airfoil,
    load_baseline_cst_weights,
)


# =============================================================================
# ENVIRONMENT FACTORY
# Used by make_vec_env to spawn parallel training environments
# =============================================================================

def make_env(w0_upper, w0_lower_free, cst_degree, num_points_per_surface,
             max_iterations, a_scaling, valid_states_file_path, use_delta_r, objective='L/D') -> gym.Env:
    """
    Factory function that creates and resets a single CFD_Env instance.
    Called once per parallel worker by SubprocVecEnv / DummyVecEnv.

    Parameters:
    -----------
    w0_upper               : np.array - Baseline upper CST weights (degree+1,)
    w0_lower_free          : np.array - Baseline lower free CST weights (degree,)
    cst_degree             : int      - CST polynomial degree
    num_points_per_surface : int      - Cosine-spaced points per surface
    max_iterations         : int      - Steps per training episode
    a_scaling              : float    - Action scaling factor
    valid_states_file_path : str      - Path to CST weight dataset file
    use_delta_r            : bool     - Whether to use delta reward
    objective              : str      - Reward objective: 'L/D', 'lift', or 'drag' (default: 'L/D')

    Returns:
    --------
    env : CFD_Env - Initialised environment ready for training
    """
    env = CFD_Env(
        cst_degree             = cst_degree,
        num_points_per_surface = num_points_per_surface,
        w0_upper               = w0_upper,
        w0_lower_free          = w0_lower_free,
        max_iterations         = max_iterations,
        a_scaling              = a_scaling,
        valid_states_file_path = valid_states_file_path,
        use_delta_r            = use_delta_r,
        objective              = objective
    )
    env.reset()   # Initialise with a random state from dataset before training starts
    return env


# =============================================================================
# MAIN EXECUTION BLOCK
# =============================================================================

if __name__ == '__main__':

    # ========== SECTION 1: ALGORITHM NAME ==========
    algorithm_name = 'PPO'   # Base name; suffixes appended based on config below


    # ========== SECTION 2: CST PARAMETRIZATION AND ENVIRONMENT PARAMETERS ==========

    # CST polynomial degree — controls shape complexity
    # degree=7 gives 8 upper weights + 7 lower free weights = 15 total parameters
    CST_DEGREE = 7

    # Number of cosine-spaced points generated per surface by generate_cst_airfoil()
    # These points are passed directly to XFoil for aerodynamic evaluation
    NUM_POINTS_PER_SURFACE = 50

    # Baseline CST weights used for post-training inference/export.
    # Keep this source shared with ExportOptAirfoil/export_optimal_airfoil.py.
    src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cst_coefficients_path = os.path.join(
        src_dir,
        '2d_inverse_system',
        'cst_coefficients.txt'
    )
    w0_upper, w0_lower_free = load_baseline_cst_weights(
        cst_coefficients_path,
        CST_DEGREE
    )

    # Action scaling: each agent delta is multiplied by this before being added to weights
    # Keeps weight updates small and smooth during training
    a_scaling = 1 / 1000

    # Path to the CST weight dataset file used for random episode initialisation
    # Each row must contain (2*CST_DEGREE + 1) space-delimited values:
    #   [A_U0, A_U1, ..., A_Ud, A_L1, A_L2, ..., A_Ld]
    valid_states_file_path = os.path.dirname(__file__) + '/Dataset/CST_weights_as_rows.txt'

    # Maximum number of CST weight modification steps per training episode
    MAX_ITERATIONS = 300


    # ========== SECTION 3: PARALLELIZATION SETTINGS ==========

    # Enable parallel training environments for faster data collection
    parallelize = True
    # Number of parallel CPU worker processes
    num_cpu = 5


    # ========== SECTION 4: NEURAL NETWORK ARCHITECTURE ==========

    # Use a custom MLP architecture instead of SB3 default
    use_custom_policy = True
    # Hidden layer sizes for both the policy (pi) and value (vf) networks
    network_arch  = [128, 64, 64]
    policy_kwargs = dict(net_arch=dict(pi=network_arch, vf=network_arch))


    # ========== SECTION 5: TRAINING HYPERPARAMETERS ==========

    # If True, reward = change in metric per step; if False, reward = absolute metric
    # Delta rewards encourage learning improvement over each step, avoiding "do nothing" policy
    use_delta_r = True
    # Reward objective: 'L/D' (lift-to-drag ratio), 'lift' (CL), or 'drag' (CD)
    # Change this to optimize different aerodynamic properties
    OBJECTIVE = 'lift' # options -> 'L/D' , 'lift' , 'drag'
    # Rollout steps collected per parallel env before each PPO update.
    # With SubprocVecEnv, total env transitions per update = CHECKPOINT_TIMESTEPS * num_cpu.
    CHECKPOINT_TIMESTEPS = 2048 # should always be a multiple of 64 
    # Number of gradient update epochs per collected batch
    EPOCHS = 50


    # ========== SECTION 6: MODIFY ALGORITHM NAME BASED ON CONFIGURATION ==========

    if use_delta_r:
        algorithm_name = algorithm_name + '_DeltaR'


    # ========== SECTION 7: CREATE TRAINING ENVIRONMENT ==========

    if parallelize:
        algorithm_name = algorithm_name + '_Parallel'
        # SubprocVecEnv spawns each environment in its own subprocess for true parallelism
        training_env = make_vec_env(
            lambda: make_env(
                w0_upper, w0_lower_free,
                CST_DEGREE, NUM_POINTS_PER_SURFACE,
                MAX_ITERATIONS, a_scaling,
                valid_states_file_path, use_delta_r, OBJECTIVE
            ),
            n_envs      = num_cpu,
            vec_env_cls = SubprocVecEnv
        )
    else:
        # Single environment for simpler debugging or single-core machines
        training_env = CFD_Env(
            cst_degree             = CST_DEGREE,
            num_points_per_surface = NUM_POINTS_PER_SURFACE,
            w0_upper               = w0_upper,
            w0_lower_free          = w0_lower_free,
            max_iterations         = MAX_ITERATIONS,
            a_scaling              = a_scaling,
            valid_states_file_path = valid_states_file_path,
            use_delta_r            = use_delta_r,
            objective              = OBJECTIVE
        )
        training_env.reset()


    # ========== SECTION 8: CONFIGURE POLICY ARCHITECTURE NAME ==========

    if use_custom_policy:
        algorithm_name = algorithm_name + '_PolicyArch' + '_'.join(map(str, network_arch))
    else:
        policy_kwargs = None   # Use SB3 default architecture


    # ========== SECTION 9: DEFINE SAVE DIRECTORIES ==========

    # Model checkpoints saved here, one file per CHECKPOINT_TIMESTEPS interval
    models_dir = os.path.dirname(__file__) + '/Models/' + algorithm_name
    # TensorBoard logs
    log_dir    = os.path.dirname(__file__) + '/Logs'

    # Create models directory if it doesn't exist
    os.makedirs(models_dir, exist_ok=True)


    # ========== SECTION 10: CREATE PPO MODEL ==========

    model = PPO(
        'MlpPolicy',
        training_env,
        verbose         = 1,
        tensorboard_log = log_dir,
        policy_kwargs   = policy_kwargs,
        n_steps         = CHECKPOINT_TIMESTEPS,   # Rollout buffer size per update
        n_epochs        = EPOCHS,                 # Gradient update passes per batch
        ent_coef        = 0.01,                   # Entropy bonus to encourage exploration
        learning_rate   = 3e-4,                   # Learning rate (slightly lower for stability)
    )


    # ========== SECTION 11: TRAINING LOOP ==========

    print("\n" + "="*80)
    print(f"Starting PPO training — {EPOCHS} epochs x {CHECKPOINT_TIMESTEPS} timesteps")
    print(f"CST degree: {CST_DEGREE}  |  Weights per episode: {2 * CST_DEGREE + 1}")
    print(f"Parallel envs: {num_cpu if parallelize else 1}")
    print("="*80 + "\n")

    for i in range(1, EPOCHS):
        # Collect CHECKPOINT_TIMESTEPS of experience and perform policy update
        model.learn(
            total_timesteps      = CHECKPOINT_TIMESTEPS,
            reset_num_timesteps  = False,
            tb_log_name          = algorithm_name,
            progress_bar         = True
        )
        # Save checkpoint using actual total transitions collected across all envs.
        total_env_steps = CHECKPOINT_TIMESTEPS * (num_cpu if parallelize else 1) * i
        model.save(f'{models_dir}/{total_env_steps}')


    # ========== SECTION 12: POST-TRAINING EXPORT ==========
    # After training, run the final model on the baseline CST weights (w0_upper,
    # w0_lower_free) for 50 deterministic steps and save the optimized airfoil.

    print("\n" + "="*80)
    print("Training Complete! Exporting optimal airfoil geometry from baseline...")
    print("="*80 + "\n")

    final_env_steps = CHECKPOINT_TIMESTEPS * (num_cpu if parallelize else 1) * (EPOCHS - 1)
    final_model_path = f'{models_dir}/{final_env_steps}.zip'

    export_optimal_airfoil(
        model_path             = final_model_path,
        cst_degree             = CST_DEGREE,
        num_points_per_surface = NUM_POINTS_PER_SURFACE,
        w0_upper               = w0_upper,
        w0_lower_free          = w0_lower_free,
        max_iterations         = MAX_ITERATIONS,
        a_scaling              = a_scaling,
        use_delta_r            = use_delta_r,
        objective              = OBJECTIVE,
        output_filename        = f'optimal_airfoil_{algorithm_name}.dat'
    )


    # ========== SECTION 13: COMPLETION MESSAGE ==========

    print("\n" + "="*80)
    print("Optimal airfoil exported successfully!")
    print("="*80)
