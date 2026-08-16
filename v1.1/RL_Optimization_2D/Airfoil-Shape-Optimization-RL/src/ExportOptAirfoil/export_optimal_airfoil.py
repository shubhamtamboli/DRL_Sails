import sys
import os
import numpy as np

# Add parent directory to path to enable imports from src
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import PPO
from StableBaselines.CFD_Gym_Env import CFD_Env
from CFD.Aerodynamics import Aerodynamics
from Shape_Parametrization.airfoil_generator import generate_cst_airfoil, save_to_dat_file


def resolve_model_path(model_path):
    """
    Returns an existing Stable-Baselines checkpoint path.
    Accepts either the explicit .zip path or the stem used during model.save().
    """
    if os.path.isfile(model_path):
        return model_path

    zip_path = model_path if model_path.endswith('.zip') else model_path + '.zip'
    if os.path.isfile(zip_path):
        return zip_path

    raise FileNotFoundError(
        f"Could not find PPO checkpoint at '{model_path}' or '{zip_path}'"
    )


def load_baseline_cst_weights(cst_coefficients_path, cst_degree):
    """
    Load baseline CST weights in the format expected by generate_cst_airfoil().
    """
    with open(cst_coefficients_path, 'r', encoding='utf-8') as coeff_file:
        coefficient_lines = [
            line.strip()
            for line in coeff_file
            if line.strip()
        ]

    if len(coefficient_lines) < 2:
        raise ValueError(
            f'Expected upper and lower CST coefficient rows in {cst_coefficients_path}'
        )

    upper_coefficients = np.fromstring(coefficient_lines[0], sep=',', dtype=np.float32)
    lower_coefficients = np.fromstring(coefficient_lines[1], sep=',', dtype=np.float32)

    expected_coefficients = cst_degree + 1
    if len(upper_coefficients) != expected_coefficients:
        raise ValueError(
            f'Expected {expected_coefficients} upper CST coefficients, '
            f'found {len(upper_coefficients)} in {cst_coefficients_path}'
        )

    if len(lower_coefficients) != expected_coefficients:
        raise ValueError(
            f'Expected {expected_coefficients} lower CST coefficients, '
            f'found {len(lower_coefficients)} in {cst_coefficients_path}'
        )

    w0_upper = upper_coefficients.astype(np.float32)
    # Fit_CST_To_thick_airfoil.py writes lower weights for y = -C*S(A_lower).
    # generate_cst_airfoil() expects direct lower-surface weights y = C*S(A_lower),
    # and reconstructs A_L0 internally as -A_U0, so skip the dependent A_L0
    # and flip the sign of the remaining free lower weights.
    w0_lower_free = (-lower_coefficients[1:]).astype(np.float32)

    return w0_upper, w0_lower_free


def get_objective_metric(airfoil, objective):
    """
    Helper function to get the appropriate aerodynamic metric based on objective.
    
    Parameters:
    -----------
    airfoil    : Aerodynamics.Airfoil - Airfoil object to evaluate
    objective  : str - One of 'L/D', 'lift', or 'drag'
    
    Returns:
    --------
    metric : float or None
        The requested aerodynamic metric, or None if convergence failed
    """
    if objective == 'L/D':
        return airfoil.get_L_by_D(Re=1e6)
    elif objective == 'lift':
        return airfoil.get_CL(Re=1e6)
    elif objective == 'drag':
        return airfoil.get_CD(Re=1e6)
    else:
        raise ValueError(f"Unknown objective: {objective}. Must be 'L/D', 'lift', or 'drag'.")


def is_better_metric(candidate, current_best, objective):
    """Return True when candidate improves the objective over current_best."""
    if candidate is None:
        return False
    if current_best is None:
        return True
    if objective == 'drag':
        return candidate < current_best
    return candidate > current_best


def format_metric(metric):
    if metric is None:
        return "invalid"
    return f"{metric:.4f}"


def snapshot_env_state(env):
    return {
        "w_upper": env.w_upper.copy(),
        "w_lower_free": env.w_lower_free.copy(),
        "iter": env.iter,
        "prev_reward": env.prev_reward,
        "new_reward": env.new_reward,
        "prev_metric": env.prev_metric,
        "new_metric": env.new_metric,
    }


def restore_env_state(env, snapshot):
    env.w_upper = snapshot["w_upper"].copy()
    env.w_lower_free = snapshot["w_lower_free"].copy()
    env.iter = snapshot["iter"]
    env.prev_reward = snapshot["prev_reward"]
    env.new_reward = snapshot["new_reward"]
    env.prev_metric = snapshot["prev_metric"]
    env.new_metric = snapshot["new_metric"]


def distinct_action(candidate_action, rejected_actions, tolerance=1e-6):
    return all(
        np.linalg.norm(candidate_action - rejected_action) > tolerance
        for rejected_action in rejected_actions
    )


def recovery_action_candidates(model, observation, primary_action, action_space, rng, max_retries):
    """
    Yield alternative actions after the deterministic policy action fails.

    The first recovery attempts are structured direction changes, then stochastic
    policy actions and small random perturbations. This prevents retrying the
    exact same invalid geometry after the environment falls back.
    """
    low = action_space.low
    high = action_space.high
    primary_action = np.array(primary_action, dtype=np.float32)

    structured_actions = [
        0.5 * primary_action,
        0.25 * primary_action,
        -0.5 * primary_action,
        -primary_action,
    ]

    for action in structured_actions:
        yield np.clip(action, low, high).astype(np.float32), "scaled"

    for _ in range(max(0, max_retries - len(structured_actions))):
        stochastic_action, _ = model.predict(observation, deterministic=False)
        stochastic_action = np.array(stochastic_action, dtype=np.float32)
        noise = rng.normal(loc=0.0, scale=0.15, size=stochastic_action.shape).astype(np.float32)
        yield np.clip(stochastic_action + noise, low, high).astype(np.float32), "stochastic"


def step_with_invalid_recovery(env, model, observation, rng, max_retries=12):
    """
    Try the policy action, then recover from invalid geometries by retrying
    different actions from the same last valid geometry.
    """
    primary_action, _ = model.predict(observation, deterministic=True)
    primary_action = np.array(primary_action, dtype=np.float32)
    rejected_actions = []

    actions_to_try = [(primary_action, "deterministic")]
    actions_to_try.extend(
        recovery_action_candidates(
            model,
            observation,
            primary_action,
            env.action_space,
            rng,
            max_retries
        )
    )

    for attempt_index, (action, source) in enumerate(actions_to_try):
        if rejected_actions and not distinct_action(action, rejected_actions):
            continue

        snapshot = snapshot_env_state(env)
        next_observation, reward, done, truncated, info = env.step(action)

        if not info.get("invalid_action"):
            info["recovery_attempts"] = attempt_index
            info["action_source"] = source
            return next_observation, reward, done, truncated, info

        rejected_actions.append(action.copy())
        restore_env_state(env, snapshot)

    info = {
        "invalid_action": True,
        "metric": None,
        "objective_reward": None,
        "recovery_attempts": len(rejected_actions),
        "action_source": "failed_recovery",
    }
    return observation, None, True, False, info


def export_optimal_airfoil(model_path, cst_degree, num_points_per_surface,
                           w0_upper, w0_lower_free, max_iterations, a_scaling,
                           use_delta_r, objective='L/D', output_filename='optimal_airfoil.dat'):
    """
    Loads a trained PPO model and runs it on the baseline CST weights for
    max_iterations deterministic steps. Decodes the final optimized CST
    weights into XFoil coordinates and saves the result as a .dat file.

    No call to env.reset() is made — the agent starts directly from the
    user-supplied baseline weights (w0_upper, w0_lower_free), which is the
    correct behavior for inference.

    Parameters:
    -----------
    model_path             : str       - Path to trained PPO checkpoint (.zip)
    cst_degree             : int       - CST polynomial degree (e.g. 7)
    num_points_per_surface : int       - Points per surface for coordinate decoding (e.g. 50)
    w0_upper               : np.array  - Baseline upper surface CST weights, shape (degree+1,)
    w0_lower_free          : np.array  - Baseline lower surface free CST weights, shape (degree,)
    max_iterations         : int       - Number of optimization steps to run
    a_scaling              : float     - Action scaling factor (must match training value)
    use_delta_r            : bool      - Whether delta reward was used during training
    objective              : str       - Reward objective used during training: 'L/D', 'lift', or 'drag' (default: 'L/D')
    output_filename        : str       - Output .dat filename

    Returns:
    --------
    optimal_coords : np.ndarray
        Final optimized airfoil coordinate array, shape (2*num_points_per_surface - 1, 2)
    """

    # Create environment with baseline weights.
    # valid_states_file_path is passed as None because reset() is never called here —
    # it is only needed during training to sample random starting states.
    env = CFD_Env(
        cst_degree             = cst_degree,
        num_points_per_surface = num_points_per_surface,
        w0_upper               = w0_upper,
        w0_lower_free          = w0_lower_free,
        max_iterations         = max_iterations,
        a_scaling              = a_scaling,
        valid_states_file_path = None,   # Not used at inference — no reset() call
        use_delta_r            = use_delta_r,
        objective              = objective
    )

    # Load the trained PPO model weights from the checkpoint file
    model_path = resolve_model_path(model_path)
    model = PPO.load(model_path)

    # Build the initial observation directly from the baseline CST weights.
    # CFD_Env.__init__() already sets self.w_upper = w0_upper and
    # self.w_lower_free = w0_lower_free, so env.step() will start modifying
    # from the correct baseline without any reset.
    observation = np.concatenate([w0_upper, w0_lower_free]).astype(np.float32)

    print("\n" + "="*80)
    print("Starting deterministic inference on baseline airfoil...")
    print("="*80)
    print(f"\nBaseline upper weights : {w0_upper}")
    print(f"Baseline lower weights : {w0_lower_free}")
    print(f"\nRunning {max_iterations} optimization steps:\n")

    # Run the trained policy deterministically for max_iterations steps
    done      = False
    truncated = False
    step      = 0
    best_metric, baseline_valid = env._evaluate_metric(env.w_upper, env.w_lower_free)
    if not baseline_valid:
        raise RuntimeError("Baseline airfoil did not converge in XFoil; cannot export optimization.")
    best_upper = env.w_upper.copy()
    best_lower_free = env.w_lower_free.copy()
    best_step = 0
    rng = np.random.default_rng(12345)

    while not done and not truncated:
        observation, reward, done, truncated, info = step_with_invalid_recovery(
            env,
            model,
            observation,
            rng
        )
        step += 1
        if info.get("invalid_action"):
            print(
                f"  Step {step:02d}/{max_iterations}  |  {objective} : "
                f"no valid recovery after {info.get('recovery_attempts', 0)} attempts, stopping"
            )
            break
        current_metric = info.get("metric")
        if is_better_metric(current_metric, best_metric, objective):
            best_metric = current_metric
            best_upper = env.w_upper.copy()
            best_lower_free = env.w_lower_free.copy()
            best_step = step
        recovery_note = ""
        if info.get("recovery_attempts", 0) > 0:
            recovery_note = f"  |  recovered via {info.get('action_source')}"
        print(f"  Step {step:02d}/{max_iterations}  |  {objective} : {format_metric(current_metric)}{recovery_note}")

    # Decode the best valid CST weights into XFoil-ready coordinates
    optimal_coords = generate_cst_airfoil(
        degree                 = cst_degree,
        num_points_per_surface = num_points_per_surface,
        upper_weights          = best_upper,
        lower_weights_free     = best_lower_free
    )

    # Resolve output path (same directory as this script)
    output_dir  = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(output_dir, output_filename)

    # Save using save_to_dat_file for proper XFoil-compatible formatting
    save_to_dat_file(output_path, optimal_coords, label='Optimal_CST_Airfoil')

    print("\n" + "="*80)
    print("Inference complete.")
    print(f"  Best {objective:<15}: {format_metric(best_metric)} at step {best_step}")
    print(f"  Optimal upper weights  : {best_upper}")
    print(f"  Optimal lower weights  : {best_lower_free}")
    print(f"  Coordinate array shape : {optimal_coords.shape}")
    print(f"  Saved to               : {output_path}")
    print("="*80 + "\n")

    env.close()
    return optimal_coords


# =============================================================================
# STANDALONE USAGE
# Run this script directly to apply a saved checkpoint to a baseline airfoil:
#   python export_optimal_airfoil.py Models/PPO_Parallel_PolicyArch128_64_64/100352.zip
# =============================================================================

if __name__ == '__main__':
    import argparse
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(
        description='Export optimal CST airfoil geometry from a trained PPO checkpoint'
    )
    parser.add_argument(
        'model_path',
        nargs='?',
        default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'StableBaselines',
            'Models',
            'PPO_DeltaR_Parallel_PolicyArch128_64_64',
            '501760.zip'
        ),
        help='Path to trained PPO model checkpoint, e.g. Models/PPO_DeltaR_Parallel_PolicyArch128_64_64/100352.zip'
    )
    parser.add_argument(
        '--output',
        default='optimal_airfoil.dat',
        help='Output .dat filename (default: optimal_airfoil.dat)'
    )
    args = parser.parse_args()

    # -----------------------------------------------------------------------
    # These values must exactly match those used in Train_PPO.py
    # -----------------------------------------------------------------------
    CST_DEGREE             = 7
    NUM_POINTS_PER_SURFACE = 50

    script_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.dirname(script_dir)
    cst_coefficients_path = os.path.join(
        src_dir,
        '2d_inverse_system',
        'cst_coefficients.txt'
    )

    w0_upper, w0_lower_free = load_baseline_cst_weights(
        cst_coefficients_path,
        CST_DEGREE
    )

    MAX_ITERATIONS = 100
    a_scaling      = 1 / 1000
    use_delta_r    = True
    OBJECTIVE      = 'lift'  # Must match the objective used during training

    baseline_coords = generate_cst_airfoil(
        degree                 = CST_DEGREE,
        num_points_per_surface = NUM_POINTS_PER_SURFACE,
        upper_weights          = w0_upper,
        lower_weights_free     = w0_lower_free
    )
    baseline_airfoil = Aerodynamics.Airfoil(baseline_coords, 'baseline_cst_airfoil')
    baseline_metric = get_objective_metric(baseline_airfoil, OBJECTIVE)
    if baseline_metric is None:
        raise RuntimeError("Baseline airfoil did not converge in XFoil; cannot run inference.")

    output_dir = script_dir
    post_processing_dir = os.path.join(output_dir, 'post_processing')
    shape_history_dir = os.path.join(post_processing_dir, 'shape_history')
    shape_history_images_dir = os.path.join(shape_history_dir, 'images')
    shape_history_data_dir = os.path.join(shape_history_dir, 'data')
    shape_history_code_dir = os.path.join(shape_history_dir, 'code')
    os.makedirs(shape_history_images_dir, exist_ok=True)
    os.makedirs(shape_history_data_dir, exist_ok=True)
    os.makedirs(shape_history_code_dir, exist_ok=True)

    # Map objective to display label and method
    objective_labels = {
        'L/D': 'L/D',
        'lift': 'CL',
        'drag': 'CD'
    }
    objective_label = objective_labels.get(OBJECTIVE, OBJECTIVE)
    objective_filename = OBJECTIVE.lower().replace('/', '_by_')

    def save_iteration_shape(iteration_number, upper_weights, lower_weights_free, metric_value, objective_label):
        coords = generate_cst_airfoil(
            degree                 = CST_DEGREE,
            num_points_per_surface = NUM_POINTS_PER_SURFACE,
            upper_weights          = upper_weights,
            lower_weights_free     = lower_weights_free
        )

        upper_surface = coords[:NUM_POINTS_PER_SURFACE]
        lower_surface = coords[NUM_POINTS_PER_SURFACE - 1:]

        fig, ax = plt.subplots(figsize=(8, 3), constrained_layout=True)
        ax.plot(upper_surface[:, 0], upper_surface[:, 1], color='tab:red', linewidth=1.8)
        ax.plot(lower_surface[:, 0], lower_surface[:, 1], color='tab:blue', linewidth=1.8)
        ax.set_title(f'Iteration {iteration_number} | {objective_label} = {metric_value:.4f}')
        ax.set_xlabel('x')
        ax.set_ylabel('z')
        ax.set_aspect('equal', adjustable='box')
        ax.grid(True, linewidth=0.4, alpha=0.5)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.20, 0.20)

        image_path = os.path.join(shape_history_images_dir, f'iteration_{iteration_number:04d}.png')
        fig.savefig(image_path, dpi=150)
        plt.close(fig)

        return coords

    env = CFD_Env(
        cst_degree             = CST_DEGREE,
        num_points_per_surface = NUM_POINTS_PER_SURFACE,
        w0_upper               = w0_upper,
        w0_lower_free          = w0_lower_free,
        max_iterations         = MAX_ITERATIONS,
        a_scaling              = a_scaling,
        valid_states_file_path = None,
        use_delta_r            = use_delta_r,
        objective              = OBJECTIVE
    )

    model_path = resolve_model_path(args.model_path)
    model = PPO.load(model_path)
    observation = np.concatenate([w0_upper, w0_lower_free]).astype(np.float32)

    print("\n" + "="*80)
    print("Starting deterministic inference on baseline airfoil...")
    print("="*80)
    print(f"\nBaseline upper weights : {w0_upper}")
    print(f"Baseline lower weights : {w0_lower_free}")
    print(f"Shape history image directory: {shape_history_images_dir}")
    print(f"\nRunning {MAX_ITERATIONS} optimization steps:\n")

    done = False
    truncated = False
    step = 0
    optimal_coords = baseline_coords
    best_metric = baseline_metric
    best_upper = env.w_upper.copy()
    best_lower_free = env.w_lower_free.copy()
    best_step = 0
    rng = np.random.default_rng(12345)
    
    # Track iteration and objective metric values for later plotting
    iterations = [0]
    metric_values = [baseline_metric]

    while not done and not truncated:
        observation, reward, done, truncated, info = step_with_invalid_recovery(
            env,
            model,
            observation,
            rng
        )
        step += 1

        if info.get("invalid_action"):
            print(
                f"  Step {step:02d}/{MAX_ITERATIONS}  |  {objective_label} : "
                f"no valid recovery after {info.get('recovery_attempts', 0)} attempts, stopping"
            )
            break

        current_metric = info.get("metric")

        coords = save_iteration_shape(
            step,
            env.w_upper,
            env.w_lower_free,
            current_metric,
            objective_label
        )

        # Track iteration and objective metric data
        iterations.append(step)
        metric_values.append(current_metric)

        if is_better_metric(current_metric, best_metric, OBJECTIVE):
            best_metric = current_metric
            best_upper = env.w_upper.copy()
            best_lower_free = env.w_lower_free.copy()
            optimal_coords = coords
            best_step = step

        recovery_note = ""
        if info.get("recovery_attempts", 0) > 0:
            recovery_note = f"  |  recovered via {info.get('action_source')}"
        print(f"  Step {step:02d}/{MAX_ITERATIONS}  |  {objective_label} : {format_metric(current_metric)}{recovery_note}")

    if best_step == 0:
        optimal_coords = baseline_coords

    output_path = os.path.join(output_dir, args.output)
    save_to_dat_file(output_path, optimal_coords, label='Optimal_CST_Airfoil')

    # Save iteration vs objective metric data to text file (excluding failed XFoil values)
    data_file_path = os.path.join(shape_history_data_dir, f'iteration_vs_{objective_filename}.txt')
    with open(data_file_path, 'w') as f:
        f.write(f"Iteration\t{objective_label}\n")
        for iteration, metric in zip(iterations, metric_values):
            if metric is not None:
                f.write(f"{iteration}\t{metric:.6f}\n")

    print("\n" + "="*80)
    print("Inference complete.")
    print(f"  Best {objective_label:<16}: {format_metric(best_metric)} at step {best_step}")
    print(f"  Optimal upper weights  : {best_upper}")
    print(f"  Optimal lower weights  : {best_lower_free}")
    print(f"  Coordinate array shape : {optimal_coords.shape}")
    print(f"  Saved to               : {output_path}")
    print(f"  Shape history saved to : {shape_history_images_dir}")
    print(f"  Iteration vs {objective_label} data saved to : {data_file_path}")
    print("="*80 + "\n")

    env.close()

    optimal_airfoil = Aerodynamics.Airfoil(optimal_coords, 'optimal_cst_airfoil')
    optimal_metric = get_objective_metric(optimal_airfoil, OBJECTIVE)
    if optimal_metric is None:
        optimal_metric = best_metric

    # Filter out failed XFoil values for plotting
    valid_iterations = [it for it, val in zip(iterations, metric_values) if val is not None]
    valid_metric_values = [val for val in metric_values if val is not None]
    
    # Create comparison plot with iteration vs objective metric curve and airfoil shapes
    fig = plt.figure(figsize=(15, 5), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1])
    
    # Left: Iteration vs objective metric plot
    ax_iter = fig.add_subplot(gs[0])
    ax_iter.plot(valid_iterations, valid_metric_values, marker='o', linestyle='-', linewidth=2, markersize=4, color='tab:green')
    ax_iter.axhline(y=baseline_metric, color='tab:red', linestyle='--', linewidth=1.5, label=f'Baseline {objective_label} = {baseline_metric:.4f}')
    ax_iter.axhline(y=optimal_metric, color='tab:purple', linestyle='--', linewidth=1.5, label=f'Optimal {objective_label} = {optimal_metric:.4f}')
    ax_iter.set_xlabel('Iteration', fontsize=11)
    ax_iter.set_ylabel(objective_label, fontsize=11)
    ax_iter.set_title(f'Optimization Progress: Iteration vs {objective_label}', fontsize=12)
    ax_iter.grid(True, linewidth=0.4, alpha=0.5)
    ax_iter.legend(fontsize=9)
    
    # Middle: Baseline airfoil
    ax_baseline = fig.add_subplot(gs[1])
    ax_baseline.plot(baseline_coords[:, 0], baseline_coords[:, 1], color='tab:blue', linewidth=1.8)
    ax_baseline.set_title(f'Baseline Airfoil\n{objective_label} = {baseline_metric:.4f}', fontsize=12)
    ax_baseline.set_xlabel('x')
    ax_baseline.set_ylabel('z')
    ax_baseline.set_aspect('equal', adjustable='box')
    ax_baseline.grid(True, linewidth=0.4, alpha=0.5)
    ax_baseline.set_xlim(-0.02, 1.02)
    y_min_baseline = baseline_coords[:, 1].min()
    y_max_baseline = baseline_coords[:, 1].max()
    y_pad_baseline = max(0.02, 0.15 * (y_max_baseline - y_min_baseline))
    ax_baseline.set_ylim(y_min_baseline - y_pad_baseline, y_max_baseline + y_pad_baseline)
    
    # Right: Optimal airfoil
    ax_optimal = fig.add_subplot(gs[2])
    ax_optimal.plot(optimal_coords[:, 0], optimal_coords[:, 1], color='tab:purple', linewidth=1.8)
    ax_optimal.set_title(f'Optimal Airfoil\n{objective_label} = {optimal_metric:.4f}', fontsize=12)
    ax_optimal.set_xlabel('x')
    ax_optimal.set_ylabel('z')
    ax_optimal.set_aspect('equal', adjustable='box')
    ax_optimal.grid(True, linewidth=0.4, alpha=0.5)
    ax_optimal.set_xlim(-0.02, 1.02)
    y_min_optimal = optimal_coords[:, 1].min()
    y_max_optimal = optimal_coords[:, 1].max()
    y_pad_optimal = max(0.02, 0.15 * (y_max_optimal - y_min_optimal))
    ax_optimal.set_ylim(y_min_optimal - y_pad_optimal, y_max_optimal + y_pad_optimal)
    
    fig.suptitle(f'Airfoil Optimization: Baseline vs Optimal with {objective_label} Progress Curve', fontsize=14, fontweight='bold')
    
    # Save the comparison plot to shape_history directory
    comparison_plot_path = os.path.join(shape_history_dir, 'optimization_comparison.png')
    fig.savefig(comparison_plot_path, dpi=150, bbox_inches='tight')
    print(f"Comparison plot saved to: {comparison_plot_path}")
    print(f"Valid data points plotted: {len(valid_iterations)} (excluded {len(iterations) - len(valid_iterations)} error values)")
    
    plt.show()
