import sys
import os
import json
import numpy as np

# Add parent directory to path to enable imports from src
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from stable_baselines3 import PPO
from StableBaselines.CFD_Gym_Env import CFD_Env
from CFD.Aerodynamics import Aerodynamics


def resolve_model_path(model_path):
    """Returns an existing Stable-Baselines checkpoint path."""
    if os.path.isfile(model_path):
        return model_path

    zip_path = model_path if model_path.endswith(".zip") else model_path + ".zip"
    if os.path.isfile(zip_path):
        return zip_path

    raise FileNotFoundError(
        f"Could not find PPO checkpoint at '{model_path}' or '{zip_path}'"
    )


def is_better_metric(candidate, current_best, objective):
    if candidate is None:
        return False
    if current_best is None:
        return True
    if objective == "drag":
        return candidate < current_best
    return candidate > current_best


def format_metric(metric):
    if metric is None:
        return "invalid"
    return f"{metric:.4f}"


def snapshot_env_state(env):
    return {
        "design_vector": env.design_vector.copy(),
        "iter": env.iter,
        "prev_reward": env.prev_reward,
        "new_reward": env.new_reward,
        "prev_metric": env.prev_metric,
        "new_metric": env.new_metric,
    }


def restore_env_state(env, snapshot):
    env.design_vector = snapshot["design_vector"].copy()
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


def step_with_invalid_recovery(env, model, observation, rng, max_retries=30):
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
            max_retries,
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


def export_design_files(best_design_vector, output_path, objective, best_metric, history):
    output_path = os.path.abspath(output_path)
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)

    design = Aerodynamics.vector_to_wing_design(best_design_vector)
    wing = Aerodynamics.Wing(design, os.path.splitext(os.path.basename(output_path))[0])
    wing.export_vsp3(output_path)

    vector_path = os.path.splitext(output_path)[0] + "_design_vector.txt"
    np.savetxt(vector_path, best_design_vector.reshape(1, -1), fmt="%.10f")

    json_path = os.path.splitext(output_path)[0] + "_design.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(design, f, indent=2)

    history_path = os.path.splitext(output_path)[0] + "_history.txt"
    with open(history_path, "w", encoding="utf-8") as f:
        f.write(f"objective\t{objective}\n")
        f.write(f"best_metric\t{format_metric(best_metric)}\n")
        f.write("step\tmetric\trecovery_attempts\taction_source\n")
        for item in history:
            f.write(
                f"{item['step']}\t{format_metric(item['metric'])}\t"
                f"{item['recovery_attempts']}\t{item['action_source']}\n"
            )

    return output_path, vector_path, json_path, history_path


def export_optimal_airfoil(
    model_path,
    baseline_design_vector,
    max_iterations,
    a_scaling,
    use_delta_r,
    objective="L/D",
    output_filename="optimal_wing.vsp3",
):
    """
    Backward-compatible function name for exporting the optimized VSP wing.

    The trained PPO model is run from the baseline wing design vector without
    calling env.reset(). The best valid design encountered during deterministic
    inference is exported as a .vsp3 file plus design-vector/history metadata.
    """
    env = CFD_Env(
        baseline_design_vector=baseline_design_vector,
        max_iterations=max_iterations,
        a_scaling=a_scaling,
        valid_states_file_path=None,
        use_delta_r=use_delta_r,
        objective=objective,
    )

    model_path = resolve_model_path(model_path)
    model = PPO.load(model_path)

    observation = np.array(baseline_design_vector, dtype=np.float32)

    print("\n" + "=" * 80)
    print("Starting deterministic inference on baseline VSP wing...")
    print("=" * 80)
    print(f"\nDesign variables : {len(baseline_design_vector)}")
    print(f"Running {max_iterations} optimization steps:\n")

    done = False
    truncated = False
    step = 0

    best_metric, baseline_valid = env._evaluate_metric(env.design_vector)
    if not baseline_valid:
        raise RuntimeError("Baseline VSP wing did not produce a valid VSPAERO result.")

    best_design_vector = env.design_vector.copy()
    best_step = 0
    history = [
        {
            "step": 0,
            "metric": best_metric,
            "recovery_attempts": 0,
            "action_source": "baseline",
        }
    ]
    rng = np.random.default_rng(12345)

    while not done and not truncated:
        observation, reward, done, truncated, info = step_with_invalid_recovery(
            env,
            model,
            observation,
            rng,
        )
        step += 1

        if info.get("invalid_action"):
            print(
                f"  Step {step:03d}/{max_iterations}  |  {objective} : "
                f"no valid recovery after {info.get('recovery_attempts', 0)} attempts, stopping"
            )
            break

        current_metric = info.get("metric")
        if is_better_metric(current_metric, best_metric, objective):
            best_metric = current_metric
            best_design_vector = env.design_vector.copy()
            best_step = step

        history.append(
            {
                "step": step,
                "metric": current_metric,
                "recovery_attempts": info.get("recovery_attempts", 0),
                "action_source": info.get("action_source", "unknown"),
            }
        )

        recovery_note = ""
        if info.get("recovery_attempts", 0) > 0:
            recovery_note = f"  |  recovered via {info.get('action_source')}"
        print(f"  Step {step:03d}/{max_iterations}  |  {objective} : {format_metric(current_metric)}{recovery_note}")

    output_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(output_dir, output_filename)
    output_path, vector_path, json_path, history_path = export_design_files(
        best_design_vector,
        output_path,
        objective,
        best_metric,
        history,
    )

    print("\n" + "=" * 80)
    print("Inference complete.")
    print(f"  Best {objective:<15}: {format_metric(best_metric)} at step {best_step}")
    print(f"  VSP file               : {output_path}")
    print(f"  Design vector          : {vector_path}")
    print(f"  Design JSON            : {json_path}")
    print(f"  History                : {history_path}")
    print("=" * 80 + "\n")

    env.close()
    return best_design_vector


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Export optimized VSP wing geometry from a trained PPO checkpoint"
    )
    parser.add_argument(
        "model_path",
        nargs="?",
        default=os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "StableBaselines",
            "Models",
            "PPO_VSPWing_DeltaR_PolicyArch256_128_64",
            "25088.zip",
        ),
        help="Path to trained PPO model checkpoint",
    )
    parser.add_argument(
        "--output",
        default="optimal_wing.vsp3",
        help="Output .vsp3 filename",
    )
    args = parser.parse_args()

    baseline_design_vector = Aerodynamics.wing_design_to_vector(
        Aerodynamics.default_wing_design()
    )

    export_optimal_airfoil(
        model_path=args.model_path,
        baseline_design_vector=baseline_design_vector,
        max_iterations=300,
        a_scaling=1.0,
        use_delta_r=True,
        objective="L/D",
        output_filename=args.output,
    )
