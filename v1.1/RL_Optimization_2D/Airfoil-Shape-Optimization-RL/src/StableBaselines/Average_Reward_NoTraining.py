from stable_baselines3.common.env_checker import check_env
from .CFD_Gym_Env import CFD_Env

import numpy as np
import os

# CST Parametrization Configuration
CST_DEGREE = 7
NUM_POINTS_PER_SURFACE = 50

# Baseline upper surface CST weights
w0_upper = np.array(
    [0.029, 0.178, 0.076, 0.177, 0.115, 0.144, 0.128, 0.121],
    dtype=np.float32
)

# Baseline lower surface free CST weights
w0_lower_free = np.array(
    [-0.124, -0.025, -0.125, -0.069, -0.094, -0.082, -0.072],
    dtype=np.float32
)

a_scaling = (1 / 1000)
valid_states_file_path = os.path.dirname(__file__) + '/Dataset/CST_weights_as_rows.txt'

# Get the environment
MAX_ITERATIONS = 50
env = CFD_Env(
    cst_degree             = CST_DEGREE,
    num_points_per_surface = NUM_POINTS_PER_SURFACE,
    w0_upper               = w0_upper,
    w0_lower_free          = w0_lower_free,
    max_iterations         = MAX_ITERATIONS,
    a_scaling              = a_scaling,
    valid_states_file_path = valid_states_file_path,
    use_delta_r            = False,
    objective              = 'L/D'
)
check_env(env)


total_reward_list = []

# Also run the following

episodes = 500
for episode in range(episodes):
    terminated = False
    observation, info = env.reset()
    reward_list = []
    while not terminated:
        random_action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(random_action)
        reward_list.append(reward)
    
    total_reward_list.append(sum(reward_list))

print(f'Average reward: {sum(total_reward_list) / len(total_reward_list)}')