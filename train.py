import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage
from ProtoPNet.model import PPNet, construct_PPNet
from stable_baselines3 import SAC
from stable_baselines3.sac.policies import CnnPolicy
from stable_baselines3.common.policies import ContinuousCritic
import torch
from stable_baselines3.sac.policies import SACPolicy, ContinuousCritic
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.evaluation import evaluate_policy

import torch as th
from torch.nn import functional as F
from stable_baselines3.common.utils import get_parameters_by_name, polyak_update
import numpy as np

from ProtoPSAC import ProtoSAC

# Train SAC on Car Racing environment

# Create the environment
env_id = "CarRacing-v2"

def make_env():
    return gym.make(env_id) #, render_mode="rgb_array")

# Vectorize environment
env = DummyVecEnv([make_env])

# Apply VecTransposeImage to handle image observations
env = VecTransposeImage(env)

# Initialize the SAC model with a CNN policy
model = SAC("CnnPolicy", env, verbose=1)
# model = ProtoSAC(CustomSACPolicy, env, verbose=1)

# Training
training_seed = 1
env.seed(training_seed)
time_steps = 15000  # Adjust based on computational resources
# model.learn(total_timesteps=time_steps)

# Save the model
algorithm_name = "proto" if isinstance(model, ProtoSAC) else ""
model.save(algorithm_name + f"sac_carracing_model_{time_steps}")

# Evaluation
# model = ProtoSAC.load("sac_carracing_model_15000", env=env)
# model = SAC.load("sac_carracing_model_15000", env=env)
# eval_seeds = [93, 122, 854]
# for eval_seed in eval_seeds:
#     env.seed(eval_seed)
#     reward = evaluate_policy(model, env, n_eval_episodes=5) #, render=True)
#     print(f"EVAL REWARD WITH SEED {eval_seed}")
#     print(reward)


# Close the environment
env.close()
