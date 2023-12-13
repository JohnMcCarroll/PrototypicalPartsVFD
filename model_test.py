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

from stable_baselines3.common.vec_env.vec_monitor import VecMonitor
from gymnasium.envs.box2d.car_racing import CarRacing, FrictionDetector, Car
from typing import Union, Optional
from gymnasium.error import DependencyNotInstalled, InvalidAction

from car_racing import CarRacingVFD

from stable_baselines3.common.vec_env import SubprocVecEnv
from ProtoPSAC import CustomSACPolicy, ProtoSAC

from train import train, evalFromFile

def make_env(render=None):
    """
    Utility function for multiprocessed env.
    
    :param env_name: (str) the environment ID
    :param rank: (int) index of the subprocess
    """
    def _init():
        env = CarRacingVFD(render_mode = render)
        return env
    return _init

def visualize_prototypes():

    num_envs = 1
    envs = [make_env() for i in range(num_envs)]
    env = SubprocVecEnv(envs)
    env = VecTransposeImage(env)

    # Initialize the SAC model with a CNN policy
    # model = SAC("CnnPolicy", env, verbose=1)
    model = ProtoSAC(CustomSACPolicy, env, verbose=1)
    # model = SAC.load("protosac_carracing_model_100000", env=env)

    # # Training
    # time_steps = 400  # Adjust based on computational resources
    # model.learn(total_timesteps=time_steps)

    # # Save the model
    # model.save("proto_vis_model")
    ProtoSAC.load('proto_vis_model', env=env)

    # Visualize the impact of prototypes
    obs = env.reset()
    for i in range(50):
        actions = np.array([[0.0,1.0,0.0]])
        obs, reward, done, info = env.step(actions=actions)

    tensor_obs = torch.Tensor(obs).cuda()
    actions = model.policy.forward(tensor_obs)
    model.policy.critic.forward(tensor_obs, actions)
    model.critic.visualize_prototype_impact(tensor_obs)

    # Close the environment
    env.close()

def train():
    # train ProtoPNet model (vs SAC)
    num_envs = 8
    envs = [make_env() for i in range(num_envs)]
    env = SubprocVecEnv(envs)
    env = VecTransposeImage(env)


    # Training
    # Create test environment
    test_env = DummyVecEnv([make_env()])
    test_env = VecTransposeImage(test_env)

    training_iters = 10 # aiming for 10,000,000 training steps
    training_seed = 1
    eval_seed = 99

    for i in range(2):
        total_training_steps = 0
        model = None
        if i == 0:
            model = SAC("CnnPolicy", env, verbose=1, device="cuda")
        if i == 1:
            model = ProtoSAC(CustomSACPolicy, env, verbose=1, device="cuda")

        env.seed(training_seed)
        test_env.seed(eval_seed)
        for _ in range(training_iters):
            time_steps = 100000  # Adjust based on computational resources
            model.learn(total_timesteps=time_steps)
            total_training_steps += time_steps

            # Save the model
            algorithm_name = "proto" if isinstance(model, ProtoSAC) else ""
            algorithm_name = algorithm_name + f"sac_carracing_model_{total_training_steps}"
            model.save(algorithm_name)

    # Close the environment
    env.close()


def show_episode():
    num_envs = 1
    envs = [make_env(render="human") for i in range(num_envs)]
    env = SubprocVecEnv(envs)
    env = VecTransposeImage(env)

    # model_file_name = 'sac_carracing_v3_model_500000'
    # model_file_name = 'protosac_carracing_model_400000'
    model_file_name = 'sac_carracing_v3_model_300000'
    model = ProtoSAC.load(model_file_name, env=env)

    rewards = evaluate_policy(model, env, n_eval_episodes=1, render="human")


def get_results():
    model_filenames = ['protosac_carracing_model_100000', 'protosac_carracing_model_200000', 'protosac_carracing_model_300000', 'protosac_carracing_model_400000']
    
    evalFromFile(model_filenames, 1, 1000, 1)


if __name__ == '__main__':
    # get_results()
    # train()
    # show_episode()
    visualize_prototypes()