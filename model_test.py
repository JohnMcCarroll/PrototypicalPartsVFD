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

# # Create the environment
# env_id = "CarRacing-v2"

# def make_env():
#     return gym.make(env_id) #, render_mode="rgb_array")

# # Vectorize environment
# env = DummyVecEnv([make_env])

# # Apply VecTransposeImage to handle image observations
# env = VecTransposeImage(env)

# Evaluation
# proto_model_5000 = ProtoSAC.load("proto_sac_carracing_model", env=env)
# proto_model_10000 = ProtoSAC.load("proto_sac_carracing_model_10000", env=env)
# proto_model_15000 = ProtoSAC.load("proto_sac_carracing_model_15000", env=env)
# model_5000 = SAC.load("sac_carracing_model_5000", env=env)
# model_10000 = SAC.load("sac_carracing_model_10000", env=env)
# model_15000 = SAC.load("sac_carracing_model_15000", env=env)


def weights_equal(model_dict_a, model_dict_b):
    if model_dict_a.keys() != model_dict_b.keys():
        return False
    for key in model_dict_a:
        if not torch.equal(model_dict_a[key], model_dict_b[key]):
            return False
    return True

# # policy
# print(weights_equal(model_5000.policy.state_dict(), model_10000.policy.state_dict()))  # Should be False
# print(weights_equal(model_5000.policy.state_dict(), model_15000.policy.state_dict()))  # Should be False
# print(weights_equal(model_5000.policy.state_dict(), proto_model_5000.policy.state_dict()))  # Should be False
# print(weights_equal(model_5000.policy.state_dict(), proto_model_10000.policy.state_dict()))  # Should be False
# print(weights_equal(model_5000.policy.state_dict(), proto_model_15000.policy.state_dict()))  # Should be False
# print(weights_equal(model_10000.policy.state_dict(), model_15000.policy.state_dict()))  # Should be False
# print(weights_equal(model_10000.policy.state_dict(), proto_model_5000.policy.state_dict()))  # Should be False
# print(weights_equal(model_10000.policy.state_dict(), proto_model_10000.policy.state_dict()))  # Should be False
# print(weights_equal(model_10000.policy.state_dict(), proto_model_15000.policy.state_dict()))  # Should be False
# print(weights_equal(model_15000.policy.state_dict(), proto_model_5000.policy.state_dict()))  # Should be False
# print(weights_equal(model_15000.policy.state_dict(), proto_model_10000.policy.state_dict()))  # Should be False
# print(weights_equal(model_15000.policy.state_dict(), proto_model_15000.policy.state_dict()))  # Should be False
# print(weights_equal(proto_model_5000.policy.state_dict(), proto_model_10000.policy.state_dict()))  # Should be False
# print(weights_equal(proto_model_5000.policy.state_dict(), proto_model_15000.policy.state_dict()))  # Should be False
# print(weights_equal(proto_model_10000.policy.state_dict(), proto_model_15000.policy.state_dict()))  # Should be False

# # actor
# print(weights_equal(model_5000.actor.state_dict(), model_10000.actor.state_dict()))  # Should be False
# print(weights_equal(model_5000.actor.state_dict(), model_15000.actor.state_dict()))  # Should be False
# print(weights_equal(model_5000.actor.state_dict(), proto_model_5000.actor.state_dict()))  # Should be False
# print(weights_equal(model_5000.actor.state_dict(), proto_model_10000.actor.state_dict()))  # Should be False
# print(weights_equal(model_5000.actor.state_dict(), proto_model_15000.actor.state_dict()))  # Should be False
# print(weights_equal(model_10000.actor.state_dict(), model_15000.actor.state_dict()))  # Should be False
# print(weights_equal(model_10000.actor.state_dict(), proto_model_5000.actor.state_dict()))  # Should be False
# print(weights_equal(model_10000.actor.state_dict(), proto_model_10000.actor.state_dict()))  # Should be False
# print(weights_equal(model_10000.actor.state_dict(), proto_model_15000.actor.state_dict()))  # Should be False
# print(weights_equal(model_15000.actor.state_dict(), proto_model_5000.actor.state_dict()))  # Should be False
# print(weights_equal(model_15000.actor.state_dict(), proto_model_10000.actor.state_dict()))  # Should be False
# print(weights_equal(model_15000.actor.state_dict(), proto_model_15000.actor.state_dict()))  # Should be False
# print(weights_equal(proto_model_5000.actor.state_dict(), proto_model_10000.actor.state_dict()))  # Should be False
# print(weights_equal(proto_model_5000.actor.state_dict(), proto_model_15000.actor.state_dict()))  # Should be False
# print(weights_equal(proto_model_10000.actor.state_dict(), proto_model_15000.actor.state_dict()))  # Should be False

# # actor
# print(weights_equal(model_5000.critic.state_dict(), model_10000.critic.state_dict()))  # Should be False
# print(weights_equal(model_5000.critic.state_dict(), model_15000.critic.state_dict()))  # Should be False
# print(weights_equal(model_5000.critic.state_dict(), proto_model_5000.critic.state_dict()))  # Should be False
# print(weights_equal(model_5000.critic.state_dict(), proto_model_10000.critic.state_dict()))  # Should be False
# print(weights_equal(model_5000.critic.state_dict(), proto_model_15000.critic.state_dict()))  # Should be False
# print(weights_equal(model_10000.critic.state_dict(), model_15000.critic.state_dict()))  # Should be False
# print(weights_equal(model_10000.critic.state_dict(), proto_model_5000.critic.state_dict()))  # Should be False
# print(weights_equal(model_10000.critic.state_dict(), proto_model_10000.critic.state_dict()))  # Should be False
# print(weights_equal(model_10000.critic.state_dict(), proto_model_15000.critic.state_dict()))  # Should be False
# print(weights_equal(model_15000.critic.state_dict(), proto_model_5000.critic.state_dict()))  # Should be False
# print(weights_equal(model_15000.critic.state_dict(), proto_model_10000.critic.state_dict()))  # Should be False
# print(weights_equal(model_15000.critic.state_dict(), proto_model_15000.critic.state_dict()))  # Should be False
# print(weights_equal(proto_model_5000.critic.state_dict(), proto_model_10000.critic.state_dict()))  # Should be False
# print(weights_equal(proto_model_5000.critic.state_dict(), proto_model_15000.critic.state_dict()))  # Should be False
# print(weights_equal(proto_model_10000.critic.state_dict(), proto_model_15000.critic.state_dict()))  # Should be False

# # positives
# print(weights_equal(model_5000.policy.state_dict(), model_5000.policy.state_dict()))  # Should be False
# print(weights_equal(model_10000.policy.state_dict(), model_10000.policy.state_dict()))  # Should be False
# print(weights_equal(model_15000.policy.state_dict(), model_15000.policy.state_dict()))  # Should be False
# print(weights_equal(proto_model_5000.policy.state_dict(), proto_model_5000.policy.state_dict()))  # Should be False
# print(weights_equal(proto_model_10000.policy.state_dict(), proto_model_10000.policy.state_dict()))  # Should be False
# print(weights_equal(proto_model_15000.policy.state_dict(), proto_model_15000.policy.state_dict()))  # Should be False
# print(weights_equal(model_5000.actor.state_dict(), model_5000.actor.state_dict()))  # Should be False
# print(weights_equal(model_10000.actor.state_dict(), model_10000.actor.state_dict()))  # Should be False
# print(weights_equal(model_15000.actor.state_dict(), model_15000.actor.state_dict()))  # Should be False
# print(weights_equal(proto_model_5000.actor.state_dict(), proto_model_5000.actor.state_dict()))  # Should be False
# print(weights_equal(proto_model_10000.actor.state_dict(), proto_model_10000.actor.state_dict()))  # Should be False
# print(weights_equal(proto_model_15000.actor.state_dict(), proto_model_15000.actor.state_dict()))  # Should be False
# print(weights_equal(model_5000.critic.state_dict(), model_5000.critic.state_dict()))  # Should be False
# print(weights_equal(model_10000.critic.state_dict(), model_10000.critic.state_dict()))  # Should be False
# print(weights_equal(model_15000.critic.state_dict(), model_15000.critic.state_dict()))  # Should be False
# print(weights_equal(proto_model_5000.critic.state_dict(), proto_model_5000.critic.state_dict()))  # Should be False
# print(weights_equal(proto_model_10000.critic.state_dict(), proto_model_10000.critic.state_dict()))  # Should be False
# print(weights_equal(proto_model_15000.critic.state_dict(), proto_model_15000.critic.state_dict()))  # Should be False

# wrap eval?
from stable_baselines3.common.vec_env.vec_monitor import VecMonitor
from gymnasium.envs.box2d.car_racing import CarRacing, FrictionDetector, Car
from typing import Union, Optional
from gymnasium.error import DependencyNotInstalled, InvalidAction


STATE_W = 96  # less than Atari 160x192
STATE_H = 96
VIDEO_W = 600
VIDEO_H = 400
WINDOW_W = 1000
WINDOW_H = 800

SCALE = 6.0  # Track scale
TRACK_RAD = 900 / SCALE  # Track is heavily morphed circle with this radius
PLAYFIELD = 2000 / SCALE  # Game over boundary
FPS = 50  # Frames per second
ZOOM = 2.7  # Camera zoom
ZOOM_FOLLOW = True  # Set to False for fixed view (don't use zoom)


TRACK_DETAIL_STEP = 21 / SCALE
TRACK_TURN_RATE = 0.31
TRACK_WIDTH = 40 / SCALE
BORDER = 8 / SCALE
BORDER_MIN_COUNT = 4
GRASS_DIM = PLAYFIELD / 20.0
# MAX_SHAPE_DIM = (
#     max(GRASS_DIM, TRACK_WIDTH, TRACK_DETAIL_STEP) * math.sqrt(2) * ZOOM * SCALE
# )


class CarRacingVFD(CarRacing):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # self.rewards
        self.previous_position = (0.0, 0.0)
        self.current_position = (0.0, 0.0)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ):
        super().reset(seed=seed)
        self._destroy()
        self.world.contactListener_bug_workaround = FrictionDetector(
            self, self.lap_complete_percent
        )
        self.world.contactListener = self.world.contactListener_bug_workaround
        self.reward = 0.0
        self.prev_reward = 0.0
        self.tile_visited_count = 0
        self.t = 0.0
        self.new_lap = False
        self.road_poly = []

        if self.domain_randomize:
            randomize = True
            if isinstance(options, dict):
                if "randomize" in options:
                    randomize = options["randomize"]

            self._reinit_colors(randomize)

        while True:
            success = self._create_track()
            if success:
                break
            if self.verbose:
                print(
                    "retry to generate track (normal if there are not many"
                    "instances of this message)"
                )
        self.car = Car(self.world, *self.track[0][1:4])


        # add previous car position
        x, y = self.car.hull.position
        self.previous_position = (x, y)
        self.current_position = (x, y)


        if self.render_mode == "human":
            self.render()
        return self.step(None)[0], {}

    def step(self, action: Union[np.ndarray, int]):
        assert self.car is not None
        if action is not None:
            if self.continuous:
                self.car.steer(-action[0])
                self.car.gas(action[1])
                self.car.brake(action[2])
            else:
                if not self.action_space.contains(action):
                    raise InvalidAction(
                        f"you passed the invalid action `{action}`. "
                        f"The supported action_space is `{self.action_space}`"
                    )
                self.car.steer(-0.6 * (action == 1) + 0.6 * (action == 2))
                self.car.gas(0.2 * (action == 3))
                self.car.brake(0.8 * (action == 4))

        self.car.step(1.0 / FPS)
        self.world.Step(1.0 / FPS, 6 * 30, 2 * 30)
        self.t += 1.0 / FPS

        self.state = self._render("state_pixels")

        step_reward = 0
        terminated = False
        truncated = False
        if action is not None:  # First step without action, called from reset()
            self.reward -= 0.1
            # We actually don't want to count fuel spent, we want car to be faster.
            # self.reward -=  10 * self.car.fuel_spent / ENGINE_POWER
            self.car.fuel_spent = 0.0
            step_reward = self.reward - self.prev_reward
            self.prev_reward = self.reward
            if self.tile_visited_count == len(self.track) or self.new_lap:
                # Truncation due to finishing lap
                # This should not be treated as a failure
                # but like a timeout
                truncated = True
            x, y = self.car.hull.position


            # save position
            # calculate movement reward
            prev_x, prev_y = self.current_position
            self.previous_position = (prev_x, prev_y)
            self.current_position = (x, y)

            point1 = np.array(self.previous_position)
            point2 = np.array(self.current_position)
            distance = np.linalg.norm(point1 - point2)
            scale = 10
            self.reward += distance * scale


            if abs(x) > PLAYFIELD or abs(y) > PLAYFIELD:
                terminated = True
                step_reward = -100

        if self.render_mode == "human":
            self.render()
        return self.state, step_reward, terminated, truncated, {}

# Create the environment
env_id = "CarRacing-v2"

def make_env():
    # return gym.make(env_id, render_mode="human")
    return CarRacingVFD(render_mode="human")

# Vectorize environment
env = DummyVecEnv([make_env])

# Apply VecTransposeImage to handle image observations
env = VecTransposeImage(env)

# env = Monitor(env)
# env = VecMonitor(env)


sac_model_v3_500k = SAC.load("sac_carracing_v3_model_200000", env=env)

# # Run an evaluation episode
# obs = env.reset()
# done = False
# reward = 0
# while not done:
#     action, _states = sac_model_900k.predict(obs, deterministic=True)
#     obs, rewards, done, info = env.step(action)
#     reward += rewards
#     env.render()

eval_seeds = [93]#, 122, 854]
for eval_seed in eval_seeds:
    env.seed(eval_seed)
    reward = evaluate_policy(sac_model_v3_500k, env, n_eval_episodes=1, render=True)
    # env.seed(eval_seed)
    # reward2 = evaluate_policy(model_10000, env, n_eval_episodes=1) #, render=True)
    # env.seed(eval_seed)
    # reward3 = evaluate_policy(model_15000, env, n_eval_episodes=1) #, render=True)
    print(f"EVAL REWARD WITH SEED {eval_seed}")
    print(reward)
    # print(reward2)
    # print(reward3)
