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

import torch as th
from torch.nn import functional as F
from stable_baselines3.common.utils import get_parameters_by_name, polyak_update
import numpy as np

# Implement SAC with ProtoPNet critics

class CustomCritic(ContinuousCritic):
    def __init__(self, observation_space, action_space, net_arch, features_extractor_class, features_extractor_kwargs):
        features_dim = 3 # TODO: what does this do?
        super(CustomCritic, self).__init__(
            observation_space, 
            action_space, 
            net_arch, 
            features_extractor_class(observation_space, **features_extractor_kwargs), 
            features_dim, 
            # normalize_images
        )
        
        # Initialize PPNet with correct dimensions, replace this with the correct initialization as per your requirements
        self.critic = construct_PPNet(base_architecture='resnet18', pretrained=True, img_size=96, prototype_shape=(2000, 512, 1, 1), num_classes=1)
        self.critic2 = construct_PPNet(base_architecture='resnet18', pretrained=True, img_size=96, prototype_shape=(2000, 512, 1, 1), num_classes=1)
        # TODO: update num_classes to number of reward components

    def forward(self, obs, actions):
        # Extract features using PPNet
        critic_logits, critic_min_distances = self.critic(obs)
        critic_logits2, critic_min_distances2 = self.critic2(obs)

        return critic_logits, critic_logits2
        # TODO: WHAT TO DO W MIN DISTANCES?


class CustomSACPolicy(SACPolicy):
    def _build(self, lr_schedule):
        # self._build_mlp_extractor()
        self.actor = self.make_actor()
        self.actor.optimizer = self.optimizer_class(
            self.actor.parameters(),
            lr=lr_schedule(1),  # type: ignore[call-arg]
            **self.optimizer_kwargs,
        )
        self.critic = self.make_critic()
        # self.critic = self.make_critic(features_extractor=None)
        critic_parameters = list(self.critic.parameters())
        self.critic.optimizer = self.optimizer_class(
            critic_parameters,
            lr=lr_schedule(1),  # type: ignore[call-arg]
            **self.optimizer_kwargs,
        )
        self.critic_target = self.make_critic()
        # Target networks should always be in eval mode
        self.critic_target.set_training_mode(False)

    def make_critic(self):
        # net_arch = self._get_net_arch()
        return CustomCritic(
            self.observation_space,
            self.action_space,
            net_arch=self.net_arch,
            features_extractor_class=self.features_extractor_class,
            features_extractor_kwargs=self.features_extractor_kwargs,
            # normalize_images=self.normalize_images
        )

    def forward(self, obs, deterministic=False):
        # Implement the forward pass for the policy (actor) using SACPolicy's methods
        return self._predict(obs, deterministic=deterministic)


class ProtoSAC(SAC):
    """
    Custom implementation of SAC with Prototypical Parts Network as critic models
    """
    # policy: CustomSACPolicy # TODO: this alone didn't work*
    policy: CustomSACPolicy
    critic: CustomCritic
    critic_target: CustomCritic

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        # Switch to train mode (this affects batch norm / dropout)
        self.policy.set_training_mode(True)
        # Update optimizers learning rate
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]

        # Update learning rate according to lr schedule
        self._update_learning_rate(optimizers)

        ent_coef_losses, ent_coefs = [], []
        actor_losses, critic_losses = [], []

        for gradient_step in range(gradient_steps):
            # Sample replay buffer
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)  # type: ignore[union-attr]

            # We need to sample because `log_std` may have changed between two gradient steps
            if self.use_sde:
                self.actor.reset_noise()

            # Action by the current actor for the sampled state
            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                # Important: detach the variable from the graph
                # so we don't change it with other losses
                # see https://github.com/rail-berkeley/softlearning/issues/60
                ent_coef = th.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor

            ent_coefs.append(ent_coef.item())

            # Optimize entropy coefficient, also called
            # entropy temperature or alpha in the paper
            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with th.no_grad():
                # Select action according to policy
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                # Compute the next Q values: min over all critics targets

                # TODO: need wrapper for replay_data?
                # TODO: normalize obs?
                next_q_values = th.cat(self.critic_target(replay_data.next_observations.float(), next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)

                # add entropy term
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                # td error + entropy term
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * self.gamma * next_q_values

            # Get current Q-values estimates for each critic network
            # using action from the replay buffer
            current_q_values = self.critic(replay_data.observations.float(), replay_data.actions)

            # Compute critic loss
            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            assert isinstance(critic_loss, th.Tensor)  # for type checker
            critic_losses.append(critic_loss.item())  # type: ignore[union-attr]

            # Optimize the critic
            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            # Compute actor loss
            # Alternative: actor_loss = th.mean(log_prob - qf1_pi)
            # Min over all critic networks
            q_values_pi = th.cat(self.critic(replay_data.observations.float(), actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)
            actor_loss = (ent_coef * log_prob - min_qf_pi).mean()
            actor_losses.append(actor_loss.item())

            # Optimize the actor
            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            # Update target networks
            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                # Copy running stats, see GH issue #996
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        if len(ent_coef_losses) > 0:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))

# Train SAC on Car Racing environment

# Create the environment
env_id = "CarRacing-v2"

def make_env():
    return gym.make(env_id)

# Vectorize environment
env = DummyVecEnv([make_env])

# Apply VecTransposeImage to handle image observations
env = VecTransposeImage(env)

# Initialize the SAC model with a CNN policy
# example_model = SAC("CnnPolicy", env, verbose=1)
model = ProtoSAC(CustomSACPolicy, env, verbose=1)

# Training
time_steps = 50000  # Adjust based on computational resources
model.learn(total_timesteps=time_steps)

# Save the model
model.save("sac_carracing_model")

# Close the environment
env.close()
