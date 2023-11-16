import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage

# Create the environment
env_id = "CarRacing-v2"

def make_env():
    return gym.make(env_id)

# Vectorize environment
env = DummyVecEnv([make_env])

# Apply VecTransposeImage to handle image observations
env = VecTransposeImage(env)

# Initialize the SAC model with a CNN policy
model = SAC("CnnPolicy", env, verbose=1)
# model = ProtoSAC("CnnPolicy", env, verbose=1)

# Training
time_steps = 50000  # Adjust based on computational resources
model.learn(total_timesteps=time_steps)

# Save the model
model.save("sac_carracing_model")

# Close the environment
env.close()


# Implement SAC with ProtoPNet critics
from .ProtoPNet.model import PPNet
from stable_baselines3 import SAC
from stable_baselines3.sac.policies import CnnPolicy

class ProtoSACPolicy(CnnPolicy):
    critic: PPNet
    critic_target: PPNet

class ProtoSAC(SAC):
    """
    Custom implementation of SAC with Prototypical Parts Network as critic models
    """
    policy: ProtoSACPolicy
