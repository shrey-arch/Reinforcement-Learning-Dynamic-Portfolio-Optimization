import gymnasium as gym
from stable_baselines3 import PPO

# Test environment creation
env = gym.make("CartPole-v1")
print("✅ Environment test passed!")

# Test algorithm initialization
model = PPO("MlpPolicy", env, verbose=1)
print("✅ Algorithm test passed!")

env.close()
print("🎉 All systems go! Ready for reinforcement learning!")