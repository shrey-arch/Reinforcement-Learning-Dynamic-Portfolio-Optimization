# test_load_predict.py
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO

zip_path = Path("trained_models/ppo_portfolio_v1.zip")
print("ZIP exists:", zip_path.exists())

model = PPO.load(str(zip_path))
print("Loaded model type:", type(model))

# Try predict with a dummy zero vector of length 24 (if wrong we will see an error)
dummy = np.zeros((24,), dtype=np.float32)
action, _ = model.predict(dummy, deterministic=True)
print("Action type:", type(action), "len(if array):", (len(action) if hasattr(action,'__len__') else 'scalar'))
print("Sample action (first 5):", (list(action)[:5] if hasattr(action,'__len__') else action))
