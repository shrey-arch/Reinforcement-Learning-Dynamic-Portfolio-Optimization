from pathlib import Path
import numpy as np
from stable_baselines3 import PPO

zip_path = Path('trained_models/ppo_portfolio_v1.zip')
print('ZIP exists:', zip_path.exists())

print('Loading model...')
model = PPO.load(str(zip_path))
print('Loaded model type:', type(model))

# Use the correct obs_dim discovered from your earlier run: 20
obs_dim = 20
dummy = np.zeros((obs_dim,), dtype=np.float32)

print('Calling predict(dummy_obs) with shape', dummy.shape)
try:
    action, _ = model.predict(dummy, deterministic=True)
    print('predict() returned type:', type(action))
    if hasattr(action, '__len__'):
        try:
            ln = len(action)
        except Exception:
            ln = 'unknown'
        print('action length (if array):', ln)
        # print first up to 10 elements
        try:
            print('sample action values (first 10):', list(action)[:10])
        except Exception:
            print('Could not list action values')
    else:
        print('action is scalar:', action)
except Exception as e:
    print('predict() raised exception:', repr(e))
