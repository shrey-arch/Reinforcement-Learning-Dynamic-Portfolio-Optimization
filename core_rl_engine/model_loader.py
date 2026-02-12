# core_rl_engine/model_loader.py
from stable_baselines3 import PPO
from pathlib import Path

_MODEL_CACHE = {}

def load_model(path: str):
    path = str(Path(path))
    if path in _MODEL_CACHE:
        return _MODEL_CACHE[path]
    model = PPO.load(path)  # adapt if different library
    _MODEL_CACHE[path] = model
    return model
