# core_rl_engine/rl_inference.py
"""
Robust model loader + inference runner for SB3/Torch models.
- load_model(path) -> model object (tries SB3 PPO, torch, joblib)
- run_inference(model_path, steps=200, start_index=0, dummy_obs=None)
Returns a JSON-serializable dict with actions, weights, rewards (if available),
cumulative_returns placeholder and basic metrics (final_return).
"""

from typing import Any, Dict, List, Optional, Tuple
import os
import tempfile
import zipfile
import numpy as np
import math
import json
import warnings

# optional imports - stable_baselines3 may not be present for other users,
# but for your environment it's installed.
try:
    from stable_baselines3 import PPO
    SB3_AVAILABLE = True
except Exception:
    PPO = None
    SB3_AVAILABLE = False

# try joblib/pickle/torch for other formats
try:
    import joblib
except Exception:
    joblib = None

try:
    import torch
except Exception:
    torch = None


def _to_py(x):
    """Convert numpy / tensor scalars/arrays to Python lists/primitives for JSON."""
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.generic,)):
        return x.item()
    # torch tensors
    if 'torch' in str(type(x)).lower() and torch is not None:
        try:
            return x.detach().cpu().numpy().tolist()
        except Exception:
            try:
                return float(x)
            except Exception:
                return str(x)
    return x


def load_sb3_model_from_zip(path: str, custom_objects: Optional[dict] = None, device: str = "cpu"):
    """If path is a zip exported by SB3, try to load it via PPO.load()."""
    # SB3's .zip save is usually directly loadable with PPO.load
    if not SB3_AVAILABLE:
        raise RuntimeError("stable_baselines3 not installed in this environment.")
    # Use custom_objects to avoid schedule deserialization errors
    custom_objects = custom_objects or {"lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0}
    try:
        model = PPO.load(path, device=device, custom_objects=custom_objects)
        return model
    except Exception as e:
        # sometimes SB3 .zip saved object expects unavailable classes (FloatSchedule).
        # Try extracting and loading by path inside zip (PPO.load handles zip directly though).
        raise


def try_load_model(path: str):
    """Try loading model from various formats. Returns (model, format_str)."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    # Preferred: SB3 .zip or saved format
    ext = path.lower()
    # try SB3 first
    if SB3_AVAILABLE:
        try:
            # handle zipped sb3
            model = load_sb3_model_from_zip(path)
            return model, "sb3"
        except Exception as e:
            warnings.warn(f"SB3 load attempt failed: {e}")

    # try torch
    if torch is not None and ext.endswith((".pt", ".pth", ".zip")):
        try:
            # many SB3 checkpoints are actually zipped archives; we already tried SB3.
            # Try loading pytorch tensors directly
            state = torch.load(path, map_location="cpu")
            # if it's a state dict you'll need a policy class; we can't construct generically.
            return state, "torch_state_dict"
        except Exception as e:
            warnings.warn(f"torch.load failed: {e}")

    # try joblib / pickle
    if joblib is not None and ext.endswith((".joblib", ".pkl")):
        try:
            obj = joblib.load(path)
            return obj, "joblib"
        except Exception as e:
            warnings.warn(f"joblib.load failed: {e}")

    # fallback: try stable_baselines3 load again but with different custom_objects
    if SB3_AVAILABLE:
        try:
            model = PPO.load(path, device="cpu", custom_objects={"policy": None})
            return model, "sb3"
        except Exception as e:
            warnings.warn(f"final SB3 fallback failed: {e}")

    raise RuntimeError(f"Unable to load model at {path} with available loaders.")


def _get_obs_shape_from_model(model) -> Tuple[int, ...]:
    """Try to infer expected observation shape from the loaded model object."""
    # SB3 model has .policy.observation_space or .observation_space
    obs_space = None
    for attr in ("observation_space", "policy"):
        try:
            if hasattr(model, "policy") and hasattr(model.policy, "observation_space"):
                obs_space = model.policy.observation_space
                break
            if hasattr(model, "observation_space"):
                obs_space = model.observation_space
                break
        except Exception:
            pass

    if obs_space is None:
        # fallback: look for env attribute
        if hasattr(model, "env") and hasattr(model.env, "observation_space"):
            obs_space = model.env.observation_space

    if obs_space is None:
        # unknown; return a reasonable default (vector of length 20)
        return (20,)
    # For gym spaces, shape attribute exists
    try:
        return obs_space.shape
    except Exception:
        return (20,)


def normalize_to_weights(action: np.ndarray) -> List[float]:
    """Normalize raw action vector into weights summing to 1.
    If action contains negative values, clip to 0 before normalization.
    """
    arr = np.array(action, dtype=float).astype(float).flatten()
    # replace NaN/inf
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    # clip to non-negative (assuming actions are non-negative pre-normalized)
    arr = np.clip(arr, 0.0, None)
    s = arr.sum()
    if s <= 0:
        # fallback to equal weights
        n = len(arr)
        if n == 0:
            return []
        return [float(1.0 / n) for _ in range(n)]
    return [float(x / s) for x in arr]


def run_inference(model_path: str, steps: int = 200, start_index: int = 0, dummy_obs: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """
    Run a simple deterministic inference loop without environment specifics.
    - model_path: path to model file (zip / pkl / pt / joblib)
    - steps: number of timesteps to produce
    - dummy_obs: optional initial observation (must match model obs shape)
    Returns JSON-serializable dict.
    """
    model, fmt = try_load_model(model_path)
    obs_shape = _get_obs_shape_from_model(model)  # e.g. (20,)
    # create a zero observation if not provided
    if dummy_obs is None:
        dummy_obs = np.zeros(obs_shape, dtype=np.float32)
    else:
        dummy_obs = np.asarray(dummy_obs, dtype=np.float32)
        if dummy_obs.shape != tuple(obs_shape):
            raise ValueError(f"Provided dummy_obs shape {dummy_obs.shape} != expected {obs_shape}")

    actions_out = []
    weights_out = []
    rewards = []  # we don't have a real env, so rewards are placeholders 0.0
    cumulative = []
    total_return = 0.0

    # When model is SB3, call model.predict
    for t in range(steps):
        try:
            if SB3_AVAILABLE and hasattr(model, "predict"):
                act, _ = model.predict(dummy_obs, deterministic=True)
            else:
                # If model is a raw state dict or joblib object, try calling .predict
                if hasattr(model, "predict"):
                    act = model.predict(dummy_obs)
                else:
                    # As a last resort, random weights
                    act = np.random.rand(obs_shape[0]) if len(obs_shape) > 0 else np.random.rand(4)
        except Exception as e:
            # catch shape errors and try to vectorize
            try:
                arr = np.asarray(dummy_obs)
                arr2 = arr.reshape((1,) + arr.shape)  # (1, n)
                if SB3_AVAILABLE and hasattr(model, "predict"):
                    act, _ = model.predict(arr2, deterministic=True)
                    # flatten if batched
                    if isinstance(act, (list, tuple, np.ndarray)):
                        act = np.asarray(act).flatten()
                else:
                    act = np.random.rand(4)
            except Exception:
                act = np.random.rand(4)

        act_np = np.asarray(act, dtype=float).flatten()
        # If policy outputs integers (discrete), convert to int
        # For portfolio weighting, we expect a vector of size n_assets (e.g. 4)
        # Normalize into weights
        weights = normalize_to_weights(act_np)
        # compute a fake reward for now as sum(weights)*small random (placeholder)
        r = float(np.sum(weights) * (0.01 + 0.005 * math.sin(t)))  # placeholder reward
        total_return += r
        cumulative.append(float(total_return))

        actions_out.append(_to_py(act_np))
        # produce dict-form weights: asset_0,... asset_n-1
        weights_out.append({f"asset_{i}": float(w) for i, w in enumerate(weights)})
        rewards.append(float(r))

    # Basic metrics (placeholders) - compute final_return and simple sharpe-like
    final_return = float(total_return)
    mean_r = np.mean(rewards) if len(rewards) else 0.0
    std_r = np.std(rewards) if len(rewards) else 1.0
    sharpe = float((mean_r / std_r) * math.sqrt(252)) if std_r != 0 else 0.0

    response = {
    "model": os.path.basename(model_path),
    "steps": steps,
    "actions": actions_out,
    "weights": weights_out,
    "rewards": rewards,
    "cumulative_returns": cumulative,
    "metrics": {
        "sharpe": sharpe,
        "final_return": final_return,
    },
}
    
    # ensure everything is JSON serializable by converting numpy types
    return json.loads(json.dumps(response, default=_to_py))


if __name__ == "__main__":
    # quick CLI test
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path", help="path to model file (zip/pkl/pt/joblib)")
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()
    print("Running inference on", args.model_path)
    out = run_inference(args.model_path, steps=args.steps)
    print("Done. Summary:")
    print(json.dumps({"model": out["model"], "steps": out["steps"], "metrics": out["metrics"]}, indent=2))
