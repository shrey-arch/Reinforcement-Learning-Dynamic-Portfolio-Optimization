"""
phase2_portfolio_env_and_training.py

Contents:
- PortfolioEnv: a Gym-style environment for multi-asset portfolio allocation
- utility functions to load preprocessed CSV/Parquet data (assumes Phase 1 done)
- wrappers to enforce weight normalization and transaction costs
- training example using stable-baselines3 (PPO) and evaluation function
- saving/loading model & producing allocation / portfolio-history for dashboard

Run: python src/phase2_portfolio_env_and_training.py --train

Notes:
- Requires: gymnasium, numpy, pandas, stable_baselines3, torch, scikit-learn
- Adapt file paths / data-loading utilities to your Phase 1 outputs.

Author: Generated for your project MVP (Phase 2)
"""

import argparse
import os
from typing import Optional, Tuple, Dict

# Using 'gymnasium' for modern compatibility, but importing as 'gym' for brevity
import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces

# stable-baselines3 imports
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback

# --- Environment Class ---

class PortfolioEnv(gym.Env):
    """
    Gym-like environment for portfolio allocation over N assets.
    """

    # metadata = {"render.modes": ["human"]} # Removed render.modes for modern Gym/Gymnasium compatibility

    def __init__(
        self,
        features: pd.DataFrame,
        prices: pd.DataFrame,
        asset_list: list,
        window_size: int = 60,
        transaction_cost: float = 0.001,
        risk_aversion: float = 1.0,
        reward_scaling: float = 1.0,
        include_prev_weights: bool = True,
        volatility_window: int = 20,
        start_idx: int = 0,
        end_idx: Optional[int] = None,
        mode: str = "train",
    ):
        super().__init__()
        assert set(asset_list).issubset(set(prices.columns))

        self.features = features.copy()
        self.prices = prices.copy()
        self.asset_list = asset_list
        self.n_assets = len(asset_list)
        self.window_size = window_size
        self.transaction_cost = transaction_cost
        self.risk_aversion = risk_aversion
        self.reward_scaling = reward_scaling
        self.include_prev_weights = include_prev_weights
        self.volatility_window = volatility_window

        self.start_idx = start_idx
        self.end_idx = end_idx or len(self.prices) - 1
        self.mode = mode

        # Internal state
        self.t = self.start_idx

        # Initial portfolio: equal weight
        self.current_weights = np.array([1.0 / self.n_assets] * self.n_assets, dtype=np.float32)
        # Keep track of portfolio value (start 1.0)
        self.portfolio_value = 1.0

        # Build obs and action spaces
        # Observation: flattened features for each asset + optional previous weights
        sample_row = self._build_obs_for_index(self.t)
        obs_dim = sample_row.shape[0]

        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        # raw action in [0,1]^n, we'll normalize to get valid weights
        self.action_space = spaces.Box(low=0.0, high=1.0, shape=(self.n_assets,), dtype=np.float32)

        # History buffers for logging
        self.history = {
            "weights": [],
            "portfolio_value": [],
            "returns": [],
            "dates": [],
        }

    def _build_obs_for_index(self, idx: int) -> np.ndarray:
        """Return flattened observation vector for given index in the dataframes."""
        row = self.features.iloc[idx]
        obs = row.values.astype(np.float32)
        
        # Concatenate current features with the previous day's weights
        if self.include_prev_weights:
            obs = np.concatenate([obs, self.current_weights.astype(np.float32)])
            
        return obs

    def _get_asset_returns(self, idx: int) -> np.ndarray:
        """Return simple returns vector from idx to idx+1 for each asset (length n_assets)."""
        # handle edge: if idx+1 out of bounds, return zeros
        if idx + 1 > len(self.prices) - 1:
            return np.zeros(self.n_assets, dtype=np.float32)
            
        p0 = self.prices.iloc[idx][self.asset_list].values.astype(np.float32)
        p1 = self.prices.iloc[idx + 1][self.asset_list].values.astype(np.float32)
        
        # calculate return (p1-p0)/p0 and handle division by zero
        with np.errstate(divide='ignore', invalid='ignore'):
            ret = (p1 - p0) / p0
            ret = np.nan_to_num(ret, nan=0.0, posinf=0.0, neginf=0.0)
            
        return ret

    def _normalize_action(self, action: np.ndarray) -> np.ndarray:
        # action provided by agent in [0,1]^n. normalize to sum to 1
        eps = 1e-8
        a = np.clip(action, 0.0, 1.0)
        s = a.sum()
        
        if s <= eps:
            # if all zeros, fallback to equal weights
            return np.array([1.0 / self.n_assets] * self.n_assets, dtype=np.float32)
            
        return (a / s).astype(np.float32)

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, Dict]:
        super().reset(seed=seed)
        
        # Reset index to start_idx
        self.t = self.start_idx
        self.current_weights = np.array([1.0 / self.n_assets] * self.n_assets, dtype=np.float32)
        self.portfolio_value = 1.0
        self.history = {k: [] for k in self.history}
        
        obs = self._build_obs_for_index(self.t)
        info = {"initial_state": "Reset to equal weights."}
        
        # For gymnasium compatibility, reset returns (obs, info)
        return obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Apply the action (target weights), move one timestep forward, compute reward.
        Returns: observation, reward, terminated, truncated, info
        """
        assert action.shape == (self.n_assets,)
        target_weights = self._normalize_action(action)

        # 1. Compute transaction cost: proportional to L1 change in weights
        # Cost is calculated on the value that is traded.
        turnover = np.abs(target_weights - self.current_weights).sum()
        cost = self.transaction_cost * turnover * self.portfolio_value

        # 2. Get asset returns between t and t+1
        asset_rets = self._get_asset_returns(self.t)

        # 3. Portfolio return (assuming rebalancing occurs at t)
        gross_portfolio_ret = np.dot(target_weights, asset_rets)

        # 4. Update portfolio value
        self.portfolio_value = self.portfolio_value * (1.0 + gross_portfolio_ret) - cost

        # 5. Compute volatility and reward
        self.history["returns"].append(gross_portfolio_ret)
        recent = np.array(self.history["returns"][-self.volatility_window:]) if len(self.history["returns"]) > 0 else np.array([0.0])
        port_vol = float(recent.std(ddof=0)) if recent.size > 1 else 0.0

        # Reward: simple return - risk_aversion * volatility
        reward = float((gross_portfolio_ret - self.risk_aversion * port_vol) * self.reward_scaling)

        # 6. Update weights for the next step's observation
        self.current_weights = target_weights.copy()

        # 7. Log history
        self.history["weights"].append(self.current_weights.copy())
        self.history["portfolio_value"].append(self.portfolio_value)
        self.history["dates"].append(self.prices.index[self.t])

        # 8. Increment time
        self.t += 1
        
        # 9. Check termination (terminated=ran out of data, truncated=max steps reached)
        terminated = False
        truncated = False
        if self.t >= self.end_idx:
            terminated = True # Ran out of data

        # 10. Next observation
        if not terminated:
            obs = self._build_obs_for_index(self.t)
        else:
            # Return final observation if episode ended
            obs = self._build_obs_for_index(self.end_idx) 

        info = {
            "portfolio_value": self.portfolio_value,
            "gross_return": gross_portfolio_ret,
            "transaction_cost": cost,
            "date": self.prices.index[self.t-1]
        }

        # Gymnasium step returns (obs, reward, terminated, truncated, info)
        return obs.astype(np.float32), reward, terminated, truncated, info

    def render(self, mode="human"):
        # minimal render for debugging
        print(f"t={self.t}, pv={self.portfolio_value:.4f}, weights={np.round(self.current_weights,3)}")


# ----------------------------
# Utility functions
# ----------------------------

def load_data(prices_path: str, features_path: str, asset_list: list) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load price and features DataFrames from CSV.
    The 'prices' are used for calculating returns.
    The 'features' are used for the observation space.
    """
    print(f"Loading prices from: {prices_path}")
    prices = pd.read_csv(prices_path, index_col=0, parse_dates=True)
    prices = prices[asset_list].copy() # Ensure only target assets are kept
    
    print(f"Loading features from: {features_path}")
    features = pd.read_csv(features_path, index_col=0, parse_dates=True)
    
    # The 'features' DataFrame from Phase 1 contains original prices + features.
    # We must ensure only the features are passed to the agent's observation space.
    # Drop original price columns to prevent redundancy, as price returns are a feature.
    
    # Get column names that are only the tickers (prices)
    price_cols_to_drop = list(set(asset_list) & set(features.columns))
    features = features.drop(columns=price_cols_to_drop, errors='ignore')
    
    # Drop any remaining NaNs that resulted from the rolling calculations
    prices = prices.dropna()
    features = features.dropna()

    # Align indices: ensures features and prices have the exact same dates
    common_index = prices.index.intersection(features.index)
    prices = prices.loc[common_index]
    features = features.loc[common_index]
    
    print(f"Data alignment complete. Total steps: {len(prices)}")
    return prices, features


# ----------------------------
# Training and evaluation helpers
# ----------------------------

def make_env(prices, features, asset_list, start_idx=0, end_idx=None, seed: int = 0, **env_kwargs):
    def _init():
        # Instantiate PortfolioEnv
        env = PortfolioEnv(features=features, prices=prices, asset_list=asset_list, start_idx=start_idx, end_idx=end_idx, **env_kwargs)
        # Seed is handled by gymnasium's reset, but we include it for good measure
        return env

    # stable-baselines3 requires a vectorized environment
    return DummyVecEnv([_init])


def train_model(
    prices_path: str,
    features_path: str,
    asset_list: list,
    model_save_path: str = "ppo_portfolio.zip",
    total_timesteps: int = 200_000,
    checkpoint_every: int = 50_000,
):
    prices, features = load_data(prices_path, features_path, asset_list)

    # Use 80% for training
    train_end = int(len(prices) * 0.8)
    
    # Instantiate Environment
    env = make_env(prices, features, asset_list, start_idx=0, end_idx=train_end, 
                   transaction_cost=0.0005, # Adjusted to 0.05% (5 bps)
                   risk_aversion=1.0)
    
    # Create models directory if it doesn't exist
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    
    # Instantiate Model: PPO (Proximal Policy Optimization)
    model = PPO("MlpPolicy", 
                env, 
                verbose=1, 
                learning_rate=3e-5, # Slightly lower learning rate for stability
                n_steps=2048, 
                batch_size=64, 
                ent_coef=0.005, # Entropy encourages exploration
                tensorboard_log="./tensorboard_logs/") # TensorBoard for monitoring

    # Checkpoint callback
    os.makedirs("./checkpoints/", exist_ok=True)
    checkpoint_callback = CheckpointCallback(save_freq=checkpoint_every // env.num_envs, save_path="./checkpoints/", name_prefix="ppo_portfolio")

    print(f"Starting training for {total_timesteps} timesteps...")
    model.learn(total_timesteps=total_timesteps, callback=checkpoint_callback)

    model.save(model_save_path)
    print(f"\nModel saved to {model_save_path}")

    return model, env


def simulate_policy(model, prices, features, asset_list, start_idx: int = None, end_idx: int = None):
    """Run the trained model on a specified slice and return the history dict with allocations and portfolio values."""
    start_idx = 0 if start_idx is None else start_idx
    end_idx = len(prices) - 1 if end_idx is None else end_idx

    # Initialize a new environment for simulation (deterministic trading)
    env = PortfolioEnv(features=features, prices=prices, asset_list=asset_list, start_idx=start_idx, end_idx=end_idx, transaction_cost=0.0005, risk_aversion=1.0)
    obs, _ = env.reset()

    done = False
    while not done:
        # Use deterministic=True for evaluation to see the final, learned policy
        action, _ = model.predict(obs, deterministic=True)
        # Gymnasium step returns (obs, reward, terminated, truncated, info)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    # after done, env.history contains allocations etc.
    hist = env.history
    return hist


def evaluate_baselines(prices: pd.DataFrame, asset_list: list, start_idx: int = 0, end_idx: Optional[int] = None) -> Dict:
    """Compute baseline performance: equal-weight, buy-and-hold, and single-asset returns (for comparison)."""
    end_idx = end_idx or (len(prices) - 1)
    slice_prices = prices.iloc[start_idx:end_idx + 1]
    rets = slice_prices.pct_change().fillna(0)

    # Equal Weight (Rebalanced daily)
    ew_w = np.array([1.0 / len(asset_list)] * len(asset_list))
    ew_ret = (rets[asset_list] * ew_w).sum(axis=1)
    ew_pv = (1 + ew_ret).cumprod()

    # Buy and Hold (Start 1.0, don't rebalance)
    bh_pv = slice_prices[asset_list].mean(axis=1)
    # Normalize B&H start to 1.0
    bh_pv = bh_pv / bh_pv.iloc[0]

    baselines = {
        "equal_weight": ew_pv,
        "buy_and_hold_avg": bh_pv
    }

    # single asset series for full comparison
    for a in asset_list:
        baselines[f"asset_{a}"] = (1 + rets[a]).cumprod()

    return baselines


# ----------------------------
# CLI (Command Line Interface)
# ----------------------------

def main():
    parser = argparse.ArgumentParser(description="RL Portfolio Optimization Phase 2: Training and Evaluation")
    
    # --- UPDATED DEFAULTS TO MATCH PHASE 1 OUTPUT ---
    parser.add_argument("--prices", type=str, default="data/clean_etf_prices.csv", help="Path to cleaned prices CSV")
    parser.add_argument("--features", type=str, default="data/features_etf_data.csv", help="Path to features CSV")
    
    parser.add_argument("--assets", type=str, nargs='+', default=["SPY", "TLT", "QQQ", "GLD"], help="List of asset tickers to use")
    parser.add_argument("--train", action='store_true', help="Train a model")
    parser.add_argument("--eval", action='store_true', help="Evaluate saved model")
    
    # Set model directory for better organization
    parser.add_argument("--model", type=str, default="trained_models/ppo_portfolio_v1.zip", help="Model path")
    
    parser.add_argument("--timesteps", type=int, default=200_000, help="Total timesteps for training")
    args = parser.parse_args()

    prices_path = args.prices
    features_path = args.features
    asset_list = args.assets

    if args.train:
        print("Loading data and training model...")
        train_model(prices_path, features_path, asset_list, model_save_path=args.model, total_timesteps=args.timesteps)

    if args.eval:
        print("Loading data for evaluation...")
        prices, features = load_data(prices_path, features_path, asset_list)
        
        # Load model
        model = PPO.load(args.model)
        
        # Test on the last 20% of data
        start_test = int(len(prices) * 0.8)
        hist = simulate_policy(model, prices, features, asset_list, start_idx=start_test, end_idx=len(prices) - 1)

        # Convert history into DataFrame for easy plotting / dashboard
        df_weights = pd.DataFrame(hist['weights'], index=hist['dates'], columns=asset_list)
        df_pv = pd.Series(hist['portfolio_value'], index=hist['dates'], name='RL_Portfolio_Value')

        # Compute baselines
        baselines = evaluate_baselines(prices, asset_list, start_idx=start_test, end_idx=len(prices) - 1)
        df_baselines = pd.DataFrame(baselines)
        
        # Combine all output
        df_out = pd.concat([df_pv, df_weights, df_baselines], axis=1)
        out_path = "data/eval_history_test_set.csv"
        df_out.to_csv(out_path)
        print(f"\nEvaluation history saved to {out_path}")

 # [Insert this block of code below the main() definition, but before if __name__ == "__main__"]

# ----------------------------
# Sanity Check Function (TEMPORARY ADDITION)
# ----------------------------

def run_sanity_checks():
    from stable_baselines3.common.env_checker import check_env
    
    prices_path = "data/clean_etf_prices.csv"
    features_path = "data/features_etf_data.csv"
    asset_list = ["SPY", "TLT", "QQQ", "GLD"]
    
    print("\n--- Running PortfolioEnv Sanity Checks ---")
    
    try:
        prices, features = load_data(prices_path, features_path, asset_list)
        env = PortfolioEnv(features, prices, asset_list)

        check_env(env, warn=True)
        print("✅ Environment passed Gym/Gymnasium compliance check.")

        obs, info = env.reset()
        
        print("-" * 40)
        print(f"✅ N_ASSETS: {env.n_assets}")
        print(f"✅ ACTION SPACE SHAPE: {env.action_space.shape}")
        print(f"✅ OBSERVATION SPACE SHAPE: {env.observation_space.shape}")
        print(f"✅ INITIAL OBSERVATION SHAPE: {obs.shape}")

        _, reward, terminated, truncated, info = env.step(env.action_space.sample())
        
        print(f"✅ FIRST STEP Reward: {reward:.4f}")
        print(f"✅ New Portfolio Value: {info['portfolio_value']:.4f}")
        print("-" * 40)

    except Exception as e:
        print(f"❌ Environment failed sanity check: {e}")
        
    return       

if __name__ == "__main__":
    # --- REVERTED TO MAIN CLI EXECUTION ---
    main()
