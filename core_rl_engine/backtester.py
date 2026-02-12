# src/backtester.py
import numpy as np
import pandas as pd
from stable_baselines3 import PPO  # only if you trained with PPO; guard accordingly
from typing import Tuple
from src.evaluator import daily_returns_from_nav

def simulate_portfolio_from_weights(price_df: pd.DataFrame,
                                    weight_df: pd.DataFrame,
                                    start_cash: float = 1.0,
                                    transaction_cost=0.0) -> pd.Series:
    """
    price_df: DataFrame of asset prices (index=dates, columns=assets). Must align with weight_df index or include same dates.
    weight_df: DataFrame of weights. Index must align with price_df (weights apply for next period returns).
        Common convention: weight at date t is applied to the returns from t -> t+1.
    transaction_cost: fraction cost per turnover (e.g., 0.001 = 10 bps per rebalanced dollar turnover)
    Returns: portfolio NAV series (index aligned to price_df.index)
    """
    # compute asset returns aligned
    asset_returns = price_df.pct_change().fillna(0)
    dates = price_df.index
    assets = price_df.columns

    # Ensure weights index covers same dates. If weight_df has less rows (e.g. starts later), align by forward/backfill.
    w = weight_df.reindex(dates).ffill().bfill()
    # Ensure columns same order
    w = w[assets]

    nav = pd.Series(index=dates, dtype=float)
    nav.iloc[0] = start_cash
    prev_weights = w.iloc[0].values
    for i in range(1, len(dates)):
        # portfolio return from day i-1 to i uses weights at i-1
        r = asset_returns.iloc[i].values  # returns t
        port_ret = np.dot(prev_weights, r)
        # apply return
        nav.iloc[i] = nav.iloc[i-1] * (1 + port_ret)
        # compute turnover when rebalancing at date i (weights at date i apply going forward)
        new_weights = w.iloc[i].values
        turnover = np.sum(np.abs(new_weights - prev_weights))
        cost = turnover * transaction_cost * nav.iloc[i]  # transaction cost proportion of NAV after return
        nav.iloc[i] -= cost
        prev_weights = new_weights.copy()
    return nav

def weights_from_rl_model(env_class, model_path: str, env_kwargs: dict = None, deterministic=True):
    """
    Robust rollout that loads an SB3 model, steps through a fresh env, and returns a weights DataFrame.
    - env_class: constructor/class for your PortfolioEnv
    - model_path: path to saved SB3 model (.zip)
    - env_kwargs: kwargs forwarded to env_class(...) (features, prices, asset_list, etc.)
    Returns:
      pd.DataFrame: index=dates, columns=asset tickers (or asset_i), rows=sum-to-1 weights
    """
    import numpy as np
    import pandas as pd
    from stable_baselines3 import PPO

    env_kwargs = env_kwargs or {}
    # Instantiate env
    env = env_class(**env_kwargs)

    # Load model (don't pass env to load; we will step manually)
    model = PPO.load(model_path)

    # Reset env: gymnasium reset returns (obs, info)
    reset_out = env.reset()
    if isinstance(reset_out, tuple) and len(reset_out) == 2:
        obs, reset_info = reset_out
    else:
        obs = reset_out
        reset_info = {}

    weights_list = []
    dates = []

    # Some envs use attributes for asset names; try to read them
    asset_names = getattr(env, "asset_list", None) or getattr(env, "asset_names", None)
    if asset_names is None:
        # fallback to generic names if we can't infer yet
        # we'll try to set proper columns at the end based on env/prices
        asset_names = []

    terminated = False
    truncated = False
    step = 0
    max_steps = (env_kwargs.get("end_idx", None) - env_kwargs.get("start_idx", 0) + 1) if ("end_idx" in env_kwargs) else None
    # defensive loop cap in case env never ends
    while True:
        # model.predict can accept single obs; ensure correct shape
        try:
            action, _ = model.predict(obs, deterministic=deterministic)
        except Exception:
            # some policies expect a batch dim; attempt to wrap then unwrap
            try:
                action, _ = model.predict(np.array(obs)[None, ...], deterministic=deterministic)
                if isinstance(action, (list, tuple, np.ndarray)) and getattr(action, "shape", None) and action.shape[0] == 1:
                    action = action[0]
            except Exception as e:
                raise RuntimeError(f"Model.predict failed during rollout: {e}")

        # Step using gymnasium signature: (obs, reward, terminated, truncated, info)
        step_out = env.step(action)
        if len(step_out) == 5:
            obs, reward, terminated, truncated, info = step_out
            done = bool(terminated or truncated)
        elif len(step_out) == 4:
            # old gym style (obs, reward, done, info)
            obs, reward, done, info = step_out
            terminated = done
            truncated = False
        else:
            raise RuntimeError(f"Unexpected env.step() return tuple length: {len(step_out)}")

        # Obtain a weight vector for this timestep
        w = None
        # Prefer: info['weights'] if provided and valid
        if isinstance(info, dict) and "weights" in info:
            w = info["weights"]
        # Next prefer: env.current_weights if present
        if w is None:
            if hasattr(env, "current_weights"):
                w = getattr(env, "current_weights")
        # Fallback: try to interpret action as weights (normalize if needed)
        if w is None:
            # action might be logits or already simplex; try to coerce numeric vector
            try:
                a = np.array(action, dtype=float).flatten()
                # if sum is close to 1 and all non-negative -> treat as weights
                if np.all(np.isfinite(a)) and np.sum(a) > 0:
                    # if negatives present, clip then normalize
                    a = np.clip(a, 0.0, None)
                    s = a.sum()
                    if s <= 0:
                        # fallback to equal weights
                        w = np.ones_like(a) / len(a)
                    else:
                        w = a / s
                else:
                    # unexpected case: shape or values bad
                    w = None
            except Exception:
                w = None

        if w is None:
            raise RuntimeError("Could not infer portfolio weights from env info/current_weights or action at step "
                               f"{step}. Please ensure your env exposes 'info[\"weights\"]' or 'env.current_weights' or that "
                               "action can be interpreted as a numeric vector.")

        # Convert w into flat 1-D numpy array
        w_arr = np.array(w, dtype=float).flatten()

        weights_list.append(w_arr)

        # Determine corresponding date for this step from info or env
        if isinstance(info, dict) and "date" in info:
            dates.append(info["date"])
        else:
            # Try env.prices index at current t-1 if available (env stores self.t after increment)
            try:
                # env.t was incremented at the end of step; the weight we just recorded corresponds to previous date
                idx = getattr(env, "t", None)
                if idx is None:
                    dates.append(step)
                else:
                    # if env has prices attribute, map idx-1 to date if possible
                    if hasattr(env, "prices"):
                        prices_index = getattr(env, "prices").index
                        # weight relates to date at env.prices.index[idx-1] if idx>0, else first
                        map_idx = max(0, idx - 1)
                        dates.append(prices_index[map_idx])
                    else:
                        dates.append(step)
            except Exception:
                dates.append(step)

        step += 1
        # break loop if environment signaled done
        if (terminated or truncated):
            break
        # defensive max step guard
        if max_steps is not None and step > (max_steps + 5):
            # allow a small buffer but then bail
            break
        # Avoid infinite loops: cap at a large number
        if step > 1000000:
            raise RuntimeError("Rollout exceeded 1,000,000 steps — aborting as a safety measure.")

    # Build DataFrame from collected weights
    # Ensure all rows have the same length
    lens = [len(x) for x in weights_list]
    if len(set(lens)) != 1:
        raise RuntimeError(f"Inconsistent weight vector lengths during rollout: observed lengths {sorted(set(lens))}")

    weights_arr = np.vstack(weights_list)
    # Determine column names
    if asset_names and len(asset_names) == weights_arr.shape[1]:
        cols = list(asset_names)
    else:
        # Try to read env.prices.columns if present
        if hasattr(env, "prices"):
            try:
                cols = list(env.prices.columns)[: weights_arr.shape[1]]
            except Exception:
                cols = [f"asset_{i}" for i in range(weights_arr.shape[1])]
        else:
            cols = [f"asset_{i}" for i in range(weights_arr.shape[1])]

    # Convert dates into pandas index if possible
    try:
        import pandas as pd
        idx = pd.to_datetime(dates)
    except Exception:
        idx = pd.Index(dates)

    weight_df = pd.DataFrame(weights_arr, index=idx, columns=cols)
    # Ensure each row sums to 1 (numerical safety)
    weight_df = weight_df.div(weight_df.sum(axis=1), axis=0).fillna(1.0 / weight_df.shape[1])

    return weight_df
