# src/benchmarks.py
import numpy as np
import pandas as pd
from scipy.optimize import minimize

def equal_weight_strategy(dates, n_assets, asset_names=None):
    """Return a DataFrame of weights (index=dates, columns=asset_names or asset_i) equal weight each day."""
    w = np.ones(n_assets) / n_assets
    if asset_names is None:
        cols = [f"asset_{i}" for i in range(n_assets)]
    else:
        cols = list(asset_names)
    df = pd.DataFrame(index=dates, columns=cols, dtype=float)
    df.loc[:] = w
    return df

def buy_and_hold_strategy(dates, initial_weights, asset_names=None):
    """Hold initial_weights across all dates (initial_weights must sum to 1)."""
    n_assets = len(initial_weights)
    if asset_names is None:
        cols = [f"asset_{i}" for i in range(n_assets)]
    else:
        cols = list(asset_names)
    df = pd.DataFrame(index=dates, columns=cols, dtype=float)
    df.loc[:] = initial_weights
    return df


def markowitz_max_sharpe(returns, risk_free_rate=0.0, bounds=(0.0, 1.0)):
    """
    Compute long-only Markowitz weights that maximize Sharpe ratio.
    returns: pd.DataFrame of asset returns (index=dates)
    Returns: weights (numpy array) for the whole sample (single static allocation).
    """
    mu = returns.mean() * 252.0  # annualized mean
    cov = returns.cov() * 252.0  # annualized covariance
    n = len(mu)

    def neg_sharpe(w):
        port_ret = w @ mu
        port_vol = np.sqrt(w @ cov.values @ w)
        if port_vol == 0:
            return 1e6
        sharpe = (port_ret - risk_free_rate) / port_vol
        return -sharpe

    cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
    bnds = tuple([bounds] * n)
    x0 = np.ones(n) / n
    res = minimize(neg_sharpe, x0, bounds=bnds, constraints=cons)
    if not res.success:
        raise RuntimeError("Markowitz optimization failed: " + res.message)
    return res.x

def rolling_markowitz_weights(returns, window=252, risk_free_rate=0.0, bounds=(0.0,1.0)):
    """
    Compute rolling Markowitz weights (rebalanced each day) using previous `window` days.
    returns: pd.DataFrame of daily returns
    Returns: pd.DataFrame weights (index=returns.index[window:], columns=assets)
    """
    assets = returns.columns
    weights = []
    index = returns.index[window:]
    for i in range(window, len(returns)):
        sample = returns.iloc[i-window:i]
        try:
            w = markowitz_max_sharpe(sample, risk_free_rate=risk_free_rate, bounds=bounds)
        except Exception:
            w = np.ones(len(assets)) / len(assets)
        weights.append(w)
    wdf = pd.DataFrame(weights, index=index, columns=assets)
    return wdf
