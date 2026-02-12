import numpy as np
import pandas as pd
from typing import Dict, Any

from core_rl_engine.benchmarks import (
    equal_weight_strategy,
    buy_and_hold_strategy
)

# -------------------------
# Utilities
# -------------------------

def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna()

def simulate_portfolio(returns: pd.DataFrame, weights: pd.DataFrame):
    """
    returns: DataFrame of asset returns
    weights: DataFrame of weights (same index, same columns)
    """
    aligned_weights = weights.loc[returns.index]
    portfolio_returns = (aligned_weights * returns).sum(axis=1)

    cumulative = (1 + portfolio_returns).cumprod()
    return portfolio_returns, cumulative

def sharpe_ratio(returns: pd.Series, eps=1e-8):
    return np.sqrt(252) * returns.mean() / (returns.std() + eps)

def max_drawdown(cumulative: pd.Series):
    peak = cumulative.cummax()
    dd = (cumulative - peak) / peak
    return dd.min()

# -------------------------
# Main runner
# -------------------------

def run_benchmark(
    prices: pd.DataFrame,
    strategy: str,
    initial_weights=None
) -> Dict[str, Any]:

    returns = compute_returns(prices)
    dates = returns.index
    assets = returns.columns
    n_assets = len(assets)

    # ---- choose strategy ----
    if strategy == "equal_weight":
        weights = equal_weight_strategy(dates, n_assets, assets)

    elif strategy == "buy_and_hold":
        if initial_weights is None:
            initial_weights = np.ones(n_assets) / n_assets
        weights = buy_and_hold_strategy(dates, initial_weights, assets)

    else:
        raise ValueError(f"Unknown benchmark strategy: {strategy}")

    # ---- simulate ----
    port_returns, cumulative = simulate_portfolio(returns, weights)

    # ---- output JSON ----
    weights_json = [
        {asset: float(w) for asset, w in row.items()}
        for _, row in weights.iterrows()
    ]

    return {
        "strategy": strategy,
        "weights": weights_json,
        "rewards": port_returns.tolist(),
        "cumulative_returns": cumulative.tolist(),
        "metrics": {
            "sharpe": float(sharpe_ratio(port_returns)),
            "max_drawdown": float(max_drawdown(cumulative)),
            "final_return": float(cumulative.iloc[-1] - 1)
        }
    }
