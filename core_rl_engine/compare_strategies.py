import os
import pandas as pd
import numpy as np

from src.portfolio_env import PortfolioEnv
from src.benchmarks import (
    equal_weight_strategy,
    buy_and_hold_strategy,
    rolling_markowitz_weights,
    markowitz_max_sharpe
)
from src.backtester import simulate_portfolio_from_weights
from src.evaluator import aggregate_metrics

from stable_baselines3 import PPO

PRICES_PATH = "data/clean_etf_prices.csv"
FEATURES_PATH = "data/features_etf_data.csv"
MODEL_PATH = "trained_models/ppo_portfolio_v1.zip"

ASSETS = ["SPY", "TLT", "QQQ", "GLD"]   # adjust if you have more assets
TRANSACTION_COST = 0.0005


def load_price_data():
    df = pd.read_csv(PRICES_PATH, parse_dates=["Date"], index_col="Date")
    return df[ASSETS]


def load_features():
    df = pd.read_csv(FEATURES_PATH, parse_dates=["Date"], index_col="Date")
    # Drop price columns from features file (your Phase 2 code does this)
    df = df.drop(columns=[c for c in ASSETS if c in df.columns], errors="ignore")
    return df


def run_comparison():
    # ------------------------------
    # 1) Load Data
    # ------------------------------
    prices = load_price_data()
    features = load_features()

    # Align prices and features
    common_idx = prices.index.intersection(features.index)
    prices = prices.loc[common_idx]
    features = features.loc[common_idx]

    dates = prices.index
    n = len(prices)

    # Train/test split: same 80/20 as Phase 2 code
    train_end = int(n * 0.8)
    test_start = train_end
    test_dates = prices.index[test_start:]

    # ------------------------------
    # 2) BENCHMARK STRATEGIES
    # ------------------------------

    # Equal-weight
    eq_w = equal_weight_strategy(test_dates, len(ASSETS), asset_names=ASSETS)
    eq_nav = simulate_portfolio_from_weights(prices.loc[test_dates], eq_w, TRANSACTION_COST)

    # Buy-and-hold
    initial_w = np.ones(len(ASSETS)) / len(ASSETS)
    bh_w = buy_and_hold_strategy(test_dates, initial_w, asset_names=ASSETS)
    bh_nav = simulate_portfolio_from_weights(prices.loc[test_dates], bh_w, TRANSACTION_COST)

    # Static Markowitz (fit ONLY on training period!)
    train_returns = prices.iloc[:train_end].pct_change().dropna()
    try:
        mv_w = markowitz_max_sharpe(train_returns)
    except:
        mv_w = np.ones(len(ASSETS)) / len(ASSETS)

    mv_w_df = pd.DataFrame([mv_w], index=[test_dates[0]], columns=ASSETS).reindex(test_dates).ffill()
    mv_nav = simulate_portfolio_from_weights(prices.loc[test_dates], mv_w_df, TRANSACTION_COST)

    # Rolling Markowitz
    all_returns = prices.pct_change().dropna()
    rolling_w_all = rolling_markowitz_weights(all_returns, window=252)
    rolling_w = rolling_w_all.reindex(test_dates).ffill().bfill()
    rolling_nav = simulate_portfolio_from_weights(prices.loc[test_dates], rolling_w, TRANSACTION_COST)

    # ------------------------------
    # 3) RL MODEL EVALUATION
    # ------------------------------
    rl_nav = None
    rl_weights = None

    try:
        print("\nLoading RL model...")
        model = PPO.load(MODEL_PATH)

        # Build an evaluation environment
        env = PortfolioEnv(
            features=features,
            prices=prices,
            asset_list=ASSETS,
            start_idx=test_start,
            end_idx=n - 1,
            transaction_cost=0.0005,
            risk_aversion=1.0,
            mode="test",
        )

        obs, info = env.reset()
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

        # Get RL history
        rl_weights = pd.DataFrame(env.history["weights"], index=env.history["dates"], columns=ASSETS)
        rl_nav = pd.Series(env.history["portfolio_value"], index=env.history["dates"], name="RL_NAV")

        # Align RL results to test_dates
        rl_weights = rl_weights.reindex(test_dates).ffill().bfill()
        rl_nav = rl_nav.reindex(test_dates).ffill().bfill()

        print("✅ RL evaluation complete")

    except Exception as e:
        print("❌ RL evaluation failed:", e)

    # ------------------------------
    # 4) METRICS
    # ------------------------------
    results = {
        "EqualWeight": aggregate_metrics(eq_nav, eq_w),
        "BuyHold": aggregate_metrics(bh_nav, bh_w),
        "MarkowitzStatic": aggregate_metrics(mv_nav, mv_w_df),
        "MarkowitzRolling": aggregate_metrics(rolling_nav, rolling_w),
    }

    if rl_nav is not None:
        results["RL"] = aggregate_metrics(rl_nav, rl_weights)

    metrics_df = pd.DataFrame(results).T
    print("\n=== Strategy Comparison (Test Set) ===")
    print(metrics_df)

    # Save output
    os.makedirs("data", exist_ok=True)
    metrics_df.to_csv("data/compare_metrics.csv")
    print("Saved metrics → data/compare_metrics.csv")

    return metrics_df


if __name__ == "__main__":
    run_comparison()
