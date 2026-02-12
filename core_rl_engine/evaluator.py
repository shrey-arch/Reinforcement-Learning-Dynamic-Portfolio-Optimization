# src/evaluator.py
import numpy as np
import pandas as pd

def annualized_return(portfolio_values, periods_per_year=252):
    # portfolio_values: pd.Series of portfolio NAV (index=dates)
    # compute total return and annualize
    total_ret = portfolio_values.iloc[-1] / portfolio_values.iloc[0] - 1.0
    years = (portfolio_values.index[-1] - portfolio_values.index[0]).days / 365.25
    if years <= 0:
        return np.nan
    return (1 + total_ret) ** (1/years) - 1

def daily_returns_from_nav(nav: pd.Series):
    return nav.pct_change().fillna(0)

def annualized_volatility(portfolio_values, periods_per_year=252):
    dr = daily_returns_from_nav(portfolio_values)
    return dr.std(ddof=1) * np.sqrt(periods_per_year)

def sharpe_ratio(portfolio_values, risk_free_rate=0.0, periods_per_year=252):
    dr = daily_returns_from_nav(portfolio_values)
    rf_daily = risk_free_rate / periods_per_year
    excess = dr - rf_daily
    mean_excess = excess.mean()
    std_excess = excess.std(ddof=1)
    if std_excess == 0:
        return np.nan
    sr = mean_excess / std_excess * np.sqrt(periods_per_year)
    return sr

def max_drawdown(portfolio_values):
    # returns max drawdown (positive number) and drawdown series
    running_max = portfolio_values.cummax()
    drawdown = (running_max - portfolio_values) / running_max
    max_dd = drawdown.max()
    return max_dd, drawdown

def turnover_from_weight_series(weights_df):
    """
    weights_df: DataFrame of weights indexed by date, columns assets. We assume weights sum to 1 each row.
    Turnover definition: sum |w_t - w_{t-1}| averaged across periods (or cumulative).
    Returns average daily turnover (sum abs diffs / n_periods) and total turnover (sum across periods).
    """
    diffs = weights_df.diff().abs().fillna(0)
    per_period_turnover = diffs.sum(axis=1)
    avg_turnover = per_period_turnover.mean()
    total_turnover = per_period_turnover.sum()
    return avg_turnover, total_turnover, per_period_turnover

def aggregate_metrics(nav_series, weights_df=None, risk_free_rate=0.0):
    # returns dict of key metrics
    ann_ret = annualized_return(nav_series)
    ann_vol = annualized_volatility(nav_series)
    sr = sharpe_ratio(nav_series, risk_free_rate=risk_free_rate)
    mdd, dd_series = max_drawdown(nav_series)
    metrics = {
        "annualized_return": ann_ret,
        "annualized_volatility": ann_vol,
        "sharpe": sr,
        "max_drawdown": mdd
    }
    if weights_df is not None:
        avg_turn, total_turn, per_period = turnover_from_weight_series(weights_df)
        metrics.update({"avg_turnover": avg_turn, "total_turnover": total_turn})
    return metrics
