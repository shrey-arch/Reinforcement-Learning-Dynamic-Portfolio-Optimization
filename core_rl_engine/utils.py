"""
core_rl_engine/utils.py

Small utility functions for portfolio / backtest metrics.

Functions:
- to_returns(price_or_returns, kind="price"|"returns") -> pd.Series
- sharpe(returns, periods_per_year=252, rf=0.0) -> float
- volatility(returns, periods_per_year=252) -> float
- cagr(price_series, periods_per_year=252) -> float
- max_drawdown(price_series) -> float
- rolling_sharpe(returns, window, periods_per_year=252) -> pd.Series
- resample_to_business_days(series, method="ffill") -> pd.Series
- validate_series(series, require_index=True) -> pd.Series

Notes:
- All functions expect pandas Series indexed by datetime-like values.
- `price_series` functions expect a price / portfolio value series (not returns).
- `returns` functions expect simple returns (pct change), i.e. r_t = (p_t / p_{t-1}) - 1
"""

from __future__ import annotations
from typing import Optional, Union
import numpy as np
import pandas as pd
import warnings

# --- helpers / validation ---------------------------------------------------

def validate_series(series: Union[pd.Series, pd.DataFrame],
                    require_index: bool = True,
                    convert_index: bool = True) -> pd.Series:
    """
    Ensure input is a pandas Series with a DatetimeIndex (if requested).
    If a DataFrame is provided, its first column is used.

    Args:
        series: pd.Series or pd.DataFrame
        require_index: if True, raises ValueError when index is not datetime-like
        convert_index: if True, attempt pd.to_datetime on the index

    Returns:
        pd.Series (copy)
    """
    if isinstance(series, pd.DataFrame):
        if series.shape[1] == 0:
            raise ValueError("Empty DataFrame provided")
        # take first column
        series = series.iloc[:, 0]

    if not isinstance(series, pd.Series):
        try:
            series = pd.Series(series)
        except Exception as e:
            raise ValueError(f"Unable to convert input to pd.Series: {e}")

    if convert_index:
        try:
            series.index = pd.to_datetime(series.index)
        except Exception:
            # if conversion fails, leave as-is and optionally raise below
            pass

    if require_index:
        if not pd.api.types.is_datetime64_any_dtype(series.index):
            raise ValueError("Series index must be datetime-like (or convertible). If using plain integer index, set require_index=False.")

    return series.copy()


# --- conversion -------------------------------------------------------------

def to_returns(price_or_returns: Union[pd.Series, pd.DataFrame, np.ndarray, list],
               kind: str = "price") -> pd.Series:
    """
    Convert a price (portfolio value) series to simple returns, or validate returns.

    Args:
        price_or_returns: series-like of prices or returns
        kind: "price" to compute pct_change, "returns" to treat input as returns

    Returns:
        pd.Series of simple returns (float)
    """
    if kind not in ("price", "returns"):
        raise ValueError("kind must be 'price' or 'returns'")

    if kind == "returns":
        if isinstance(price_or_returns, (pd.Series, pd.DataFrame)):
            ser = price_or_returns
            if isinstance(ser, pd.DataFrame):
                ser = ser.iloc[:, 0]
            ser = validate_series(ser, require_index=False)
            return ser.astype(float).copy()
        else:
            return pd.Series(price_or_returns).astype(float)

    # kind == "price"
    ser = price_or_returns
    if isinstance(ser, (pd.Series, pd.DataFrame)):
        if isinstance(ser, pd.DataFrame):
            ser = ser.iloc[:, 0]
        ser = validate_series(ser)
        ret = ser.pct_change().dropna()
        return ret.astype(float)
    else:
        # attempt to convert to Series first
        ser = pd.Series(ser)
        ser.index = pd.date_range(start=pd.Timestamp.today(), periods=len(ser), freq="D")
        return ser.pct_change().dropna().astype(float)


# --- core metrics ----------------------------------------------------------

def volatility(returns: Union[pd.Series, list, np.ndarray],
               periods_per_year: int = 252) -> float:
    """
    Annualized volatility of returns (std * sqrt(periods_per_year)).

    Args:
        returns: series of simple returns
        periods_per_year: e.g., 252 for daily, 12 for monthly

    Returns:
        float (annualized volatility). Returns 0.0 for empty or constant series.
    """
    if not isinstance(returns, pd.Series):
        returns = pd.Series(returns)
    returns = returns.dropna().astype(float)
    if returns.empty:
        return 0.0
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe(returns: Union[pd.Series, list, np.ndarray],
           periods_per_year: int = 252,
           rf: float = 0.0) -> float:
    """
    Annualized Sharpe ratio (excess return over risk-free / volatility).

    Args:
        returns: simple returns (not log returns)
        periods_per_year: frequency for annualization
        rf: annual risk-free rate as decimal (e.g., 0.01 for 1%). This function assumes rf is annual.

    Returns:
        float (Sharpe). If volatility == 0, returns 0.0
    """
    if not isinstance(returns, pd.Series):
        returns = pd.Series(returns)
    returns = returns.dropna().astype(float)
    if returns.empty:
        return 0.0

    # convert annual rf to per-period rf
    per_period_rf = (1.0 + rf) ** (1.0 / periods_per_year) - 1.0 if rf != 0 else 0.0
    excess = returns - per_period_rf
    mean_excess = excess.mean()
    std = excess.std(ddof=1)
    if std <= 0 or np.isclose(std, 0.0):
        return 0.0
    return float((mean_excess / std) * np.sqrt(periods_per_year))


def cagr(price_series: Union[pd.Series, list, np.ndarray],
         periods_per_year: int = 252) -> float:
    """
    Compound Annual Growth Rate.

    Args:
        price_series: series of portfolio values (chronological)
        periods_per_year: e.g., 252 for daily

    Returns:
        CAGR as decimal (e.g., 0.05 for 5%). Returns 0.0 for trivial inputs.
    """
    if not isinstance(price_series, pd.Series):
        price_series = pd.Series(price_series)

    price_series = price_series.dropna().astype(float)
    if price_series.empty:
        return 0.0

    # ensure index is datetime to compute number of periods -> years
    try:
        price_series.index = pd.to_datetime(price_series.index)
        total_days = (price_series.index[-1] - price_series.index[0]).days
    except Exception:
        # fallback: use length-based estimation
        total_periods = len(price_series)
        years = total_periods / float(periods_per_year)
        if years <= 0:
            return 0.0
        start = float(price_series.iloc[0])
        end = float(price_series.iloc[-1])
        if start <= 0:
            return 0.0
        return float((end / start) ** (1.0 / years) - 1.0)

    if total_days <= 0:
        return 0.0
    years = total_days / 365.25
    start = float(price_series.iloc[0])
    end = float(price_series.iloc[-1])
    if start <= 0 or end <= 0:
        return 0.0
    return float((end / start) ** (1.0 / years) - 1.0)


def max_drawdown(price_series: Union[pd.Series, list, np.ndarray]) -> float:
    """
    Maximum drawdown computed from a price / portfolio value series.

    Args:
        price_series: chronological price series (index should be datetime-like, but not required)

    Returns:
        max drawdown as decimal (e.g., 0.25 for 25%).
    """
    if not isinstance(price_series, pd.Series):
        price_series = pd.Series(price_series)
    price_series = price_series.dropna().astype(float)
    if price_series.empty:
        return 0.0

    # compute running max and drawdown
    roll_max = price_series.cummax()
    drawdowns = (roll_max - price_series) / roll_max
    if drawdowns.empty:
        return 0.0
    return float(drawdowns.max())


# --- rolling metrics -------------------------------------------------------

def rolling_sharpe(returns: Union[pd.Series, list, np.ndarray],
                   window: int,
                   periods_per_year: int = 252,
                   min_periods: Optional[int] = None) -> pd.Series:
    """
    Rolling Sharpe ratio over a fixed window (window in number of observations).

    Args:
        returns: series of simple returns
        window: window size in observations (e.g., 63 for ~3 months if daily)
        periods_per_year: used for annualization factor sqrt()
        min_periods: minimum periods required for a value; defaults to max(1, int(window*0.5))

    Returns:
        pd.Series of rolling Sharpe (float). Index matches input returns index.
    """
    if not isinstance(returns, pd.Series):
        returns = pd.Series(returns)
    returns = returns.dropna().astype(float)
    if min_periods is None:
        min_periods = max(1, int(window * 0.5))
    if returns.empty:
        return pd.Series(dtype=float)

    rolling_mean = returns.rolling(window=window, min_periods=min_periods).mean()
    rolling_std = returns.rolling(window=window, min_periods=min_periods).std(ddof=1)
    # avoid division by zero
    with np.errstate(divide="ignore", invalid="ignore"):
        rolling = (rolling_mean / rolling_std) * np.sqrt(periods_per_year)
    rolling = rolling.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return rolling.astype(float)


# --- resampling / utility --------------------------------------------------

def resample_to_business_days(series: Union[pd.Series, pd.DataFrame],
                              method: str = "ffill") -> pd.Series:
    """
    Resample series to business days (Mon-Fri) filling missing values.

    Args:
        series: pd.Series or pd.DataFrame
        method: fill method (ffill, bfill, nearest, or 'interpolate')

    Returns:
        pd.Series indexed by business days
    """
    if isinstance(series, pd.DataFrame):
        # operate on first column
        series = series.iloc[:, 0]

    series = validate_series(series)
    bidx = pd.date_range(series.index.min(), series.index.max(), freq="B")
    if method == "ffill":
        out = series.reindex(bidx).ffill()
    elif method == "bfill":
        out = series.reindex(bidx).bfill()
    elif method == "interpolate":
        out = series.reindex(bidx).interpolate()
    else:
        # default: nearest fill
        out = series.reindex(bidx).ffill().bfill()
    return out


# --- quick smoke tests -----------------------------------------------------

if __name__ == "__main__":
    # simple smoke checks
    print("Running utils.py smoke tests...")

    idx = pd.bdate_range("2023-01-01", "2023-12-31")
    rng = np.random.default_rng(42)
    # synthetic price series with slight drift
    daily_rets = rng.normal(loc=0.0006, scale=0.01, size=len(idx))
    price = (1 + pd.Series(daily_rets, index=idx)).cumprod() * 100000.0

    print(f"Price sample: {price.iloc[:3].to_list()}")
    returns = to_returns(price, kind="price")
    print(f"Returns head: {returns.iloc[:3].to_list()}")

    vol = volatility(returns)
    sr = sharpe(returns)
    cg = cagr(price)
    dd = max_drawdown(price)
    rolling = rolling_sharpe(returns, window=63)

    print(f"Volatility (annualized): {vol:.6f}")
    print(f"Sharpe (annualized): {sr:.6f}")
    print(f"CAGR: {cg:.6%}")
    print(f"Max drawdown: {dd:.6%}")
    print(f"Rolling Sharpe sample: {rolling.dropna().iloc[:3].to_list() if not rolling.dropna().empty else []}")

    # resampling test (should be same since already business days)
    resampled = resample_to_business_days(price)
    print(f"Resampled length: {len(resampled)} (original {len(price)})")
