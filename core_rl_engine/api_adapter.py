"""
core_rl_engine/api_adapter.py

Adapter / glue layer between the Dashboard UI and your RL engine (backtester / model loader).

Responsibilities:
- load_model(path) -> opaque model object (cached)
- run_backtest(model_or_path, start_date, end_date, capital, **opts) -> standardized dict result
- Provide a mock fallback if your backtester functions are not yet implemented
- Lightweight in-memory caching for model loads and backtest outputs

Standardized result format (dict):
{
  "model_name": str,
  "start_date": "YYYY-MM-DD",
  "end_date": "YYYY-MM-DD",
  "capital": float,
  "returns": [ {"date": "YYYY-MM-DD", "portfolio_value": float, ...}, ... ],
  "asset_values": [ {"date":"YYYY-MM-DD", "asset":"ETF_A", "value": float}, ... ],  # optional
  "actions": [ {"date":"YYYY-MM-DD", "asset":"ETF_A", "action": float_or_str, "weight": float?}, ... ],
  "metrics": {"cagr": float, "sharpe": float, "volatility": float, "max_drawdown": float, "total_return": float},
  "metadata": {"loader": str, "notes": "..."}
}
"""

from __future__ import annotations
import os
import json
import logging
import importlib
from typing import Any, Dict, Optional, Tuple
from datetime import datetime, timedelta
from functools import lru_cache
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
_ch = logging.StreamHandler()
_ch.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
logger.addHandler(_ch)

# Try to import a backtester module in the same package if it exists.
_BACKTESTER_MOD_NAME = "core_rl_engine.backtester"
_try_mod = None
try:
    _try_mod = importlib.import_module(_BACKTESTER_MOD_NAME)
    logger.info(f"Found backtester module: {_BACKTESTER_MOD_NAME}")
except Exception:
    _try_mod = None
    logger.info(f"No backtester module '{_BACKTESTER_MOD_NAME}' importable — adapter will use mocks.")


# -------------------------
# CACHING & HELPERS
# -------------------------
# Simple in-memory caches. Keys are strings to avoid unhashable types.
_MODEL_CACHE: Dict[str, Any] = {}
_BACKTEST_CACHE: Dict[str, Dict] = {}


def _cache_key_for_backtest(model_identifier: str, start: str, end: str, capital: float, opts: Optional[Dict]) -> str:
    # deterministically create a cache key for backtest results
    opts = opts or {}
    try:
        opts_serial = json.dumps(opts, sort_keys=True, default=str)
    except Exception:
        opts_serial = str(opts)
    return f"{model_identifier}::start={start}::end={end}::cap={capital}::opts={opts_serial}"


def _parse_dates(start_date: str, end_date: str) -> Tuple[pd.DatetimeIndex, pd.Timestamp, pd.Timestamp]:
    s = pd.to_datetime(start_date)
    e = pd.to_datetime(end_date)
    if s > e:
        raise ValueError("start_date must be <= end_date")
    # business-day index by default
    idx = pd.date_range(s, e, freq="B")
    return idx, s, e


# -------------------------
# Metrics helpers (simple)
# -------------------------
def _calc_metrics_from_series(portfolio_values: pd.Series, capital: float) -> Dict[str, float]:
    """
    Compute simple metrics from portfolio value time series.
    Returns a dict with cagr, total_return, volatility, sharpe, max_drawdown
    """
    if portfolio_values.empty:
        return {"cagr": 0.0, "total_return": 0.0, "volatility": 0.0, "sharpe": 0.0, "max_drawdown": 0.0}
    # daily returns
    pv = portfolio_values.sort_index()
    daily_ret = pv.pct_change().dropna()
    total_return = (pv.iloc[-1] / pv.iloc[0]) - 1.0
    days = (pv.index[-1] - pv.index[0]).days or 1
    years = days / 365.25
    cagr = (pv.iloc[-1] / pv.iloc[0]) ** (1.0 / max(years, 1e-9)) - 1.0
    volatility = float(daily_ret.std() * np.sqrt(252)) if not daily_ret.empty else 0.0
    sharpe = float((daily_ret.mean() / (daily_ret.std() + 1e-12)) * np.sqrt(252)) if not daily_ret.empty else 0.0
    # max drawdown
    roll_max = pv.cummax()
    drawdown = (roll_max - pv) / roll_max
    max_drawdown = float(drawdown.max()) if not drawdown.empty else 0.0
    return {"cagr": float(cagr), "total_return": float(total_return), "volatility": float(volatility),
            "sharpe": float(sharpe), "max_drawdown": float(max_drawdown)}


# -------------------------
# Public adapter functions
# -------------------------
def load_model(model_path: str, use_cache: bool = True) -> Any:
    """
    Load a model artifact and return an opaque model object used by run_backtest().
    If your repo provides core_rl_engine.backtester.load_model(path) it will call it.
    Otherwise it returns a small placeholder object (dict) referencing the path.

    Args:
        model_path: path to model file (zip, pth, folder, etc). Can be relative to repo root.
        use_cache: whether to cache loaded model in-memory

    Returns:
        model_obj (opaque)
    """
    model_identifier = os.path.basename(model_path)
    if use_cache and model_identifier in _MODEL_CACHE:
        logger.info(f"Using cached model for '{model_identifier}'")
        return _MODEL_CACHE[model_identifier]

    # if backtester module exposes load_model, prefer that
    if _try_mod is not None and hasattr(_try_mod, "load_model"):
        try:
            logger.info(f"Loading model via {_BACKTESTER_MOD_NAME}.load_model('{model_path}')")
            model_obj = _try_mod.load_model(model_path)
            if use_cache:
                _MODEL_CACHE[model_identifier] = model_obj
            return model_obj
        except Exception as e:
            logger.exception(f"Error calling {_BACKTESTER_MOD_NAME}.load_model: {e}")
            # fallthrough to fallback

    # fallback: minimal model descriptor
    logger.info(f"No real loader found — returning placeholder model descriptor for '{model_identifier}'")
    placeholder = {"__placeholder_model__": True, "path": model_path, "name": model_identifier, "loaded_at": datetime.utcnow().isoformat()}
    if use_cache:
        _MODEL_CACHE[model_identifier] = placeholder
    return placeholder


def run_backtest(model_or_path: Any, start_date: str, end_date: str, capital: float = 100000.0,
                 rebalance: str = "daily", txn_cost: float = 0.0005, extra_options: Optional[Dict] = None,
                 use_cache: bool = True) -> Dict:
    """
    Run a backtest for a given model and return the standardized dict result.

    Behavior:
    - If core_rl_engine.backtester.run_backtest exists, it will be called with a few guessed signatures.
    - If not present, a synthetic mock backtest is produced (useful for UI development).

    Args:
        model_or_path: either an opaque model object (returned by load_model) or a path str
        start_date, end_date: "YYYY-MM-DD" or date-like strings
        capital: initial capital
        rebalance: rebalance frequency hint (ignored by mock)
        txn_cost: transaction cost fraction (e.g., 0.0005)
        extra_options: dict of optional args passed to backtester
        use_cache: whether to fetch/store backtest result in adapter cache

    Returns:
        standardized result dict (see module docstring)
    """
    extra_options = extra_options or {}
    # determine model identifier for caching and metadata
    model_identifier = None
    if isinstance(model_or_path, str):
        model_identifier = os.path.basename(model_or_path)
    elif isinstance(model_or_path, dict) and "name" in model_or_path:
        model_identifier = model_or_path.get("name")
    else:
        # fallback to object repr
        model_identifier = getattr(model_or_path, "name", None) or getattr(model_or_path, "__class__", type(model_or_path)).__name__

    cache_key = _cache_key_for_backtest(model_identifier, start_date, end_date, float(capital), extra_options)
    if use_cache and cache_key in _BACKTEST_CACHE:
        logger.info(f"Using cached backtest for key: {cache_key}")
        return _BACKTEST_CACHE[cache_key]

    # Try to use real backtester if available
    if _try_mod is not None and hasattr(_try_mod, "run_backtest"):
        run_fn = getattr(_try_mod, "run_backtest")
        try:
            logger.info(f"Calling {_BACKTESTER_MOD_NAME}.run_backtest for model {model_identifier}")
            # Try a few common signatures. The user should make their run_backtest accept one of these.
            try:
                result = run_fn(model_or_path, start_date, end_date, capital=capital,
                                rebalance=rebalance, txn_cost=txn_cost, **extra_options)
            except TypeError:
                # try simpler signature
                try:
                    result = run_fn(model_or_path, start_date, end_date, capital)
                except TypeError:
                    # try signature that expects path only
                    result = run_fn(os.path.abspath(model_or_path), start_date, end_date, capital)
            # normalize or validate result here (best-effort)
            std = _standardize_result(result, model_identifier, start_date, end_date, capital)
            if use_cache:
                _BACKTEST_CACHE[cache_key] = std
            return std
        except Exception as e:
            logger.exception(f"Error while calling backtester.run_backtest: {e}")
            # fallback to mock

    # Fallback: produce a mock synthetic backtest
    logger.info(f"Producing mock backtest for model {model_identifier} (start={start_date}, end={end_date})")
    idx, sdate, edate = _parse_dates(start_date, end_date)
    n = len(idx)
    if n <= 0:
        raise ValueError("No trading days in requested date range")

    rng = np.random.default_rng(abs(hash(model_identifier)) % (2 ** 32))
    # synthetic daily returns: small positive drift + noise
    daily_rets = rng.normal(loc=0.0005, scale=0.01, size=n)
    pv = (1 + pd.Series(daily_rets, index=idx)).cumprod() * float(capital)

    # simple synthetic actions: random weights across 5 assets
    assets = ["ETF_A", "ETF_B", "ETF_C", "ETF_D", "CASH"]
    actions = []
    for dt in idx:
        weights = rng.dirichlet(np.ones(len(assets)))
        for a, w in zip(assets, weights):
            # record action only if not cash or weight > small threshold
            actions.append({"date": dt.strftime("%Y-%m-%d"), "asset": a, "action": "weight", "weight": float(w)})

    returns_list = [{"date": d.strftime("%Y-%m-%d"), "portfolio_value": float(p)} for d, p in zip(idx, pv)]
    pv_series = pd.Series(pv.values, index=idx)
    metrics = _calc_metrics_from_series(pv_series, float(capital))

    result = {
        "model_name": model_identifier,
        "start_date": sdate.strftime("%Y-%m-%d"),
        "end_date": edate.strftime("%Y-%m-%d"),
        "capital": float(capital),
        "returns": returns_list,
        "asset_values": [],  # optional detail
        "actions": actions,
        "metrics": metrics,
        "metadata": {"loader": "adapter_mock", "notes": "synthetic mock backtest from api_adapter"}
    }

    if use_cache:
        _BACKTEST_CACHE[cache_key] = result
    return result


# -------------------------
# Result normalization helper
# -------------------------
def _standardize_result(raw: Any, model_identifier: str, start_date: str, end_date: str, capital: float) -> Dict:
    """
    Try to convert a backtester-specific return value into the standardized dict.
    This is best-effort — if raw appears already standardized, return it.
    """
    # If it's already a dict with expected keys, return as-is (with minor fills)
    if isinstance(raw, dict) and "returns" in raw and "actions" in raw and "metrics" in raw:
        std = dict(raw)  # shallow copy
        std.setdefault("model_name", model_identifier)
        std.setdefault("start_date", start_date)
        std.setdefault("end_date", end_date)
        std.setdefault("capital", float(capital))
        std.setdefault("metadata", {"loader": _BACKTESTER_MOD_NAME})
        return std

    # If the backtester returns a pandas DataFrame (returns series), wrap it
    if isinstance(raw, pd.DataFrame):
        df = raw.copy()
        if "portfolio_value" not in df.columns:
            # try last column as value
            df.columns = [c if isinstance(c, str) else str(c) for c in df.columns]
            df["portfolio_value"] = df.iloc[:, -1]
        returns_list = []
        for idx, row in df.iterrows():
            d = pd.to_datetime(idx).strftime("%Y-%m-%d")
            returns_list.append({"date": d, "portfolio_value": float(row["portfolio_value"])})
        pv_series = pd.Series([r["portfolio_value"] for r in returns_list], index=pd.to_datetime([r["date"] for r in returns_list]))
        metrics = _calc_metrics_from_series(pv_series, float(capital))
        return {
            "model_name": model_identifier,
            "start_date": start_date,
            "end_date": end_date,
            "capital": float(capital),
            "returns": returns_list,
            "asset_values": [],
            "actions": [],
            "metrics": metrics,
            "metadata": {"loader": _BACKTESTER_MOD_NAME}
        }

    # Unknown format: serialize raw into metadata and return an empty returns with a note
    logger.warning("Backtester returned an unknown format; wrapping into standard dict with metadata")
    return {
        "model_name": model_identifier,
        "start_date": start_date,
        "end_date": end_date,
        "capital": float(capital),
        "returns": [],
        "asset_values": [],
        "actions": [],
        "metrics": {},
        "metadata": {"loader": _BACKTESTER_MOD_NAME, "raw_return_repr": str(type(raw)), "raw": str(raw)[:1000]}
    }


# -------------------------
# Utility: clear caches
# -------------------------
def clear_caches():
    """Clear in-memory model and backtest caches (useful during development)."""
    _MODEL_CACHE.clear()
    _BACKTEST_CACHE.clear()
    logger.info("Cleared api_adapter caches.")


# -------------------------
# Example usage / quick smoke test
# -------------------------
if __name__ == "__main__":
    # Quick smoke run to verify adapter works standalone
    test_model_path = "trained_models/ppo_portfolio_v1.zip"
    # create a placeholder file path (not required to exist for mock)
    m = load_model(test_model_path)
    print("Loaded model descriptor:", m)
    res = run_backtest(m, "2023-01-01", "2023-12-31", capital=100000.0)
    print("Backtest keys:", list(res.keys()))
    print("First 3 returns sample:", res["returns"][:3])
    print("Metrics:", res["metrics"])
