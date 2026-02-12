"""
core_rl_engine/plotting.py

Plotly figure helper functions for the RL Portfolio Dashboard.

Functions:
- fig_portfolio_value(returns_df_map, normalize=False, title=None)
- fig_cumulative_drawdown(returns_df_map, title=None)
- fig_rolling_sharpe(returns_df, window_days=63, title=None)
- fig_action_heatmap(actions_df, title=None, max_dates=200)
- fig_metrics_scatter(metrics_map, x_key='total_return', y_key='sharpe', title=None)

Expectations / input shapes:
- returns_df_map: dict[name -> pd.DataFrame] where each DataFrame has index = DatetimeIndex
  and a column 'portfolio_value'. If not indexed by date, function will attempt to convert index.
- returns_df: single pd.DataFrame (index datetime) with 'portfolio_value' column.
- actions_df: pd.DataFrame with columns ['date', 'asset', 'action' or 'weight'].
- metrics_map: dict[name -> dict(metrics...)] where each dict contains numeric metrics.
"""

from __future__ import annotations
from typing import Dict, Optional, Any
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --- helpers ---------------------------------------------------------------

def _ensure_df_indexed(df: pd.DataFrame, date_col: Optional[str] = None) -> pd.DataFrame:
    """
    Ensure DataFrame has a DatetimeIndex. If date_col provided, set it as index.
    Returns a copy.
    """
    if df is None:
        return pd.DataFrame()
    df = df.copy()
    if date_col and date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.set_index(date_col)
    if not pd.api.types.is_datetime64_any_dtype(df.index):
        try:
            df.index = pd.to_datetime(df.index)
        except Exception:
            # fallback: create a simple range index cast to dates
            df.index = pd.date_range("2000-01-01", periods=len(df), freq="D")
    return df.sort_index()

# --- plotting functions ---------------------------------------------------

def fig_portfolio_value(returns_df_map: Dict[str, pd.DataFrame],
                        normalize: bool = False,
                        title: Optional[str] = "Portfolio value") -> go.Figure:
    """
    Overlayed portfolio value chart for one or multiple models.

    Args:
        returns_df_map: dict name -> DataFrame with column 'portfolio_value' (or last numeric col)
        normalize: if True, normalize each series to 1.0 at start for easy comparison
        title: figure title

    Returns:
        plotly.graph_objects.Figure
    """
    fig = go.Figure()
    for name, df in (returns_df_map or {}).items():
        if df is None or df.empty:
            continue
        df = _ensure_df_indexed(df)
        if "portfolio_value" not in df.columns:
            # try to use last numeric column
            numeric_cols = df.select_dtypes("number").columns.tolist()
            if not numeric_cols:
                continue
            df["portfolio_value"] = df[numeric_cols[-1]]
        series = df["portfolio_value"].astype(float).dropna()
        if series.empty:
            continue
        y = series
        if normalize:
            y = y / float(series.iloc[0])
        fig.add_trace(go.Scatter(x=y.index, y=y.values, mode="lines", name=name, hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f}<extra></extra>"))

    fig.update_layout(title=title, xaxis_title="Date", yaxis_title=("Normalized" if normalize else "Portfolio value"))
    fig.update_xaxes(rangeslider_visible=True)
    return fig


def fig_cumulative_drawdown(returns_df_map: Dict[str, pd.DataFrame],
                            title: Optional[str] = "Cumulative returns & drawdown") -> go.Figure:
    """
    Subplot with cumulative returns (top) and drawdown (bottom) for one or many series.

    Args:
        returns_df_map: dict name -> DataFrame with 'portfolio_value'
        title: figure title
    """
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.06,
                        subplot_titles=("Cumulative return", "Drawdown"))

    for name, df in (returns_df_map or {}).items():
        if df is None or df.empty:
            continue
        df = _ensure_df_indexed(df)
        if "portfolio_value" not in df.columns:
            numeric_cols = df.select_dtypes("number").columns.tolist()
            if not numeric_cols:
                continue
            df["portfolio_value"] = df[numeric_cols[-1]]
        pv = df["portfolio_value"].astype(float).dropna()
        if pv.empty:
            continue
        pct = pv.pct_change().fillna(0)
        cum = (1 + pct).cumprod() - 1.0
        roll_max = pv.cummax()
        dd = (roll_max - pv) / roll_max
        fig.add_trace(go.Scatter(x=cum.index, y=cum.values, name=f"{name} cum", mode="lines",
                                 hovertemplate="%{x|%Y-%m-%d}<br>%{y:.4f}<extra></extra>"), row=1, col=1)
        fig.add_trace(go.Scatter(x=dd.index, y=dd.values, name=f"{name} dd", mode="lines",
                                 hovertemplate="%{x|%Y-%m-%d}<br>%{y:.4f}<extra></extra>"), row=2, col=1)

    fig.update_yaxes(title_text="Cumulative return", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown", row=2, col=1)
    fig.update_layout(title=title)
    fig.update_xaxes(rangeslider_visible=True)
    return fig


def fig_rolling_sharpe(returns_df: pd.DataFrame,
                       window_days: int = 63,
                       title: Optional[str] = "Rolling Sharpe") -> go.Figure:
    """
    Rolling Sharpe figure for a single returns DataFrame.

    Args:
        returns_df: DataFrame with 'portfolio_value' (index datetime)
        window_days: rolling window (approx number of business days)
    """
    df = _ensure_df_indexed(returns_df)
    if "portfolio_value" not in df.columns:
        numeric_cols = df.select_dtypes("number").columns.tolist()
        if not numeric_cols:
            return go.Figure()
        df["portfolio_value"] = df[numeric_cols[-1]]
    pv = df["portfolio_value"].astype(float).dropna()
    if pv.empty:
        return go.Figure()
    # simple daily returns
    returns = pv.pct_change().dropna()
    # rolling sharpe (simple method)
    rolling_mean = returns.rolling(window=window_days, min_periods=max(1, int(window_days/2))).mean()
    rolling_std = returns.rolling(window=window_days, min_periods=max(1, int(window_days/2))).std()
    with np.errstate(divide="ignore", invalid="ignore"):
        rolling_sharpe = (rolling_mean / rolling_std) * np.sqrt(252)
    rolling_sharpe = rolling_sharpe.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rolling_sharpe.index, y=rolling_sharpe.values, mode="lines", name="rolling_sharpe",
                             hovertemplate="%{x|%Y-%m-%d}<br>%{y:.3f}<extra></extra>"))
    fig.update_layout(title=title, xaxis_title="Date", yaxis_title="Sharpe")
    fig.update_xaxes(rangeslider_visible=True)
    return fig


def fig_action_heatmap(actions_df: pd.DataFrame,
                       title: Optional[str] = "Action heatmap",
                       max_dates: int = 200) -> go.Figure:
    """
    Heatmap of actions or weights: rows = asset, cols = date

    Args:
        actions_df: DataFrame with columns ['date','asset','action'/'weight'].
                    'date' can be string or datetime.
        max_dates: limit number of columns for performance (aggregates if needed)

    Returns:
        plotly Figure (Heatmap)
    """
    if actions_df is None or actions_df.empty:
        return go.Figure()

    df = actions_df.copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
    else:
        df.index = pd.to_datetime(df.index)

    # identify value column
    value_col = None
    for c in ("weight", "action", "value"):
        if c in df.columns:
            value_col = c
            break
    if value_col is None:
        # fallback to numeric column
        numeric_cols = df.select_dtypes("number").columns.tolist()
        if numeric_cols:
            value_col = numeric_cols[0]
        else:
            # cannot build heatmap
            return go.Figure()

    # pivot to asset x date
    try:
        pivot = df.reset_index().pivot_table(index="asset", columns="date", values=value_col, aggfunc="mean").fillna(0)
    except Exception:
        # try with explicit columns
        if "asset" not in df.columns:
            return go.Figure()
        pivot = df.reset_index().pivot_table(index="asset", columns="date", values=value_col, aggfunc="mean").fillna(0)

    # optionally reduce number of date columns
    cols = pivot.columns.sort_values()
    if len(cols) > max_dates:
        # aggregate to roughly max_dates by grouping
        groups = np.array_split(cols, max_dates)
        new_cols = []
        agg_frames = []
        for grp in groups:
            grp_name = grp[0].strftime("%Y-%m-%d")
            new_cols.append(grp_name)
            agg_frames.append(pivot[grp].mean(axis=1))
        pivot_reduced = pd.concat(agg_frames, axis=1)
        pivot_reduced.columns = new_cols
        pivot = pivot_reduced

    z = pivot.values
    x = [pd.to_datetime(c).strftime("%Y-%m-%d") if not isinstance(c, str) else c for c in pivot.columns]
    y = pivot.index.tolist()

    fig = go.Figure(data=go.Heatmap(z=z, x=x, y=y, colorbar=dict(title=value_col)))
    fig.update_layout(title=title, xaxis_nticks=20, height=300 + min(400, len(y) * 25))
    return fig


def fig_metrics_scatter(metrics_map: Dict[str, Dict[str, Any]],
                        x_key: str = "total_return",
                        y_key: str = "sharpe",
                        title: Optional[str] = "Strategy metrics scatter") -> go.Figure:
    """
    Scatter plot of metrics (e.g., Sharpe vs Return) for quick comparison.

    Args:
        metrics_map: dict name -> metrics dict with numeric keys
        x_key: metric name for x-axis
        y_key: metric name for y-axis
    """
    names = []
    xs = []
    ys = []
    texts = []
    for name, m in (metrics_map or {}).items():
        try:
            x = float(m.get(x_key, np.nan))
            y = float(m.get(y_key, np.nan))
        except Exception:
            x = np.nan
            y = np.nan
        names.append(name)
        xs.append(x)
        ys.append(y)
        texts.append(f"{name}<br>{x_key}: {x:.4f}<br>{y_key}: {y:.4f}")

    fig = go.Figure(data=go.Scatter(x=xs, y=ys, mode="markers+text", text=names, textposition="top center",
                                    hovertext=texts, hoverinfo="text", marker=dict(size=12)))
    fig.update_layout(title=title, xaxis_title=x_key, yaxis_title=y_key)
    return fig
