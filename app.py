# app.py
from dash import Dash, Input, Output
from dashboard.layout import create_layout
from dash import html
import plotly.graph_objs as go
import requests, json
import numpy as np
import pandas as pd

from core_rl_engine.benchmarks import (
    equal_weight_strategy,
    buy_and_hold_strategy
)

# =========================
# App setup
# =========================
app = Dash(__name__)
app.layout = create_layout(models=[])

BACKEND_URL = "http://127.0.0.1:8000"

# =========================
# Load price data
# =========================
PRICES_DF = pd.read_csv(
    "data/clean_etf_prices.csv",
    parse_dates=["Date"],
    index_col="Date"
)

ASSETS = list(PRICES_DF.columns)

# =========================
# Utility functions
# =========================
def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna()


def portfolio_value(returns, weights, start_value=1.0):
    aligned = returns.loc[weights.index]
    port_ret = (aligned * weights).sum(axis=1)
    return start_value * (1 + port_ret).cumprod()


# =========================
# Precompute benchmarks
# =========================
RETURNS_DF = compute_returns(PRICES_DF)
DATES = RETURNS_DF.index

EQ_WEIGHTS = equal_weight_strategy(DATES, len(ASSETS), ASSETS)
BH_WEIGHTS = buy_and_hold_strategy(DATES, EQ_WEIGHTS.iloc[0].values, ASSETS)

EQ_CURVE = portfolio_value(RETURNS_DF, EQ_WEIGHTS)
BH_CURVE = portfolio_value(RETURNS_DF, BH_WEIGHTS)

# =========================
# Populate model dropdown
# =========================
@app.callback(
    Output("model-selector", "options"),
    Output("model-selector", "value"),
    Input("init-interval", "n_intervals"),
)
def fetch_model_list(n):
    if not n:
        return [], None
    try:
        r = requests.get(f"{BACKEND_URL}/models", timeout=3)
        r.raise_for_status()
        models = r.json().get("models", [])
        opts = [{"label": m, "value": m} for m in models]
        return opts, (models[0] if models else None)
    except Exception:
        return [], None


# =========================
# Benchmark comparison graph
# =========================
@app.callback(
    Output("benchmark-graph", "figure"),
    Input("run-inference-btn", "n_clicks"),
    Input("strategy-selector", "value"),
    Input("model-selector", "value"),
)
def plot_portfolio_comparison(_, strategy, model):
    traces = [
        go.Scatter(x=EQ_CURVE.index, y=EQ_CURVE, name="Equal Weight", line=dict(dash="dash")),
        go.Scatter(x=BH_CURVE.index, y=BH_CURVE, name="Buy & Hold", line=dict(dash="dot")),
    ]

    return {
        "data": traces,
        "layout": {
            "title": "Benchmark Portfolio Value (Log Scale)",
            "yaxis": {"type": "log"},
            "xaxis": {"title": "Date"},
        },
    }


# =========================
# Model info, metric, allocation
# =========================
@app.callback(
    Output("output-area", "children"),
    Output("metric-graph", "figure"),
    Output("alloc-chart", "figure"),
    Input("load-btn", "n_clicks"),
    Input("run-inference-btn", "n_clicks"),
    Input("model-selector", "value"),
    Input("strategy-selector", "value"),
)
def run_strategy(load_clicks, run_clicks, model, strategy):
    empty_fig = {"data": [], "layout": {"title": "No data"}}

    if not strategy:
        return "Select a strategy.", empty_fig, empty_fig

    # =====================
    # BENCHMARK STRATEGIES
    # =====================
    if strategy != "rl":
        if strategy == "equal_weight":
            weights = EQ_WEIGHTS
            name = "Equal Weight"
        elif strategy == "buy_hold":
            weights = BH_WEIGHTS
            name = "Buy & Hold"
        else:
            return "Unknown strategy.", empty_fig, empty_fig

        alloc_fig = {
            "data": [
                go.Scatter(
                    x=weights.index,
                    y=weights[a],
                    stackgroup="one",
                    name=a
                )
                for a in ASSETS
            ],
            "layout": {"title": f"Allocation — {name}", "yaxis": {"range": [0, 1]}}
        }

        return f"Strategy: {name}", empty_fig, alloc_fig

    # =====================
    # RL STRATEGY
    # =====================
    if not model:
        return "Select an RL model.", empty_fig, empty_fig

    try:
        info = requests.get(
            f"{BACKEND_URL}/model-info",
            params={"model": model},
            timeout=5
        ).json()

        metrics = requests.get(
            f"{BACKEND_URL}/model-metrics",
            params={"model": model, "points": 80},
            timeout=5
        ).json()

        pred = requests.get(
            f"{BACKEND_URL}/predict",
            params={"model": model, "steps": 200},
            timeout=30
        ).json()

    except Exception as e:
        return f"Backend error: {e}", empty_fig, empty_fig

    # -------- metric graph (FIX) --------
    series = metrics.get("series", [])
    metric_fig = {
        "data": [
            go.Scatter(
                x=[p["t"] for p in series],
                y=[p["value"] for p in series],
                mode="lines+markers",
                name="mock_reward"
            )
        ],
        "layout": {
            "title": f"Training Metric — {model}",
            "xaxis": {"title": "Step"},
            "yaxis": {"title": "Value"},
        }
    }

    # -------- allocation graph --------
    weights_list = pred.get("weights", [])
    if weights_list:
        wdf = pd.DataFrame(weights_list)
        wdf = wdf.rename(columns=lambda x: ASSETS[int(x.split("_")[1])])

        alloc_fig = {
            "data": [
                go.Scatter(
                    x=wdf.index,
                    y=wdf[a],
                    stackgroup="one",
                    name=a
                )
                for a in ASSETS
            ],
            "layout": {"title": "RL Allocation Over Time", "yaxis": {"range": [0, 1]}}
        }
    else:
        alloc_fig = empty_fig

    return (
        json.dumps(info, indent=2) + "\n\n" +
        json.dumps(pred.get("metrics", {}), indent=2),
        metric_fig,
        alloc_fig
    )


# =========================
# Run
# =========================
if __name__ == "__main__":
    app.run_server(debug=True)
