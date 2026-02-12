# test_backtest_adapter.py
from core_rl_engine import api_adapter
import json, pandas as pd, os

model_name = "ppo_portfolio_v1.zip"   # replace if your model filename is different
print("Testing api_adapter.load_model/run_backtest for model:", model_name)

# Try to load model
m = api_adapter.load_model(model_name, use_cache=False)
print("Loaded model descriptor/type:", type(m), getattr(m, "name", m))

# Run a short backtest
res = api_adapter.run_backtest(m, "2020-01-01", "2020-12-31", capital=100000.0, use_cache=False)
print("Result keys:", list(res.keys()))
print("Sample returns (first 3):", res.get("returns", [])[:3])
print("Sample actions (first 3):", res.get("actions", [])[:3])
print("Metrics:", res.get("metrics", {}))
# Print count rows
print("returns rows:", len(res.get("returns", [])))
