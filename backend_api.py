# backend_api.py  -- replace your existing file with this
import math
import json
from pathlib import Path
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
from core_rl_engine.benchmark_runner import run_benchmark


# Attempt to import your inference runner (may be local)
try:
    from core_rl_engine.rl_inference import run_inference
    _HAS_RUN_INFERENCE = True
except Exception:
    # If import fails, keep a flag and return a helpful error at /predict time
    run_inference = None  # type: ignore
    _HAS_RUN_INFERENCE = False

app = FastAPI(title="RL Portfolio Backend - Minimal (fixed)")

# Allow the Dash app origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8050", "http://localhost:8050"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------
# Pydantic models (must be defined before decorators)
# -------------------------
class MetricPoint(BaseModel):
    t: int
    value: float

class ModelMetrics(BaseModel):
    model: str
    metric: str
    series: List[MetricPoint]

class ModelInfo(BaseModel):
    model: Optional[str] = None
    status: str
    message: Optional[str] = None

class ModelList(BaseModel):
    models: List[str]

class PredictResponse(BaseModel):
    model: str
    steps: int
    actions: List[Any]
    weights: List[Dict[str, float]]
    rewards: Optional[List[float]] = None
    cumulative_returns: Optional[List[float]] = None
    metrics: Optional[Dict[str, float]] = None

    class Config:
        extra = "ignore"

# -------------------------
# Config: which folders to scan for models
# -------------------------
MODEL_DIRS = ["trained_models", "checkpoints", "models"]

# -------------------------
# Utility: find model files
# -------------------------
def find_models() -> List[str]:
    found = []
    for d in MODEL_DIRS:
        p = Path(d)
        if p.exists() and p.is_dir():
            for f in sorted(p.iterdir()):
                if f.is_file() and f.suffix.lower() in [".zip", ".pkl", ".pt", ".joblib"]:
                    found.append(f.name)
    return found

# -------------------------
# Routes
# -------------------------
@app.get("/models", response_model=ModelList)
def list_models():
    """Return list of available model artifact filenames."""
    models = find_models()
    return ModelList(models=models)

@app.get("/model-info", response_model=ModelInfo)
def model_info(model: Optional[str] = Query(None, description="Model name")):
    """Return a small info summary for the requested model (where it lives)."""
    if not model:
        return ModelInfo(model=None, status="no_model", message="No model query parameter provided.")
    # locate model file among supported directories
    for d in MODEL_DIRS:
        p = Path(d) / model
        if p.exists():
            return ModelInfo(model=model, status="ok", message=f"Model `{model}` is available on disk at {str(p.resolve())}.")
    return ModelInfo(model=model, status="not_found", message=f"Model `{model}` not found in {MODEL_DIRS}.")

@app.get("/model-metrics", response_model=ModelMetrics)
def model_metrics(model: Optional[str] = Query(None, description="Model name"), points: int = 50):
    """Return a mocked deterministic metric time series for visualization/testing."""
    if not model:
        raise HTTPException(status_code=400, detail="model required")

    pts = max(5, min(500, int(points)))
    seed = sum(ord(c) for c in (model or "")) % 10

    series = []
    for i in range(pts):
        trend = 0.02 * i
        noise = math.sin((i + seed) * 0.2) * 0.5
        value = 10.0 + trend + noise
        series.append(MetricPoint(t=i, value=round(value, 6)))
    return ModelMetrics(model=model, metric="mock_reward", series=series)

@app.get("/predict", response_model=PredictResponse)
def predict(model: Optional[str] = Query(None, description="Model filename"), steps: int = 200):
    """
    Run inference using the saved model artifact and return a structured response.
    This calls core_rl_engine.rl_inference.run_inference(model_path, steps=...).
    If run_inference is not importable, returns a helpful 500 error message.
    """
    if not model:
        raise HTTPException(status_code=400, detail="model query parameter required")

    # find model path
    model_path = None
    for d in MODEL_DIRS:
        p = Path(d) / model
        if p.exists():
            model_path = p.resolve()
            break

    if model_path is None:
        raise HTTPException(status_code=404, detail=f"Model `{model}` not found in {MODEL_DIRS}.")

    # Ensure steps sane
    try:
        steps = int(steps)
    except Exception:
        steps = 200
    steps = max(1, min(10000, steps))

    # If we don't have the inference function, return 500 with explanatory text
    if not _HAS_RUN_INFERENCE:
        raise HTTPException(status_code=500, detail=(
            "Inference runner unavailable: cannot import core_rl_engine.rl_inference.run_inference. "
            "Make sure core_rl_engine/rl_inference.py exists and exposes run_inference(model_path, steps=...)."
        ))

    # Run inference (user's function). Wrap to catch errors and return 500 with message.
    try:
        # run_inference must return a dict matching PredictResponse fields (or close)
        result = run_inference(str(model_path), steps=steps)
        if not isinstance(result, dict):
            raise RuntimeError("run_inference did not return a dict")

        # Minimal normalization of result for response model
        resp = {
            "model": model,
            "steps": steps,
            "actions": result.get("actions", []),
            "weights": result.get("weights", []),
            "rewards": result.get("rewards"),
            "cumulative_returns": result.get("cumulative_returns"),
            "metrics": result.get("metrics"),
        }
        return PredictResponse(**resp)
    except HTTPException:
        raise
    except Exception as e:
        # include the exception text to help debugging (stack trace will appear in server logs)
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")
    
@app.get("/benchmark")
def benchmark(
    strategy: str = Query(..., description="equal_weight | buy_and_hold")
):
    """
    Run a benchmark strategy on historical ETF prices.
    """
    # --- load price data ---
    data_path = Path("data/clean_etf_prices.csv")
    if not data_path.exists():
        raise HTTPException(status_code=500, detail="clean_etf_prices.csv not found")

    prices = pd.read_csv(data_path, parse_dates=["Date"])
    prices.set_index("Date", inplace=True)

    # --- run benchmark ---
    try:
        result = run_benchmark(
            prices=prices,
            strategy=strategy
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Benchmark failed: {e}")
   

# -------------------------
# Quick health root
# -------------------------
@app.get("/")
def root():
    return {"status": "ok", "message": "RL portfolio backend running."}
