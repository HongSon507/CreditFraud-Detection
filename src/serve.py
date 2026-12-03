"""FastAPI serving API for the credit card fraud model (ONNX Runtime).

Loads ``models/fraud_pipeline.onnx`` (scaler + LightGBM, exported by
``python -m src.train``) and ``models/metrics.json`` (threshold, feature order,
test metrics). Requests carry raw, unscaled features: V1..V28 and Amount.

Run locally:
    uvicorn src.serve:app --host 0.0.0.0 --port 8000
    # docs: http://localhost:8000/docs

Environment:
    MODEL_DIR            directory holding fraud_pipeline.onnx and metrics.json (default: models)
    PREDICTION_LOG_PATH  optional JSONL file; one line per scored transaction (drift input)

Prometheus metrics are exposed at GET /metrics.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Awaitable, Callable

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field, create_model

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = Path("models")
MAX_BATCH_SIZE = 1000
FEATURE_COLUMNS = [f"V{i}" for i in range(1, 29)] + ["Amount"]
METRICS_PATH = "/metrics"
UNMATCHED_ROUTE = "unmatched"
PROBABILITY_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


# V1..V28 are anonymised PCA components (any finite float); Amount must be >= 0.
Transaction = create_model(
    "Transaction",
    __base__=_StrictModel,
    **{f"V{i}": (float, Field(..., description=f"PCA component V{i}")) for i in range(1, 29)},
    Amount=(float, Field(..., ge=0, description="Transaction amount (unscaled)")),
)


class BatchRequest(_StrictModel):
    transactions: list[Transaction] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)  # type: ignore[valid-type]


class Prediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold: float


class BatchResponse(BaseModel):
    count: int
    predictions: list[Prediction]


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LoadedModel:
    session: ort.InferenceSession
    input_name: str
    proba_output_name: str
    threshold: float
    feature_columns: list[str]
    model_name: str
    trained_at_utc: str
    test_metrics: dict[str, Any]


def load_model(model_dir: Path) -> LoadedModel:
    """Load the ONNX serving pipeline and its config; fail fast on any mismatch."""
    metrics_path = model_dir / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"{metrics_path} not found. Run: python -m src.train")
    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    serving = report.get("serving")
    if not serving:
        raise ValueError("metrics.json is missing the 'serving' section. Retrain with the latest src.train.")
    if list(serving["feature_columns"]) != FEATURE_COLUMNS:
        raise ValueError(
            f"Model feature columns {serving['feature_columns']} "
            f"do not match the API schema {FEATURE_COLUMNS}"
        )
    pipeline_path = model_dir / serving["pipeline_file"]
    if not pipeline_path.exists():
        raise FileNotFoundError(f"{pipeline_path} not found. Run: python -m src.train")
    session = ort.InferenceSession(str(pipeline_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    outputs = session.get_outputs()
    proba_output_name = outputs[1].name if len(outputs) > 1 else outputs[0].name
    return LoadedModel(
        session=session,
        input_name=input_name,
        proba_output_name=proba_output_name,
        threshold=float(serving["threshold"]),
        feature_columns=list(serving["feature_columns"]),
        model_name=serving["model_name"],
        trained_at_utc=report.get("created_at_utc", "unknown"),
        test_metrics=report["metrics"][serving["model_name"]].get("test", {}),
    )


def predict(model: LoadedModel, transactions: list[BaseModel]) -> list[Prediction]:
    rows = [[getattr(t, col) for col in model.feature_columns] for t in transactions]
    features = np.asarray(rows, dtype=np.float32)
    raw_probs = model.session.run([model.proba_output_name], {model.input_name: features})[0]
    if isinstance(raw_probs, np.ndarray) and raw_probs.ndim == 2:
        probabilities = raw_probs[:, 1]
    else:
        probabilities = [row[1] for row in raw_probs]
    return [
        Prediction(
            fraud_probability=float(p),
            is_fraud=bool(p >= model.threshold),
            threshold=model.threshold,
        )
        for p in probabilities
    ]


# --------------------------------------------------------------------------- #
# Monitoring: Prometheus metrics and optional prediction log (input for drift reports)
# --------------------------------------------------------------------------- #
METRICS_REGISTRY = CollectorRegistry()
HTTP_REQUESTS = Counter(
    "fraud_api_http_requests_total",
    "HTTP requests by method, route template and status code.",
    ["method", "route", "status"],
    registry=METRICS_REGISTRY,
)
HTTP_LATENCY = Histogram(
    "fraud_api_http_request_duration_seconds",
    "HTTP request latency in seconds.",
    ["method", "route", "status"],
    registry=METRICS_REGISTRY,
)
PREDICTIONS = Counter(
    "fraud_api_predictions_total",
    "Predictions served, by predicted class (fraud / legitimate).",
    ["predicted_class"],
    registry=METRICS_REGISTRY,
)
FRAUD_PROBABILITY = Histogram(
    "fraud_api_fraud_probability",
    "Distribution of predicted fraud probabilities.",
    buckets=PROBABILITY_BUCKETS,
    registry=METRICS_REGISTRY,
)
MODEL_LOADED = Gauge(
    "fraud_api_model_loaded", "1 if the model is loaded, else 0.", registry=METRICS_REGISTRY
)
MODEL_INFO = Gauge(
    "fraud_api_model_info",
    "Loaded model metadata (value is always 1 when a model is loaded).",
    ["model_name", "threshold", "created_at"],
    registry=METRICS_REGISTRY,
)

_prediction_log_lock = threading.Lock()


def _set_model_gauges(model: LoadedModel | None) -> None:
    MODEL_INFO.clear()
    MODEL_LOADED.set(0 if model is None else 1)
    if model is not None:
        MODEL_INFO.labels(
            model_name=model.model_name,
            threshold=str(model.threshold),
            created_at=model.trained_at_utc,
        ).set(1)


def _write_prediction_log(
    path: Path, model: LoadedModel, transactions: list[BaseModel], predictions: list[Prediction]
) -> None:
    ts = datetime.now(timezone.utc).isoformat()
    lines = []
    for txn, pred in zip(transactions, predictions):
        record = {"ts": ts, **{col: getattr(txn, col) for col in model.feature_columns}}
        record["fraud_probability"] = pred.fraud_probability
        record["is_fraud"] = pred.is_fraud
        lines.append(json.dumps(record))
    with _prediction_log_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")


def _record_predictions(
    model: LoadedModel, transactions: list[BaseModel], predictions: list[Prediction]
) -> None:
    """Update prediction metrics and append to PREDICTION_LOG_PATH if set; never raises."""
    try:
        for pred in predictions:
            PREDICTIONS.labels(predicted_class="fraud" if pred.is_fraud else "legitimate").inc()
            FRAUD_PROBABILITY.observe(pred.fraud_probability)
        log_path = os.environ.get("PREDICTION_LOG_PATH")
        if log_path:
            _write_prediction_log(Path(log_path), model, transactions, predictions)
    except Exception:
        logger.exception("Failed to record predictions (monitoring only; request unaffected)")


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    model_dir = Path(os.environ.get("MODEL_DIR", DEFAULT_MODEL_DIR))
    try:
        app.state.model = load_model(model_dir)
        logger.info("Loaded ONNX model %s from %s", app.state.model.model_name, model_dir)
    except (FileNotFoundError, ValueError) as exc:
        # Keep the API up so /health can report the problem instead of crash-looping.
        app.state.model = None
        logger.error("Failed to load model: %s", exc)
    _set_model_gauges(app.state.model)
    yield


app = FastAPI(
    title="Credit Card Fraud Detection API",
    version="1.0.0",
    description="Predicts fraud probability for credit card transactions (ONNX Runtime).",
    lifespan=lifespan,
)


@app.middleware("http")
async def metrics_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Count requests and time them, labelled by route template (not the raw path)."""
    if request.url.path == METRICS_PATH:
        return await call_next(request)
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = getattr(request.scope.get("route"), "path", UNMATCHED_ROUTE)
        labels = {"method": request.method, "route": route, "status": str(status)}
        HTTP_REQUESTS.labels(**labels).inc()
        HTTP_LATENCY.labels(**labels).observe(time.perf_counter() - start)


@app.get(METRICS_PATH, include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(METRICS_REGISTRY), media_type=CONTENT_TYPE_LATEST)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
    """422 without echoing the submitted values back.

    The default handler includes the raw input, which fails to serialise for NaN/inf
    and needlessly returns transaction data in error responses.
    """
    detail = [{k: err[k] for k in ("type", "loc", "msg") if k in err} for err in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


def _require_model(request: Request) -> LoadedModel:
    model = getattr(request.app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model not ready. Train it first.")
    return model


def _safe_predict(model: LoadedModel, transactions: list[BaseModel]) -> list[Prediction]:
    try:
        predictions = predict(model, transactions)
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Internal error during prediction.") from None
    _record_predictions(model, transactions, predictions)
    return predictions


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    return {"status": "ok", "model_loaded": getattr(request.app.state, "model", None) is not None}


@app.get("/model-info")
def model_info(request: Request) -> dict[str, Any]:
    model = _require_model(request)
    return {
        "model_name": model.model_name,
        "trained_at_utc": model.trained_at_utc,
        "threshold": model.threshold,
        "feature_columns": model.feature_columns,
        "test_metrics": model.test_metrics,
    }


@app.post("/predict", response_model=Prediction)
def predict_one(transaction: Transaction, request: Request) -> Prediction:  # type: ignore[valid-type]
    return _safe_predict(_require_model(request), [transaction])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest, request: Request) -> BatchResponse:
    predictions = _safe_predict(_require_model(request), batch.transactions)
    return BatchResponse(count=len(predictions), predictions=predictions)
