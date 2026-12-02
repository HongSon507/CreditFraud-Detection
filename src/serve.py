"""FastAPI serving API for the credit card fraud model (ONNX Runtime).

Loads ``models/fraud_pipeline.onnx`` (scaler + LightGBM, exported by
``python -m src.train``) and ``models/metrics.json`` (threshold, feature order,
test metrics). Requests carry raw, unscaled features: V1..V28 and Amount.

Run locally:
    uvicorn src.serve:app --host 0.0.0.0 --port 8000
    # docs: http://localhost:8000/docs

Environment:
    MODEL_DIR   directory holding fraud_pipeline.onnx and metrics.json (default: models)
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, create_model

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = Path("models")
MAX_BATCH_SIZE = 1000
FEATURE_COLUMNS = [f"V{i}" for i in range(1, 29)] + ["Amount"]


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
    Amount=(float, Field(..., ge=0, description="Số tiền giao dịch (chưa chuẩn hóa)")),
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
        raise FileNotFoundError(f"Không tìm thấy {metrics_path}. Hãy chạy: python -m src.train")
    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    serving = report.get("serving")
    if not serving:
        raise ValueError("metrics.json thiếu mục 'serving'. Hãy train lại bằng src.train mới nhất.")
    if list(serving["feature_columns"]) != FEATURE_COLUMNS:
        raise ValueError(
            f"Cột đặc trưng của mô hình {serving['feature_columns']} "
            f"không khớp schema API {FEATURE_COLUMNS}"
        )
    pipeline_path = model_dir / serving["pipeline_file"]
    if not pipeline_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {pipeline_path}. Hãy chạy: python -m src.train")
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
# App
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    model_dir = Path(os.environ.get("MODEL_DIR", DEFAULT_MODEL_DIR))
    try:
        app.state.model = load_model(model_dir)
        logger.info("Đã tải mô hình ONNX %s từ %s", app.state.model.model_name, model_dir)
    except (FileNotFoundError, ValueError) as exc:
        # Keep the API up so /health can report the problem instead of crash-looping.
        app.state.model = None
        logger.error("Không tải được mô hình: %s", exc)
    yield


app = FastAPI(
    title="Credit Card Fraud Detection API",
    version="1.0.0",
    description="Dự đoán xác suất gian lận cho giao dịch thẻ tín dụng (ONNX Runtime).",
    lifespan=lifespan,
)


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
        raise HTTPException(status_code=503, detail="Mô hình chưa sẵn sàng. Hãy train trước.")
    return model


def _safe_predict(model: LoadedModel, transactions: list[BaseModel]) -> list[Prediction]:
    try:
        return predict(model, transactions)
    except Exception:
        logger.exception("Lỗi khi dự đoán")
        raise HTTPException(status_code=500, detail="Lỗi nội bộ khi dự đoán.") from None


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
