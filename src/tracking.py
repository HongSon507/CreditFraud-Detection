"""Local experiment tracking with MLflow.

One training call creates a parent run (data + run config) with one nested run
per model (hyper-parameters, valid/test metrics, confusion matrix, LightGBM
learning curves and the serving pipeline). The LightGBM serving pipeline is
registered in the MLflow Model Registry.

Default backend is a local SQLite file (``sqlite:///mlflow.db``) with artifacts
in ``./mlruns``. Override with ``--tracking-uri`` or ``MLFLOW_TRACKING_URI``.

View runs:
    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
from mlflow.entities import Metric
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
DEFAULT_EXPERIMENT_NAME = "credit-fraud-detection"
REGISTERED_MODEL_NAME = "credit-fraud-lightgbm"
SERVING_MODEL_NAME = "lightgbm"
CURVE_BATCH_SIZE = 1000  # MLflow log_batch accepts at most 1000 metrics per call
# MLflow 3 saves sklearn models with skops, which refuses types it does not
# know. These are the LightGBM internals inside our own trained pipeline.
SKOPS_TRUSTED_TYPES = [
    "collections.OrderedDict",
    "lightgbm.basic.Booster",
    "lightgbm.sklearn.LGBMClassifier",
]
INPUT_EXAMPLE_ROWS = 5


def resolve_tracking_uri(cli_value: str | None = None) -> str:
    """CLI value > MLFLOW_TRACKING_URI env var > local SQLite default."""
    return cli_value or os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI


def _get_or_create_experiment(name: str, artifact_location: str | None) -> str:
    experiment = mlflow.get_experiment_by_name(name)
    if experiment is not None:
        return experiment.experiment_id
    return mlflow.create_experiment(name, artifact_location=artifact_location)


def _flatten_metrics(by_split: dict[str, dict[str, Any]]) -> dict[str, float]:
    """{"test": {"roc_auc": .., "confusion_matrix": {"tn": ..}}} -> {"test_roc_auc": .., "test_tn": ..}."""
    flat: dict[str, float] = {}
    for split, metrics in by_split.items():
        for key, value in metrics.items():
            if key == "confusion_matrix":
                flat.update({f"{split}_{cell}": float(n) for cell, n in value.items()})
            elif key != "threshold":
                flat[f"{split}_{key}"] = float(value)
    return flat


def _log_learning_curves(run_id: str, evals_result: dict[str, dict[str, list[float]]]) -> None:
    """Log per-iteration curves as step metrics, e.g. curve_valid_binary_logloss at step i."""
    timestamp = int(time.time() * 1000)
    metrics = [
        Metric(key=f"curve_{split}_{name}", value=float(v), timestamp=timestamp, step=step)
        for split, by_metric in evals_result.items()
        for name, values in by_metric.items()
        for step, v in enumerate(values, start=1)
    ]
    client = MlflowClient()
    for start in range(0, len(metrics), CURVE_BATCH_SIZE):
        client.log_batch(run_id, metrics=metrics[start : start + CURVE_BATCH_SIZE])


def _log_model_run(
    experiment_id: str,
    name: str,
    params: dict[str, Any],
    metrics_by_split: dict[str, dict[str, Any]],
    pipeline: Any,
    X_example: pd.DataFrame,
) -> dict[str, Any]:
    # experiment_id is required: without it MLflow puts nested runs in "Default".
    with mlflow.start_run(experiment_id=experiment_id, run_name=name, nested=True) as run:
        mlflow.set_tag("model_type", name)
        mlflow.log_params(params)
        mlflow.log_metrics(_flatten_metrics(metrics_by_split))

        estimator = pipeline[-1] if hasattr(pipeline, "steps") else pipeline
        evals_result = getattr(estimator, "evals_result_", None)
        if evals_result:
            _log_learning_curves(run.info.run_id, evals_result)

        signature = infer_signature(X_example, pipeline.predict_proba(X_example)[:, 1])
        is_serving = name == SERVING_MODEL_NAME
        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            signature=signature,
            input_example=X_example,
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
            registered_model_name=REGISTERED_MODEL_NAME if is_serving else None,
        )
        return {
            "run_id": run.info.run_id,
            "model_uri": model_info.model_uri,
            "registered_version": getattr(model_info, "registered_model_version", None),
        }


def log_training_run(
    report: dict[str, Any],
    pipelines: dict[str, Any],
    X_example_raw: pd.DataFrame,
    data_params: dict[str, Any],
    artifact_paths: list[Path],
    tracking_uri: str,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    artifact_location: str | None = None,
) -> dict[str, Any]:
    """Log one training session (parent run + nested run per model) to MLflow."""
    mlflow.set_tracking_uri(tracking_uri)
    experiment_id = _get_or_create_experiment(experiment_name, artifact_location)
    X_example = X_example_raw.head(INPUT_EXAMPLE_ROWS)

    with mlflow.start_run(experiment_id=experiment_id, run_name="training") as parent:
        mlflow.log_params(data_params)
        for path in artifact_paths:
            if path.exists():
                mlflow.log_artifact(str(path))

        child_runs = {
            name: _log_model_run(
                experiment_id,
                name,
                report["params"][name],
                report["metrics"][name],
                pipelines[name],
                X_example,
            )
            for name in pipelines
        }

    logger.info("Đã log MLflow run %s vào %s", parent.info.run_id, tracking_uri)
    return {
        "tracking_uri": tracking_uri,
        "experiment_name": experiment_name,
        "parent_run_id": parent.info.run_id,
        "runs": child_runs,
        "registered_model": REGISTERED_MODEL_NAME,
    }
