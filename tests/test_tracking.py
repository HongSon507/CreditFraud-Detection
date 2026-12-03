"""Tests for MLflow tracking (src.tracking via src.train.run_training)."""

from __future__ import annotations

from pathlib import Path

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from src.tracking import REGISTERED_MODEL_NAME, _flatten_metrics, resolve_tracking_uri
from src.train import run_training


@pytest.fixture
def tracked_run(full_processed_dir: Path, tmp_path: Path) -> dict:
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    report = run_training(
        full_processed_dir,
        tmp_path / "models",
        threshold=0.5,
        tracking_uri=uri,
        experiment_name="test-exp",
        artifact_location=(tmp_path / "mlruns").as_uri(),
    )
    yield report
    mlflow.set_tracking_uri(None)


def test_parent_run_logs_data_params(tracked_run: dict):
    client = MlflowClient(tracked_run["mlflow"]["tracking_uri"])

    parent = client.get_run(tracked_run["mlflow"]["parent_run_id"])

    assert parent.data.params["num_features"] == "29"
    assert parent.data.params["rows_train"] == "600"
    assert parent.data.params["threshold"] == "0.5"
    artifacts = {a.path for a in client.list_artifacts(parent.info.run_id)}
    assert {"metrics.json", "metadata.json"} <= artifacts


def test_child_runs_log_params_metrics_and_curves(tracked_run: dict):
    client = MlflowClient(tracked_run["mlflow"]["tracking_uri"])
    runs = tracked_run["mlflow"]["runs"]

    lgb_run = client.get_run(runs["lightgbm"]["run_id"])
    logistic_run = client.get_run(runs["logistic_regression"]["run_id"])
    parent = client.get_run(tracked_run["mlflow"]["parent_run_id"])

    for run in (lgb_run, logistic_run):
        assert run.info.experiment_id == parent.info.experiment_id
        assert run.data.tags["mlflow.parentRunId"] == parent.info.run_id

    assert lgb_run.data.params["learning_rate"] == "0.05"
    assert logistic_run.data.params["solver"] == "lbfgs"
    assert lgb_run.data.params["decision_threshold"] == "0.5"
    for run in (lgb_run, logistic_run):
        assert {"test_roc_auc", "valid_pr_auc", "test_fn", "test_tp"} <= set(run.data.metrics)
    curve = client.get_metric_history(lgb_run.info.run_id, "curve_valid_binary_logloss")
    assert len(curve) > 1 and curve[0].step == 1


def test_lightgbm_pipeline_is_registered_and_takes_raw_input(tracked_run: dict, raw_test_rows):
    mlflow.set_tracking_uri(tracked_run["mlflow"]["tracking_uri"])
    version = tracked_run["mlflow"]["runs"]["lightgbm"]["registered_version"]

    model = mlflow.sklearn.load_model(f"models:/{REGISTERED_MODEL_NAME}/{version}")

    proba = model.predict_proba(raw_test_rows.drop(columns="Class"))[:, 1]
    accuracy = ((proba >= 0.5) == raw_test_rows["Class"]).mean()
    assert accuracy > 0.8


def test_no_tracking_when_uri_is_none(full_processed_dir: Path, tmp_path: Path):
    report = run_training(full_processed_dir, tmp_path / "models")

    assert "mlflow" not in report
    assert (tmp_path / "models" / "fraud_pipeline.pkl").exists()


def test_flatten_metrics_expands_confusion_matrix():
    flat = _flatten_metrics(
        {"test": {"threshold": 0.5, "f1": 0.9, "confusion_matrix": {"tn": 1, "fp": 2}}}
    )

    assert flat == {"test_f1": 0.9, "test_tn": 1.0, "test_fp": 2.0}


def test_resolve_tracking_uri_precedence(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert resolve_tracking_uri() == "sqlite:///mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///env.db")
    assert resolve_tracking_uri() == "sqlite:///env.db"
    assert resolve_tracking_uri("sqlite:///cli.db") == "sqlite:///cli.db"
