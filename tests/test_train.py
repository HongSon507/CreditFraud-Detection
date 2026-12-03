"""Tests for src.train using small synthetic data."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.train import (
    compute_metrics,
    find_best_threshold,
    format_confusion_matrices,
    load_metadata,
    load_train_params,
    run_training,
)

FEATURES = [f"V{i}" for i in range(1, 6)] + ["Amount"]
TARGET = "Class"


def _make_split(n_rows: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n_rows)
    X = rng.normal(size=(n_rows, len(FEATURES))) + y[:, None] * 1.5
    return pd.DataFrame(X, columns=FEATURES).assign(**{TARGET: y})


@pytest.fixture
def processed_dir(tmp_path: Path) -> Path:
    for i, (name, n) in enumerate([("train", 400), ("valid", 100), ("test", 100)]):
        _make_split(n, seed=i).to_csv(tmp_path / f"{name}.csv", index=False)
    metadata = {"feature_columns": FEATURES, "target_column": TARGET}
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return tmp_path


def test_run_training_saves_models_and_metrics(processed_dir: Path, tmp_path: Path):
    output_dir = tmp_path / "models"

    report = run_training(processed_dir, output_dir)

    assert set(report["metrics"]) == {"logistic_regression", "lightgbm"}
    for by_split in report["metrics"].values():
        assert set(by_split) == {"valid", "test"}
        assert by_split["test"]["roc_auc"] > 0.8
    assert (output_dir / "metrics.json").exists()
    assert (output_dir / "logistic_regression.pkl").exists()
    lgb_path = output_dir / "lightgbm.pkl"
    assert lgb_path.exists()
    onnx_path = output_dir / "fraud_pipeline.onnx"
    assert onnx_path.exists()
    with lgb_path.open("rb") as f:
        model = pickle.load(f)
    X_test = pd.read_csv(processed_dir / "test.csv")[FEATURES]
    pkl_probs = model.predict_proba(X_test)
    assert pkl_probs.shape == (len(X_test), 2)

    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    proba_name = sess.get_outputs()[1].name
    onnx_probs = sess.run([proba_name], {input_name: X_test.to_numpy(dtype=np.float32)})[0]
    assert np.allclose(onnx_probs, pkl_probs, atol=1e-4)


def test_format_confusion_matrices_shows_all_cells():
    cm = {"tn": 1200, "fp": 3, "fn": 7, "tp": 990}
    report = {"metrics": {"lightgbm": {"test": {"threshold": 0.5, "confusion_matrix": cm}}}}

    text = format_confusion_matrices(report)

    assert "lightgbm | test" in text
    for value in ("1,200", "3", "7", "990"):
        assert value in text
    assert "Missed fraud (FN): 7/997" in text


def test_compute_metrics_perfect_predictions():
    y_true = pd.Series([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])

    metrics = compute_metrics(y_true, scores)

    assert metrics["roc_auc"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}


def test_missing_metadata_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_metadata(tmp_path)


def test_missing_feature_column_raises(processed_dir: Path, tmp_path: Path):
    pd.read_csv(processed_dir / "valid.csv").drop(columns=["V1"]).to_csv(
        processed_dir / "valid.csv", index=False
    )
    with pytest.raises(ValueError, match="missing columns"):
        run_training(processed_dir, tmp_path / "models")


def test_invalid_threshold_raises(processed_dir: Path, tmp_path: Path):
    with pytest.raises(ValueError, match="threshold"):
        run_training(processed_dir, tmp_path / "models", threshold=1.5)


def test_run_training_reads_params_yaml(processed_dir: Path, tmp_path: Path):
    params_path = tmp_path / "params.yaml"
    params_path.write_text(
        "\n".join(
            [
                "train:",
                "  threshold: 0.65",
                "  seed: 123",
                "  early_stopping_rounds: 15",
                "  lightgbm:",
                "    n_estimators: 20",
                "    learning_rate: 0.1",
                "    num_leaves: 15",
            ]
        ),
        encoding="utf-8",
    )

    report = run_training(processed_dir, tmp_path / "models", params_file=params_path)

    assert report["seed"] == 123
    assert report["serving"]["threshold"] == 0.65
    lgbm_params = report["params"]["lightgbm"]
    assert lgbm_params["learning_rate"] == 0.1
    assert lgbm_params["num_leaves"] == 15
    assert lgbm_params["n_estimators"] == 20
    assert lgbm_params["early_stopping_rounds"] == 15


def test_find_best_threshold_returns_max_f1_threshold():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.6, 0.5, 0.7, 0.9])

    threshold = find_best_threshold(y_true, scores)

    # Predicting score >= 0.5 gives P=0.75, R=1.0 -> F1=0.857, the best split.
    assert threshold == pytest.approx(0.5)


def test_find_best_threshold_is_clipped_and_safe_without_positives():
    no_positives = find_best_threshold(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]))
    assert 0.01 <= no_positives <= 0.99
    perfect = find_best_threshold(np.array([0, 1]), np.array([0.0, 1.0]))
    assert 0.01 <= perfect <= 0.99


def test_run_training_auto_threshold_is_per_model(processed_dir: Path, tmp_path: Path):
    report = run_training(processed_dir, tmp_path / "models", threshold="auto")

    thresholds = {
        name: by_split["valid"]["threshold"] for name, by_split in report["metrics"].items()
    }
    assert all(0.0 < t < 1.0 for t in thresholds.values())
    for name, by_split in report["metrics"].items():
        assert by_split["test"]["threshold"] == thresholds[name]
    assert report["serving"]["threshold"] == thresholds["lightgbm"]
    assert report["serving"]["threshold_strategy"] == "max_f1_valid"


def test_run_training_fixed_threshold_strategy(processed_dir: Path, tmp_path: Path):
    report = run_training(processed_dir, tmp_path / "models", threshold=0.3)

    assert report["serving"]["threshold"] == 0.3
    assert report["serving"]["threshold_strategy"] == "fixed"
    assert report["metrics"]["logistic_regression"]["test"]["threshold"] == 0.3


def test_invalid_threshold_string_raises(processed_dir: Path, tmp_path: Path):
    with pytest.raises(ValueError, match="threshold"):
        run_training(processed_dir, tmp_path / "models", threshold="best")


def test_explicit_missing_params_file_raises(processed_dir: Path, tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        run_training(processed_dir, tmp_path / "models", params_file=tmp_path / "missing.yaml")


def test_unknown_train_key_is_rejected(tmp_path: Path):
    params_path = tmp_path / "params.yaml"
    params_path.write_text("train:\n  early_stoping_rounds: 10\n", encoding="utf-8")

    with pytest.raises(ValueError, match="early_stoping_rounds"):
        load_train_params(params_path)
