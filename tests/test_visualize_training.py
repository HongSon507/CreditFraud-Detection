"""Tests for tests/visualize_training.py using small synthetic data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.train import run_training
from tests.visualize_training import (
    LOSS_KEY,
    METRIC_KEY,
    diagnose_overfitting,
    load_confusion_matrices,
    load_lightgbm_curves,
    run_visualization,
    train_logistic_sgd_curves,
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
    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    for i, (name, n) in enumerate([("train", 400), ("valid", 100), ("test", 100)]):
        _make_split(n, seed=i).to_csv(data_dir / f"{name}.csv", index=False)
    metadata = {"feature_columns": FEATURES, "target_column": TARGET}
    (data_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return data_dir


def _curves(train_loss: list[float], test_loss: list[float]) -> dict:
    return {
        "train": {LOSS_KEY: train_loss, METRIC_KEY: [0.9] * len(train_loss)},
        "test": {LOSS_KEY: test_loss, METRIC_KEY: [0.9] * len(test_loss)},
    }


def test_run_visualization_writes_figure_and_summary(processed_dir: Path, tmp_path: Path):
    models_dir = tmp_path / "models"
    run_training(processed_dir, models_dir)
    output = tmp_path / "figures" / "curves.png"

    result = run_visualization(processed_dir, models_dir, output, epochs=3)

    assert output.exists() and output.stat().st_size > 0
    assert Path(result["confusion_matrix_figure"]).exists()
    summary = json.loads(Path(result["summary"]).read_text(encoding="utf-8"))
    assert set(summary["overfit_reports"]) == {"logistic_regression_sgd", "lightgbm"}
    assert summary["overfit_reports"]["logistic_regression_sgd"]["total_epochs"] == 3


def test_lightgbm_curves_have_train_and_test(processed_dir: Path, tmp_path: Path):
    models_dir = tmp_path / "models"
    run_training(processed_dir, models_dir)
    train = pd.read_csv(processed_dir / "train.csv")
    test = pd.read_csv(processed_dir / "test.csv")

    curves = load_lightgbm_curves(
        models_dir / "lightgbm.pkl",
        train[FEATURES],
        train[TARGET],
        test[FEATURES],
        test[TARGET],
    )

    assert len(curves["train"][LOSS_KEY]) == len(curves["test"][LOSS_KEY]) > 0


def test_sgd_curves_length_matches_epochs(processed_dir: Path):
    train = pd.read_csv(processed_dir / "train.csv")
    test = pd.read_csv(processed_dir / "test.csv")

    curves = train_logistic_sgd_curves(
        train[FEATURES], train[TARGET], test[FEATURES], test[TARGET], epochs=4
    )

    assert len(curves["train"][LOSS_KEY]) == 4
    assert len(curves["test"][METRIC_KEY]) == 4


def test_diagnose_detects_rising_valid_loss():
    report = diagnose_overfitting(_curves([0.5, 0.3, 0.1, 0.05], [0.5, 0.35, 0.4, 0.5]))

    assert report.is_overfitting
    assert report.best_epoch == 2


def test_diagnose_healthy_curves():
    report = diagnose_overfitting(_curves([0.5, 0.3, 0.2], [0.52, 0.31, 0.21]))

    assert not report.is_overfitting
    assert report.best_epoch == 3


def test_diagnose_ignores_tiny_absolute_gap():
    report = diagnose_overfitting(_curves([0.1, 0.01, 0.0004], [0.1, 0.01, 0.0016]))

    assert not report.is_overfitting
    assert "No overfitting" in report.verdict


def test_diagnose_flags_large_gap():
    report = diagnose_overfitting(_curves([0.3, 0.1, 0.05], [0.4, 0.3, 0.25]))

    assert not report.is_overfitting
    assert "Large train/test gap" in report.verdict


def test_confusion_matrices_match_metrics(processed_dir: Path, tmp_path: Path):
    models_dir = tmp_path / "models"
    report = run_training(processed_dir, models_dir)

    matrices = load_confusion_matrices(models_dir / "metrics.json")

    cm = report["metrics"]["lightgbm"]["test"]["confusion_matrix"]
    assert matrices["lightgbm"].tolist() == [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    assert matrices["lightgbm"].sum() == 100


def test_missing_model_raises(processed_dir: Path, tmp_path: Path):
    train = pd.read_csv(processed_dir / "train.csv")
    with pytest.raises(FileNotFoundError):
        load_lightgbm_curves(
            tmp_path / "lightgbm.pkl",
            train[FEATURES],
            train[TARGET],
            train[FEATURES],
            train[TARGET],
        )


def test_invalid_epochs_raises(processed_dir: Path):
    train = pd.read_csv(processed_dir / "train.csv")
    with pytest.raises(ValueError, match="epochs"):
        train_logistic_sgd_curves(
            train[FEATURES], train[TARGET], train[FEATURES], train[TARGET], epochs=0
        )
