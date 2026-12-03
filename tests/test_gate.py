"""Unit tests for the Continuous Training model quality gate (src.gate)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.gate import evaluate_gate, main


def _make_metrics_dir(
    tmp_path: Path,
    *,
    lgbm_test: dict[str, float] | None = None,
    lr_test: dict[str, float] | None = None,
    create_onnx: bool = True,
) -> Path:
    model_dir = tmp_path / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    if create_onnx:
        (model_dir / "fraud_pipeline.onnx").write_bytes(b"fake-onnx-bytes")

    default_lgbm = {
        "roc_auc": 0.9999,
        "pr_auc": 0.9999,
        "precision": 0.9994,
        "recall": 1.0000,
        "f1": 0.9997,
    }
    default_lr = {
        "roc_auc": 0.9938,
        "pr_auc": 0.9949,
        "precision": 0.9783,
        "recall": 0.9515,
        "f1": 0.9647,
    }
    report: dict[str, Any] = {
        "metrics": {
            "logistic_regression": {"test": {**default_lr, **(lr_test or {})}},
            "lightgbm": {"test": {**default_lgbm, **(lgbm_test or {})}},
        },
        "serving": {
            "model_name": "lightgbm",
            "format": "onnx",
            "pipeline_file": "fraud_pipeline.onnx",
        },
    }
    metrics_path = model_dir / "metrics.json"
    metrics_path.write_text(json.dumps(report), encoding="utf-8")
    return metrics_path


def test_gate_passes_healthy_model(tmp_path: Path):
    metrics_path = _make_metrics_dir(tmp_path)
    passed, checks = evaluate_gate(metrics_path, params_file=None)
    assert passed is True
    assert all(c.passed for c in checks)


def test_gate_fails_when_onnx_missing(tmp_path: Path):
    metrics_path = _make_metrics_dir(tmp_path, create_onnx=False)
    passed, checks = evaluate_gate(metrics_path, params_file=None)
    assert passed is False
    failed = [c.name for c in checks if not c.passed]
    assert failed == ["serving_artifact"]


def test_gate_fails_below_minimum_recall(tmp_path: Path):
    metrics_path = _make_metrics_dir(tmp_path, lgbm_test={"recall": 0.85, "f1": 0.97})
    passed, checks = evaluate_gate(metrics_path, params_file=None)
    assert passed is False
    failed = {c.name for c in checks if not c.passed}
    assert "min_recall" in failed


def test_gate_fails_when_worse_than_logistic_baseline(tmp_path: Path):
    metrics_path = _make_metrics_dir(
        tmp_path,
        lgbm_test={"pr_auc": 0.985, "f1": 0.960},
        lr_test={"pr_auc": 0.995, "f1": 0.970},
    )
    passed, checks = evaluate_gate(metrics_path, params_file=None)
    assert passed is False
    failed = {c.name for c in checks if not c.passed}
    assert "beat_baseline_pr_auc" in failed
    assert "beat_baseline_f1" in failed


def test_gate_non_regression_against_previous_model(tmp_path: Path):
    prev_dir = tmp_path / "prev"
    prev_metrics = _make_metrics_dir(prev_dir, lgbm_test={"pr_auc": 0.999, "recall": 0.995, "f1": 0.997})

    # Small dip within max_regression (0.005) -> passes
    ok_dir = tmp_path / "ok"
    ok_metrics = _make_metrics_dir(ok_dir, lgbm_test={"pr_auc": 0.997, "recall": 0.992, "f1": 0.995})
    passed_ok, _ = evaluate_gate(ok_metrics, baseline_metrics_path=prev_metrics, params_file=None)
    assert passed_ok is True

    # Large drop exceeding max_regression -> fails
    bad_dir = tmp_path / "bad"
    bad_metrics = _make_metrics_dir(bad_dir, lgbm_test={"pr_auc": 0.990, "recall": 0.980, "f1": 0.985})
    passed_bad, checks_bad = evaluate_gate(bad_metrics, baseline_metrics_path=prev_metrics, params_file=None)
    assert passed_bad is False
    failed = {c.name for c in checks_bad if not c.passed}
    assert "non_regression_recall" in failed


def test_cli_exit_codes(tmp_path: Path):
    metrics_path = _make_metrics_dir(tmp_path)
    assert main(["--metrics", str(metrics_path)]) == 0
    assert main(["--metrics", str(tmp_path / "missing.json")]) == 1
