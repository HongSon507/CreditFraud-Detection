"""Tests for the Continuous Training model quality gate (src.gate).

They train real (small) models on the synthetic dataset from conftest so the
champion/challenger comparison runs real ONNX pipelines on the same split.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from src.gate import evaluate_gate, main
from src.train import run_training

# A deliberately crippled LightGBM: a single 2-leaf tree ranks transactions poorly.
WEAK_LIGHTGBM = {"n_estimators": 1, "num_leaves": 2, "min_child_samples": 5}


def _train(processed_dir: Path, output_dir: Path, **kwargs: Any) -> Path:
    run_training(processed_dir, output_dir, params_file=None, **kwargs)
    return output_dir / "metrics.json"


@pytest.fixture
def challenger(full_processed_dir: Path, tmp_path: Path) -> Path:
    return _train(full_processed_dir, tmp_path / "challenger")


# The linear baseline separates the synthetic data perfectly, so disable the
# beat-baseline check to exercise the champion/challenger logic.
SYNTHETIC_OVERRIDES = {"beat_baseline": False}


def _gate(metrics: Path, **kwargs: Any):
    overrides = {**SYNTHETIC_OVERRIDES, **kwargs.pop("overrides", {})}
    return evaluate_gate(metrics, params_file=None, overrides=overrides, **kwargs)


def _check(checks: list, name: str):
    return next(c for c in checks if c.name == name)


def test_gate_passes_without_champion(challenger: Path):
    passed, checks = _gate(challenger)

    assert passed is True
    skipped = _check(checks, "champion_comparison")
    assert skipped.passed and "first training run" in skipped.detail


def test_gate_passes_when_champion_equals_challenger(challenger: Path, tmp_path: Path):
    champion_dir = tmp_path / "champion"
    shutil.copytree(challenger.parent, champion_dir)

    passed, checks = _gate(challenger, champion_dir=champion_dir)

    assert passed is True
    assert _check(checks, "champion_pr_auc").passed
    assert _check(checks, "champion_f1").passed


def test_gate_fails_when_challenger_is_worse_than_champion(
    challenger: Path, full_processed_dir: Path, tmp_path: Path
):
    weak = _train(
        full_processed_dir, tmp_path / "weak", lightgbm_params=WEAK_LIGHTGBM
    )

    passed, checks = _gate(weak, champion_dir=challenger.parent)

    assert passed is False
    failed = {c.name for c in checks if not c.passed}
    assert "champion_pr_auc" in failed


def test_gate_skips_champion_with_different_schema(challenger: Path, tmp_path: Path):
    champion_dir = tmp_path / "champion"
    shutil.copytree(challenger.parent, champion_dir)
    champ_metrics = champion_dir / "metrics.json"
    report = json.loads(champ_metrics.read_text(encoding="utf-8"))
    report["serving"]["feature_columns"] = report["serving"]["feature_columns"][:-1]
    champ_metrics.write_text(json.dumps(report), encoding="utf-8")

    passed, checks = _gate(challenger, champion_dir=champion_dir)

    assert passed is True
    skipped = _check(checks, "champion_comparison")
    assert "schema change" in skipped.detail


def test_gate_skips_incomplete_champion_dir(challenger: Path, tmp_path: Path):
    champion_dir = tmp_path / "champion"
    champion_dir.mkdir()

    passed, checks = _gate(challenger, champion_dir=champion_dir)

    assert passed is True
    assert "missing metrics.json" in _check(checks, "champion_comparison").detail


def test_gate_passes_pr_auc_skill_on_balanced_data(challenger: Path):
    passed, checks = _gate(challenger)

    assert passed is True
    assert "skill" in _check(checks, "min_pr_auc_skill").detail


def test_gate_fails_pr_auc_skill_floor(challenger: Path):
    passed, checks = _gate(challenger, overrides={"min_pr_auc_skill": 0.99999})

    assert passed is False
    assert {c.name for c in checks if not c.passed} == {"min_pr_auc_skill"}


def test_gate_fails_pr_auc_skill_for_weak_model(full_processed_dir: Path, tmp_path: Path):
    weak = _train(full_processed_dir, tmp_path / "weak", lightgbm_params=WEAK_LIGHTGBM)

    _, checks = _gate(weak, overrides={"min_pr_auc_skill": 0.9999})

    assert not _check(checks, "min_pr_auc_skill").passed


def test_gate_fails_when_onnx_missing(challenger: Path):
    (challenger.parent / "fraud_pipeline.onnx").unlink()

    passed, checks = _gate(challenger)

    assert passed is False
    assert "serving_artifact" in {c.name for c in checks if not c.passed}


def test_gate_fails_below_minimum_recall(challenger: Path):
    passed, checks = _gate(challenger, overrides={"min_recall": 1.01})

    assert passed is False
    assert "min_recall" in {c.name for c in checks if not c.passed}


def test_cli_exit_codes(challenger: Path, tmp_path: Path):
    params = tmp_path / "params.yaml"
    params.write_text(
        "gate:\n  split: test\n  min_pr_auc_skill: 0.3\n  beat_baseline: false\n",
        encoding="utf-8",
    )
    assert main(["--metrics", str(challenger), "--params-file", str(params)]) == 0
    assert (
        main(["--metrics", str(challenger), "--champion-dir", str(challenger.parent),
              "--params-file", str(params)])
        == 0
    )
    assert main(["--metrics", str(tmp_path / "missing.json")]) == 1
