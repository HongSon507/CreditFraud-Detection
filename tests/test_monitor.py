"""Tests for the drift report (src.monitor)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from src import monitor
from tests.conftest import FULL_FEATURES, make_raw_split


def _write_log(path: Path, frame: pd.DataFrame) -> None:
    records = frame[FULL_FEATURES].assign(fraud_probability=0.1, is_fraud=False, ts="2026-01-01")
    path.write_text("\n".join(json.dumps(r) for r in records.to_dict(orient="records")) + "\n")


def _run(monkeypatch: pytest.MonkeyPatch, processed: Path, log: Path, out: Path) -> int:
    argv = ["monitor", "--log", str(log), "--processed-dir", str(processed),
            "--params-file", str(out / "none.yaml"), "--output-dir", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    return monitor.main()


def test_same_distribution_reports_no_drift(full_processed_dir, tmp_path, monkeypatch):
    log = tmp_path / "predictions.jsonl"
    _write_log(log, make_raw_split(1000, seed=11))

    code = _run(monkeypatch, full_processed_dir, log, tmp_path / "out")

    report = json.loads((tmp_path / "out" / "drift.json").read_text())
    assert code == monitor.EXIT_OK
    assert report["dataset_drift"] is False
    assert set(report["per_feature"]) == set(FULL_FEATURES)


def test_shifted_distribution_reports_drift_and_exit_code_1(full_processed_dir, tmp_path, monkeypatch):
    log = tmp_path / "predictions.jsonl"
    shifted = make_raw_split(1000, seed=11)
    shifted[FULL_FEATURES[:-1]] += 4.0
    _write_log(log, shifted)

    code = _run(monkeypatch, full_processed_dir, log, tmp_path / "out")

    report = json.loads((tmp_path / "out" / "drift.json").read_text())
    assert code == monitor.EXIT_DRIFT
    assert report["dataset_drift"] is True
    assert "V1" in report["drifted_features"]
    assert report["share_drifted"] >= report["threshold"]


def test_missing_log_is_an_error(full_processed_dir, tmp_path, monkeypatch):
    code = _run(monkeypatch, full_processed_dir, tmp_path / "nope.jsonl", tmp_path / "out")

    assert code == monitor.EXIT_ERROR


def test_empty_log_is_an_error(full_processed_dir, tmp_path, monkeypatch):
    log = tmp_path / "predictions.jsonl"
    log.write_text("")

    assert _run(monkeypatch, full_processed_dir, log, tmp_path / "out") == monitor.EXIT_ERROR


def test_psi_is_zero_for_identical_samples():
    values = make_raw_split(500, seed=3)["V1"].to_numpy()

    assert monitor.population_stability_index(values, values) == pytest.approx(0.0, abs=1e-9)


def test_load_params_reads_monitor_section(tmp_path):
    params_file = tmp_path / "params.yaml"
    params_file.write_text("monitor:\n  drift_share: 0.5\n")

    params = monitor.load_params(params_file)

    assert params["drift_share"] == 0.5
    assert params["psi_threshold"] == monitor.DEFAULT_PARAMS["psi_threshold"]
