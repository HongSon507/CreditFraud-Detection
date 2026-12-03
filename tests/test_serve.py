"""Tests for the FastAPI serving API (src.serve)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.serve import MAX_BATCH_SIZE, app
from src.train import run_training


@pytest.fixture
def model_dir(full_processed_dir: Path, tmp_path: Path) -> Path:
    out = tmp_path / "models"
    run_training(full_processed_dir, out, threshold=0.5)
    return out


@pytest.fixture
def client(model_dir: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    with TestClient(app) as c:
        yield c


@pytest.fixture
def raw_rows(raw_test_rows) -> list[dict]:
    return raw_test_rows.drop(columns="Class").to_dict(orient="records")


def test_health_reports_model_loaded(client: TestClient):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_model_info(client: TestClient):
    body = client.get("/model-info").json()

    assert body["model_name"] == "lightgbm"
    assert body["threshold"] == 0.5
    assert len(body["feature_columns"]) == 29
    assert "roc_auc" in body["test_metrics"]


def test_predict_single_raw_transaction(client: TestClient, raw_rows: list[dict]):
    response = client.post("/predict", json=raw_rows[0])

    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["is_fraud"] == (body["fraud_probability"] >= body["threshold"])


def test_predict_batch_matches_labels(client: TestClient, raw_rows, raw_test_rows):
    response = client.post("/predict/batch", json={"transactions": raw_rows})

    assert response.status_code == 200
    body = response.json()
    assert body["count"] == len(raw_rows)
    predicted = [p["is_fraud"] for p in body["predictions"]]
    accuracy = (raw_test_rows["Class"].astype(bool) == predicted).mean()
    assert accuracy > 0.8  # proves raw input is scaled the same way as in training


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        (lambda r: {k: v for k, v in r.items() if k != "V1"}, "missing field"),
        (lambda r: {**r, "Amount": -1.0}, "negative amount"),
        (lambda r: {**r, "V3": "abc"}, "non-numeric"),
        (lambda r: {**r, "extra": 1.0}, "unknown field"),
    ],
)
def test_predict_rejects_invalid_input(client: TestClient, raw_rows, mutate, reason):
    response = client.post("/predict", json=mutate(raw_rows[0]))

    assert response.status_code == 422, reason


def test_predict_rejects_nan(client: TestClient, raw_rows: list[dict]):
    payload = json.dumps({**raw_rows[0], "V2": float("nan")})  # NaN is not valid strict JSON

    response = client.post("/predict", content=payload, headers={"content-type": "application/json"})

    assert response.status_code == 422


def test_batch_size_limits(client: TestClient, raw_rows: list[dict]):
    assert client.post("/predict/batch", json={"transactions": []}).status_code == 422
    too_many = {"transactions": [raw_rows[0]] * (MAX_BATCH_SIZE + 1)}
    assert client.post("/predict/batch", json=too_many).status_code == 422


def test_metrics_endpoint_exposes_prediction_metrics(client: TestClient, raw_rows: list[dict]):
    client.post("/predict", json=raw_rows[0])

    response = client.get("/metrics")

    assert response.status_code == 200
    body = response.text
    assert 'fraud_api_http_requests_total{method="POST",route="/predict",status="200"}' in body
    assert "fraud_api_http_request_duration_seconds_bucket" in body
    assert "fraud_api_predictions_total" in body
    assert "fraud_api_fraud_probability_bucket" in body
    assert "fraud_api_model_loaded 1.0" in body
    assert 'fraud_api_model_info{created_at=' in body
    assert "/metrics" not in client.get("/openapi.json").text


def test_prediction_log_written_when_env_set(
    client: TestClient, raw_rows: list[dict], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    log = tmp_path / "logs" / "predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(log))

    client.post("/predict", json=raw_rows[0])
    client.post("/predict/batch", json={"transactions": raw_rows[:3]})

    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(lines) == 4
    assert {"ts", "fraud_probability", "is_fraud", "V1", "Amount"} <= set(lines[0])
    assert lines[0]["Amount"] == raw_rows[0]["Amount"]


def test_prediction_log_not_written_when_env_unset(
    client: TestClient, raw_rows: list[dict], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("PREDICTION_LOG_PATH", raising=False)
    workdir = tmp_path / "cwd"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    assert client.post("/predict", json=raw_rows[0]).status_code == 200

    assert list(workdir.iterdir()) == []


def test_unwritable_prediction_log_does_not_break_request(
    client: TestClient, raw_rows: list[dict], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(blocker / "predictions.jsonl"))

    assert client.post("/predict", json=raw_rows[0]).status_code == 200


def test_returns_503_when_model_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw_rows):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "empty"))
    with TestClient(app) as c:
        assert c.get("/health").json()["model_loaded"] is False
        assert c.post("/predict", json=raw_rows[0]).status_code == 503
