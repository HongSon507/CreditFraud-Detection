"""Shared fixtures: a synthetic processed dataset shaped like src.preprocess output."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

FULL_FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"


def make_raw_split(n_rows: int, seed: int) -> pd.DataFrame:
    """Raw (unscaled) rows; fraud rows are shifted so models can learn them."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n_rows)
    v = rng.normal(size=(n_rows, 28)) + y[:, None] * 1.5
    amount = rng.uniform(50, 25_000, size=n_rows)
    frame = pd.DataFrame(v, columns=FULL_FEATURES[:-1]).assign(Amount=amount)
    return frame.assign(**{TARGET: y})


@pytest.fixture
def full_processed_dir(tmp_path: Path) -> Path:
    """train/valid/test.csv (scaled), scaler.pkl and metadata.json in a temp dir."""
    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    raw = {name: make_raw_split(n, seed=i) for i, (name, n) in
           enumerate([("train", 600), ("valid", 150), ("test", 150)])}
    scaler = StandardScaler().fit(raw["train"][FULL_FEATURES])
    for name, frame in raw.items():
        scaled = frame.assign(**dict(zip(
            FULL_FEATURES, scaler.transform(frame[FULL_FEATURES]).T
        )))
        scaled.to_csv(data_dir / f"{name}.csv", index=False)
    with (data_dir / "scaler.pkl").open("wb") as f:
        pickle.dump(scaler, f)
    metadata = {
        "created_at_utc": "2026-01-01T00:00:00+00:00",
        "feature_columns": FULL_FEATURES,
        "target_column": TARGET,
        "scaling": {"scaler_type": "standard", "scaler_artifact": "data/processed/scaler.pkl"},
    }
    (data_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return data_dir


@pytest.fixture
def raw_test_rows(full_processed_dir: Path) -> pd.DataFrame:
    """The same raw rows the test split was built from (seed=2)."""
    return make_raw_split(150, seed=2)
