"""Unit tests for the data cleaning, scaling and splitting pipeline."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocess import (
    FEATURE_COLUMNS,
    PCA_COLUMNS,
    TARGET_COLUMN,
    clean_data,
    normalize_labels,
    run_preprocessing_pipeline,
    scale_splits,
    split_data,
)


def _make_synthetic_df(n_rows: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data: dict[str, object] = {"id": np.arange(n_rows)}
    for col in PCA_COLUMNS:
        data[col] = rng.normal(loc=0.0, scale=1.0, size=n_rows)
    data["Amount"] = rng.uniform(50.0, 20000.0, size=n_rows)
    data[TARGET_COLUMN] = np.array([0] * (n_rows // 2) + [1] * (n_rows - n_rows // 2))
    return pd.DataFrame(data)


def test_normalize_labels_handles_numeric_and_string() -> None:
    s_str = pd.Series(["Fraud", "legitimate", "1", "0", "unknown", None])
    out = normalize_labels(s_str)
    assert out.iloc[0] == 1.0
    assert out.iloc[1] == 0.0
    assert out.iloc[2] == 1.0
    assert out.iloc[3] == 0.0
    assert np.isnan(out.iloc[4])
    assert np.isnan(out.iloc[5])


def test_clean_data_removes_leakage_corrupt_and_duplicates() -> None:
    df = _make_synthetic_df(100)

    # Insert 1 NaN row, 1 Inf row, 1 negative Amount row, 1 invalid label row
    df.loc[0, "V1"] = np.nan
    df.loc[1, "V2"] = np.inf
    df.loc[2, "Amount"] = -10.0
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(object)
    df.loc[3, TARGET_COLUMN] = "invalid_label"

    # Insert 1 exact feature duplicate and 1 PCA duplicate with a different Amount
    dup_exact = df.iloc[[10]].copy()
    dup_exact["id"] = 999
    dup_pca = df.iloc[[11]].copy()
    dup_pca["id"] = 1000
    dup_pca["Amount"] = 9999.99

    # Insert a label-conflicting pair
    conflict_row = df.iloc[[12]].copy()
    conflict_row["id"] = 1001
    conflict_row[TARGET_COLUMN] = 1 - int(df.loc[12, TARGET_COLUMN])

    dirty_df = pd.concat([df, dup_exact, dup_pca, conflict_row], ignore_index=True)
    cleaned, report = clean_data(dirty_df, dedup_mode="pca")

    assert "id" not in cleaned.columns
    assert list(cleaned.columns) == FEATURE_COLUMNS + [TARGET_COLUMN]
    assert report["dropped_columns"] == ["id"]
    assert report["invalid_label_rows_removed"] == 1
    assert report["inf_values_replaced"] == 1
    assert report["missing_or_corrupt_feature_rows_removed"] == 2
    assert report["negative_amount_rows_removed"] == 1
    assert report["conflicting_label_rows_removed"] == 2
    assert report["exact_feature_duplicates_removed"] == 1
    assert report["pca_vector_duplicates_removed"] == 1
    assert cleaned.isna().sum().sum() == 0
    assert set(cleaned[TARGET_COLUMN].unique()) <= {0, 1}


def test_split_and_scale_no_data_leakage() -> None:
    df = _make_synthetic_df(400)
    cleaned, _ = clean_data(df)
    train_df, valid_df, test_df = split_data(
        cleaned, train_size=0.70, val_size=0.15, test_size=0.15, random_state=42
    )

    assert len(train_df) == 280
    assert len(valid_df) == 60
    assert len(test_df) == 60

    # The 50/50 class ratio must be preserved across all 3 sets
    for split_df in (train_df, valid_df, test_df):
        ratio = split_df[TARGET_COLUMN].mean()
        assert np.isclose(ratio, 0.5, atol=0.02)

    # Shift the test distribution to verify the scaler is fit on train only
    test_shifted = test_df.copy()
    test_shifted["Amount"] = test_shifted["Amount"] + 500_000.0

    s_train, s_valid, s_test, scaler = scale_splits(
        train_df, valid_df, test_shifted, scaler_type="standard"
    )
    assert scaler is not None
    # Train must have mean ~ 0 and std ~ 1, unaffected by the shifted test set
    assert np.allclose(s_train[FEATURE_COLUMNS].mean().to_numpy(), 0.0, atol=1e-6)
    assert np.allclose(s_train[FEATURE_COLUMNS].std(ddof=0).to_numpy(), 1.0, atol=1e-6)
    assert s_test["Amount"].mean() > 10.0


def test_end_to_end_pipeline_saves_artifacts(tmp_path: Path) -> None:
    raw_csv = tmp_path / "raw.csv"
    out_dir = tmp_path / "processed"
    _make_synthetic_df(200).to_csv(raw_csv, index=False)

    meta = run_preprocessing_pipeline(
        input_path=raw_csv,
        output_dir=out_dir,
        dedup_mode="pca",
        scaler_type="standard",
        train_size=0.70,
        val_size=0.15,
        test_size=0.15,
        random_state=42,
    )

    assert (out_dir / "train.csv").exists()
    assert (out_dir / "valid.csv").exists()
    assert (out_dir / "test.csv").exists()
    scaler_path = out_dir / "scaler.pkl"
    assert scaler_path.exists()
    with scaler_path.open("rb") as f:
        loaded_scaler = pickle.load(f)
    assert loaded_scaler.n_features_in_ == len(FEATURE_COLUMNS)
    assert (out_dir / "metadata.json").exists()
    assert meta["splits"]["train"]["rows"] == 140
    assert meta["splits"]["valid"]["rows"] == 30
    assert meta["splits"]["test"]["rows"] == 30


def test_split_data_rejects_invalid_ratios() -> None:
    cleaned, _ = clean_data(_make_synthetic_df(100))
    with pytest.raises(ValueError, match="Sum of train \\+ valid \\+ test ratios"):
        split_data(cleaned, train_size=0.7, val_size=0.2, test_size=0.2)
