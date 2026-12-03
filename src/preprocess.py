"""Data preprocessing pipeline for Credit Card Fraud Detection.

Steps:
1. Load the raw data and validate its schema (`data/creditcard_2023.csv`).
2. Clean the data & normalize labels (`Class`):
   - Drop the label-leaking identifier column (`id`).
   - Validate / map the binary `Class` label (0: Legitimate, 1: Fraud).
   - Handle missing values (`NaN`), infinities (`±Inf`) and transactions with `Amount < 0`.
   - Remove label-conflicting samples and duplicate records (by default deduplicate on
     the PCA vector `V1..V28` to prevent cross-split leakage caused by the synthetic `Amount`).
3. Stratified split into `train` / `valid` / `test` (default 70/15/15).
4. Scale features (`StandardScaler` by default):
   - `fit` on `train` only, then `transform` `train`, `valid`, `test` (prevents data leakage).
5. Save the output splits, `scaler.pkl` and `metadata.json`.
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

logger = logging.getLogger(__name__)

PCA_COLUMNS: list[str] = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS: list[str] = [*PCA_COLUMNS, "Amount"]
TARGET_COLUMN: str = "Class"
LEAKAGE_COLUMNS: list[str] = ["id"]

LABEL_MAPPING: dict[int, str] = {
    0: "legitimate",
    1: "fraud",
}

STRING_LABEL_MAP: dict[str, int] = {
    "0": 0,
    "0.0": 0,
    "false": 0,
    "legitimate": 0,
    "normal": 0,
    "non-fraud": 0,
    "non_fraud": 0,
    "valid": 0,
    "hop_le": 0,
    "1": 1,
    "1.0": 1,
    "true": 1,
    "fraud": 1,
    "fraudulent": 1,
    "gian_lan": 1,
}


def load_raw_data(input_path: str | Path) -> pd.DataFrame:
    """Read the raw CSV file and check that the required columns exist."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Raw data file not found at: {path}")

    logger.info("Reading raw data from %s ...", path)
    df = pd.read_csv(path)
    df.columns = [col.strip() for col in df.columns]

    required_cols = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        raise ValueError(f"Data is missing required columns: {missing_cols}")

    logger.info("Successfully read %d rows, %d columns.", len(df), df.shape[1])
    return df


def normalize_labels(series: pd.Series) -> pd.Series:
    """Normalize the `Class` label column to binary integers {0, 1}.

    Invalid or missing values are set to `NaN` so the cleaning step can drop them.
    """
    if pd.api.types.is_bool_dtype(series):
        return series.astype("float64")

    if pd.api.types.is_numeric_dtype(series):
        numeric = pd.to_numeric(series, errors="coerce")
        return numeric.where(numeric.isin([0, 1]), np.nan)

    normalized_str = series.astype("string").str.strip().str.lower()
    mapped = normalized_str.map(STRING_LABEL_MAP)
    numeric = pd.to_numeric(mapped, errors="coerce")
    # With pyarrow installed, pandas uses nullable dtypes here (pd.NA). Convert to
    # plain float64 so invalid labels are NaN, as documented above.
    return pd.Series(
        numeric.to_numpy(dtype="float64", na_value=np.nan), index=series.index, name=series.name
    )


def clean_data(
    df: pd.DataFrame,
    dedup_mode: str = "pca",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean the data, normalize labels and deduplicate to prevent data leakage.

    Args:
        df: Raw data DataFrame.
        dedup_mode: Deduplication mode:
            - `"pca"`: Deduplicate on both the full feature set and the `V1..V28` vector
              (recommended for `creditcard_2023` since `Amount` is randomly generated).
            - `"exact"`: Deduplicate only on exact matches of `V1..V28` + `Amount`.
            - `"none"`: No feature deduplication.

    Returns:
        Tuple of `(cleaned_df, report_dict)`.
    """
    if dedup_mode not in {"pca", "exact", "none"}:
        raise ValueError(f"Invalid dedup_mode: {dedup_mode!r}. Choose 'pca', 'exact' or 'none'.")

    work = df.copy()
    work.columns = [c.strip() for c in work.columns]
    initial_rows = len(work)

    # 1. Drop label-leaking columns (e.g. 'id', which increases with Class)
    dropped_columns = [c for c in LEAKAGE_COLUMNS if c in work.columns]
    if dropped_columns:
        work = work.drop(columns=dropped_columns)

    # Keep only the standard feature columns + label
    work = work[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()

    # 2. Normalize & validate the Class label
    work[TARGET_COLUMN] = normalize_labels(work[TARGET_COLUMN])
    invalid_label_rows = int(work[TARGET_COLUMN].isna().sum())
    if invalid_label_rows > 0:
        work = work.dropna(subset=[TARGET_COLUMN])
    work[TARGET_COLUMN] = work[TARGET_COLUMN].astype("int64")

    # 3. Coerce features to numeric, handle NaN and ±Inf
    for col in FEATURE_COLUMNS:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    inf_mask = np.isinf(work[FEATURE_COLUMNS].to_numpy())
    inf_values_count = int(inf_mask.sum())
    if inf_values_count > 0:
        work[FEATURE_COLUMNS] = work[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)

    missing_feature_rows = int(work[FEATURE_COLUMNS].isna().any(axis=1).sum())
    if missing_feature_rows > 0:
        work = work.dropna(subset=FEATURE_COLUMNS)

    # 4. Drop transactions with negative Amount (invalid from a business standpoint)
    negative_amount_rows = int((work["Amount"] < 0).sum())
    if negative_amount_rows > 0:
        work = work.loc[work["Amount"] >= 0]

    # 5. Drop records with identical features but conflicting Class labels
    conflict_subset = PCA_COLUMNS if dedup_mode == "pca" else FEATURE_COLUMNS
    label_nunique = work.groupby(conflict_subset, sort=False)[TARGET_COLUMN].transform("nunique")
    conflicting_label_rows = int((label_nunique > 1).sum())
    if conflicting_label_rows > 0:
        work = work.loc[label_nunique == 1]

    # 6. Deduplicate records
    exact_duplicates_removed = 0
    pca_duplicates_removed = 0
    if dedup_mode in {"pca", "exact"}:
        before_exact = len(work)
        work = work.drop_duplicates(subset=FEATURE_COLUMNS, keep="first")
        exact_duplicates_removed = before_exact - len(work)

    if dedup_mode == "pca":
        before_pca = len(work)
        work = work.drop_duplicates(subset=PCA_COLUMNS, keep="first")
        pca_duplicates_removed = before_pca - len(work)

    work = work.reset_index(drop=True)
    work[FEATURE_COLUMNS] = work[FEATURE_COLUMNS].astype("float64")
    work[TARGET_COLUMN] = work[TARGET_COLUMN].astype("int64")

    report: dict[str, Any] = {
        "initial_rows": initial_rows,
        "dropped_columns": dropped_columns,
        "invalid_label_rows_removed": invalid_label_rows,
        "inf_values_replaced": inf_values_count,
        "missing_or_corrupt_feature_rows_removed": missing_feature_rows,
        "negative_amount_rows_removed": negative_amount_rows,
        "conflicting_label_rows_removed": conflicting_label_rows,
        "dedup_mode": dedup_mode,
        "exact_feature_duplicates_removed": exact_duplicates_removed,
        "pca_vector_duplicates_removed": pca_duplicates_removed,
        "total_rows_removed": initial_rows - len(work),
        "cleaned_rows": len(work),
    }
    return work, report


def split_data(
    df: pd.DataFrame,
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split the data into stratified `train`, `valid` and `test` sets."""
    for name, ratio in [("train_size", train_size), ("val_size", val_size), ("test_size", test_size)]:
        if ratio <= 0 or ratio >= 1:
            raise ValueError(f"{name} must be in the range (0, 1), got: {ratio}")

    total_ratio = train_size + val_size + test_size
    if not np.isclose(total_ratio, 1.0, atol=1e-6):
        raise ValueError(
            f"Sum of train + valid + test ratios must equal 1.0, got: {total_ratio:.6f}"
        )

    holdout_size = val_size + test_size
    train_df, temp_df = train_test_split(
        df,
        test_size=holdout_size,
        stratify=df[TARGET_COLUMN],
        random_state=random_state,
        shuffle=True,
    )

    relative_test_size = test_size / holdout_size
    valid_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_size,
        stratify=temp_df[TARGET_COLUMN],
        random_state=random_state,
        shuffle=True,
    )

    return (
        train_df.reset_index(drop=True),
        valid_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def _create_scaler(scaler_type: str) -> BaseEstimator:
    scalers: dict[str, type[BaseEstimator]] = {
        "standard": StandardScaler,
        "robust": RobustScaler,
        "minmax": MinMaxScaler,
    }
    if scaler_type not in scalers:
        raise ValueError(
            f"Invalid scaler_type: {scaler_type!r}. Choose one of {sorted(scalers)}."
        )
    return scalers[scaler_type]()


def scale_splits(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    scaler_type: str = "standard",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, BaseEstimator | None]:
    """Scale numeric features: `fit` on `train` ONLY, then `transform` all 3 sets."""
    if scaler_type == "none":
        return train_df.copy(), valid_df.copy(), test_df.copy(), None

    scaler = _create_scaler(scaler_type)
    scaler.fit(train_df[FEATURE_COLUMNS])

    scaled_splits: list[pd.DataFrame] = []
    for split_df in (train_df, valid_df, test_df):
        out = split_df.copy()
        out[FEATURE_COLUMNS] = scaler.transform(split_df[FEATURE_COLUMNS])
        scaled_splits.append(out)

    return scaled_splits[0], scaled_splits[1], scaled_splits[2], scaler


def _split_summary(df: pd.DataFrame) -> dict[str, Any]:
    counts = df[TARGET_COLUMN].value_counts().sort_index()
    total = len(df)
    return {
        "rows": total,
        "class_counts": {str(int(k)): int(v) for k, v in counts.items()},
        "class_ratios": {str(int(k)): round(float(v / total), 6) for k, v in counts.items()},
        "amount_scaled_mean": round(float(df["Amount"].mean()), 6),
        "amount_scaled_std": round(float(df["Amount"].std()), 6),
    }


def run_preprocessing_pipeline(
    input_path: str | Path = "data/creditcard_2023.csv",
    output_dir: str | Path = "data/processed",
    dedup_mode: str = "pca",
    scaler_type: str = "standard",
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run the full preprocessing pipeline and save the results to the output directory."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_data(input_path)
    cleaned_df, cleaning_report = clean_data(raw_df, dedup_mode=dedup_mode)
    logger.info(
        "Cleaning complete: kept %d/%d rows (removed %d rows).",
        cleaning_report["cleaned_rows"],
        cleaning_report["initial_rows"],
        cleaning_report["total_rows_removed"],
    )

    train_raw, valid_raw, test_raw = split_data(
        cleaned_df,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        random_state=random_state,
    )

    raw_train_amount_stats = {
        "mean": round(float(train_raw["Amount"].mean()), 4),
        "std": round(float(train_raw["Amount"].std()), 4),
        "min": round(float(train_raw["Amount"].min()), 4),
        "max": round(float(train_raw["Amount"].max()), 4),
    }

    train_df, valid_df, test_df, scaler = scale_splits(
        train_raw, valid_raw, test_raw, scaler_type=scaler_type
    )

    train_path = out_dir / "train.csv"
    valid_path = out_dir / "valid.csv"
    test_path = out_dir / "test.csv"
    scaler_path = out_dir / "scaler.pkl"
    metadata_path = out_dir / "metadata.json"

    logger.info("Saving train, valid, test sets to %s ...", out_dir)
    train_df.to_csv(train_path, index=False)
    valid_df.to_csv(valid_path, index=False)
    test_df.to_csv(test_path, index=False)

    if scaler is not None:
        with scaler_path.open("wb") as f:
            pickle.dump(scaler, f, protocol=pickle.HIGHEST_PROTOCOL)

    metadata: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_path": str(Path(input_path).as_posix()),
        "output_dir": str(out_dir.as_posix()),
        "feature_columns": FEATURE_COLUMNS,
        "num_features": len(FEATURE_COLUMNS),
        "target_column": TARGET_COLUMN,
        "label_mapping": {str(k): v for k, v in LABEL_MAPPING.items()},
        "cleaning_report": cleaning_report,
        "split_config": {
            "train_size": train_size,
            "val_size": val_size,
            "test_size": test_size,
            "random_state": random_state,
            "stratified": True,
        },
        "scaling": {
            "scaler_type": scaler_type,
            "fitted_on": "train_only",
            "scaler_artifact": str(scaler_path.as_posix()) if scaler is not None else None,
            "raw_train_amount_stats": raw_train_amount_stats,
        },
        "splits": {
            "train": {
                "path": str(train_path.as_posix()),
                **_split_summary(train_df),
            },
            "valid": {
                "path": str(valid_path.as_posix()),
                **_split_summary(valid_df),
            },
            "test": {
                "path": str(test_path.as_posix()),
                **_split_summary(test_df),
            },
        },
    }

    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved metadata to %s", metadata_path)
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean, scale and split the Credit Card Fraud Detection dataset."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/creditcard_2023.csv",
        help="Path to the raw CSV data file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed",
        help="Directory for processed data (train/valid/test, scaler, metadata).",
    )
    parser.add_argument(
        "--dedup-mode",
        type=str,
        choices=["pca", "exact", "none"],
        default="pca",
        help="Deduplication mode: 'pca' (deduplicate on V1..V28 vector), 'exact', or 'none'.",
    )
    parser.add_argument(
        "--scaler",
        type=str,
        choices=["standard", "robust", "minmax", "none"],
        default="standard",
        help="Feature scaling method (fit on the train set).",
    )
    parser.add_argument("--train-size", type=float, default=0.70, help="Train set ratio.")
    parser.add_argument("--val-size", type=float, default=0.15, help="Validation set ratio.")
    parser.add_argument("--test-size", type=float, default=0.15, help="Test set ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Fixed random seed.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args()
    metadata = run_preprocessing_pipeline(
        input_path=args.input,
        output_dir=args.output_dir,
        dedup_mode=args.dedup_mode,
        scaler_type=args.scaler,
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        random_state=args.seed,
    )
    print("\n=== DATA PREPROCESSING SUMMARY ===")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
