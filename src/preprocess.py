"""Pipeline xử lý dữ liệu phát hiện gian lận thẻ tín dụng (Credit Card Fraud Detection).

Bao gồm các bước:
1. Đọc và kiểm tra schema dữ liệu gốc (`data/creditcard_2023.csv`).
2. Làm sạch dữ liệu & chuẩn hóa nhãn (`Class`):
   - Loại bỏ cột định danh gây rò rỉ nhãn (`id`).
   - Kiểm tra / ánh xạ nhãn nhị phân `Class` (0: Hợp lệ / Legitimate, 1: Gian lận / Fraud).
   - Xử lý giá trị khuyết thiếu (`NaN`), vô cực (`±Inf`) và giao dịch có `Amount < 0`.
   - Loại bỏ mẫu mâu thuẫn nhãn và bản ghi trùng lặp (mặc định khử trùng lặp trên
     vector PCA `V1..V28` để ngăn rò rỉ dữ liệu giữa các tập do `Amount` tổng hợp).
3. Chia dữ liệu phân tầng (Stratified Split) thành `train` / `valid` / `test` (mặc định 70/15/15).
4. Chuẩn hóa đặc trưng (`StandardScaler` mặc định):
   - Chỉ `fit` trên tập `train`, sau đó `transform` cho `train`, `valid`, `test` (chống Data Leakage).
5. Lưu các tập dữ liệu đầu ra, bộ `scaler.pkl` và `metadata.json`.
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
    """Đọc tệp CSV gốc và kiểm tra sự tồn tại của các cột bắt buộc."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu gốc tại: {path}")

    logger.info("Đang đọc dữ liệu gốc từ %s ...", path)
    df = pd.read_csv(path)
    df.columns = [col.strip() for col in df.columns]

    required_cols = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        raise ValueError(f"Dữ liệu thiếu các cột bắt buộc: {missing_cols}")

    logger.info("Đã đọc thành công %d dòng, %d cột.", len(df), df.shape[1])
    return df


def normalize_labels(series: pd.Series) -> pd.Series:
    """Chuẩn hóa cột nhãn `Class` về số nguyên nhị phân {0, 1}.

    Các giá trị không hợp lệ hoặc bị thiếu sẽ được gán `NaN` để bước làm sạch loại bỏ.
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
    """Làm sạch dữ liệu, chuẩn hóa nhãn và khử trùng lặp chống rò rỉ dữ liệu.

    Args:
        df: DataFrame dữ liệu gốc.
        dedup_mode: Chế độ khử trùng lặp:
            - `"pca"`: Khử trùng lặp cả toàn bộ đặc trưng lẫn vector `V1..V28`
              (khuyên dùng cho bộ `creditcard_2023` vì `Amount` được sinh ngẫu nhiên).
            - `"exact"`: Chỉ khử trùng lặp khi trùng khớp toàn bộ `V1..V28` + `Amount`.
            - `"none"`: Không khử trùng lặp đặc trưng.

    Returns:
        Tuple gồm `(cleaned_df, report_dict)`.
    """
    if dedup_mode not in {"pca", "exact", "none"}:
        raise ValueError(f"dedup_mode không hợp lệ: {dedup_mode!r}. Chọn 'pca', 'exact' hoặc 'none'.")

    work = df.copy()
    work.columns = [c.strip() for c in work.columns]
    initial_rows = len(work)

    # 1. Loại bỏ cột gây rò rỉ nhãn (ví dụ cột 'id' tăng dần theo Class)
    dropped_columns = [c for c in LEAKAGE_COLUMNS if c in work.columns]
    if dropped_columns:
        work = work.drop(columns=dropped_columns)

    # Chỉ giữ đúng các cột đặc trưng + nhãn chuẩn
    work = work[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()

    # 2. Chuẩn hóa & kiểm tra nhãn Class
    work[TARGET_COLUMN] = normalize_labels(work[TARGET_COLUMN])
    invalid_label_rows = int(work[TARGET_COLUMN].isna().sum())
    if invalid_label_rows > 0:
        work = work.dropna(subset=[TARGET_COLUMN])
    work[TARGET_COLUMN] = work[TARGET_COLUMN].astype("int64")

    # 3. Ép kiểu số cho đặc trưng, xử lý NaN và ±Inf
    for col in FEATURE_COLUMNS:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    inf_mask = np.isinf(work[FEATURE_COLUMNS].to_numpy())
    inf_values_count = int(inf_mask.sum())
    if inf_values_count > 0:
        work[FEATURE_COLUMNS] = work[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)

    missing_feature_rows = int(work[FEATURE_COLUMNS].isna().any(axis=1).sum())
    if missing_feature_rows > 0:
        work = work.dropna(subset=FEATURE_COLUMNS)

    # 4. Loại bỏ các giao dịch có Amount âm (không hợp lệ về mặt nghiệp vụ)
    negative_amount_rows = int((work["Amount"] < 0).sum())
    if negative_amount_rows > 0:
        work = work.loc[work["Amount"] >= 0]

    # 5. Loại bỏ các bản ghi có đặc trưng giống hệt nhau nhưng mâu thuẫn nhãn Class
    conflict_subset = PCA_COLUMNS if dedup_mode == "pca" else FEATURE_COLUMNS
    label_nunique = work.groupby(conflict_subset, sort=False)[TARGET_COLUMN].transform("nunique")
    conflicting_label_rows = int((label_nunique > 1).sum())
    if conflicting_label_rows > 0:
        work = work.loc[label_nunique == 1]

    # 6. Khử trùng lặp bản ghi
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
    """Chia dữ liệu thành 3 tập `train`, `valid`, `test` theo phương pháp phân tầng (Stratified)."""
    for name, ratio in [("train_size", train_size), ("val_size", val_size), ("test_size", test_size)]:
        if ratio <= 0 or ratio >= 1:
            raise ValueError(f"{name} phải nằm trong khoảng (0, 1), nhận được: {ratio}")

    total_ratio = train_size + val_size + test_size
    if not np.isclose(total_ratio, 1.0, atol=1e-6):
        raise ValueError(
            f"Tổng tỷ lệ train + valid + test phải bằng 1.0, nhận được: {total_ratio:.6f}"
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
            f"scaler_type không hợp lệ: {scaler_type!r}. Chọn một trong {sorted(scalers)}."
        )
    return scalers[scaler_type]()


def scale_splits(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    scaler_type: str = "standard",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, BaseEstimator | None]:
    """Chuẩn hóa đặc trưng số: CHỈ `fit` trên tập `train`, sau đó `transform` cho cả 3 tập."""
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
    """Thực thi toàn bộ pipeline xử lý dữ liệu và lưu kết quả ra thư mục đích."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_data(input_path)
    cleaned_df, cleaning_report = clean_data(raw_df, dedup_mode=dedup_mode)
    logger.info(
        "Làm sạch hoàn tất: giữ lại %d/%d dòng (đã loại %d dòng).",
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

    logger.info("Đang lưu các tập train, valid, test vào %s ...", out_dir)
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
    logger.info("Đã lưu metadata tại %s", metadata_path)
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Làm sạch, chuẩn hóa và chia tập dữ liệu Credit Card Fraud Detection."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/creditcard_2023.csv",
        help="Đường dẫn tới tệp dữ liệu gốc CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed",
        help="Thư mục lưu dữ liệu đã xử lý (train/valid/test, scaler, metadata).",
    )
    parser.add_argument(
        "--dedup-mode",
        type=str,
        choices=["pca", "exact", "none"],
        default="pca",
        help="Chế độ khử trùng lặp: 'pca' (khử trùng vector V1..V28), 'exact', hoặc 'none'.",
    )
    parser.add_argument(
        "--scaler",
        type=str,
        choices=["standard", "robust", "minmax", "none"],
        default="standard",
        help="Phương pháp chuẩn hóa đặc trưng (fit trên tập train).",
    )
    parser.add_argument("--train-size", type=float, default=0.70, help="Tỷ lệ tập train.")
    parser.add_argument("--val-size", type=float, default=0.15, help="Tỷ lệ tập valid.")
    parser.add_argument("--test-size", type=float, default=0.15, help="Tỷ lệ tập test.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed cố định.")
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
    print("\n=== TÓM TẮT KẾT QUẢ XỬ LÝ DỮ LIỆU ===")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
