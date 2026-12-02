"""Train a Logistic Regression baseline and a LightGBM model.

Reads the splits produced by ``src.preprocess`` (train/valid/test CSV and
metadata.json), trains both models, evaluates them on valid and test, and saves
the fitted models (.pkl) plus a metrics report.

It also saves ``fraud_pipeline.pkl`` (scaler + LightGBM) for the serving API,
which takes raw, unscaled features, and logs every run to MLflow.

Usage:
    python -m src.train
    python -m src.train --processed-dir data/processed --output-dir models
    python -m src.train --no-mlflow
    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.tracking import DEFAULT_EXPERIMENT_NAME, log_training_run, resolve_tracking_uri

logger = logging.getLogger(__name__)

DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_OUTPUT_DIR = Path("models")
DEFAULT_THRESHOLD = 0.5
DEFAULT_SEED = 42
SPLIT_NAMES = ("train", "valid", "test")
SERVING_MODEL_NAME = "lightgbm"
SERVING_PIPELINE_FILE = "fraud_pipeline.onnx"
SERVING_PICKLE_FILE = "fraud_pipeline.pkl"

LOGISTIC_PARAMS: dict[str, Any] = {
    "max_iter": 1000,
    "solver": "lbfgs",
    "class_weight": "balanced",
}

LIGHTGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 2000,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "class_weight": "balanced",
    "verbose": -1,
}
EARLY_STOPPING_ROUNDS = 50


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def load_metadata(processed_dir: Path) -> dict[str, Any]:
    """Load metadata.json written by the preprocessing step."""
    path = processed_dir / "metadata.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {path}. Hãy chạy bước tiền xử lý trước: "
            "python -m src.preprocess"
        )
    metadata = json.loads(path.read_text(encoding="utf-8"))
    for key in ("feature_columns", "target_column"):
        if key not in metadata:
            raise ValueError(f"metadata.json thiếu khóa bắt buộc: '{key}'")
    return metadata


def load_split(
    processed_dir: Path, split: str, features: list[str], target: str
) -> tuple[pd.DataFrame, pd.Series]:
    """Load one split and return (X, y) with columns validated."""
    path = processed_dir / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy tập '{split}' tại {path}")
    df = pd.read_csv(path)
    missing = [col for col in [*features, target] if col not in df.columns]
    if missing:
        raise ValueError(f"Tập '{split}' thiếu cột: {missing}")
    if df.empty:
        raise ValueError(f"Tập '{split}' rỗng")
    return df[features], df[target].astype(int)


def load_all_splits(
    processed_dir: Path,
) -> tuple[dict[str, tuple[pd.DataFrame, pd.Series]], dict[str, Any]]:
    metadata = load_metadata(processed_dir)
    features = list(metadata["feature_columns"])
    target = metadata["target_column"]
    splits = {
        name: load_split(processed_dir, name, features, target) for name in SPLIT_NAMES
    }
    return splits, metadata


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def train_logistic(X: pd.DataFrame, y: pd.Series, seed: int) -> LogisticRegression:
    """Baseline. Features are already scaled by the preprocessing step."""
    model = LogisticRegression(**LOGISTIC_PARAMS, random_state=seed)
    return model.fit(X, y)


def train_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    seed: int,
) -> lgb.LGBMClassifier:
    """LightGBM with early stopping on the validation set.

    The train set is also evaluated each round so ``model.evals_result_`` holds
    train and valid curves for overfitting checks. LightGBM recognises it as the
    training data, so early stopping only watches the valid set.
    """
    model = lgb.LGBMClassifier(**LIGHTGBM_PARAMS, random_state=seed)
    return model.fit(
        X_train,
        y_train,
        eval_X=(X_train, X_valid),
        eval_y=(y_train, y_valid),
        eval_names=("train", "valid"),
        eval_metric=["binary_logloss", "average_precision"],
        callbacks=[
            lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False),
            lgb.log_evaluation(period=0),
        ],
    )


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def compute_metrics(
    y_true: pd.Series, y_score: np.ndarray, threshold: float = DEFAULT_THRESHOLD
) -> dict[str, Any]:
    """Threshold-free (ROC-AUC, PR-AUC) and thresholded metrics."""
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def evaluate_model(
    model: ClassifierMixin,
    splits: dict[str, tuple[pd.DataFrame, pd.Series]],
    threshold: float,
) -> dict[str, dict[str, Any]]:
    return {
        name: compute_metrics(y, model.predict_proba(X)[:, 1], threshold)
        for name, (X, y) in splits.items()
        if name != "train"
    }


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def load_scaler(processed_dir: Path, metadata: dict[str, Any]) -> Any | None:
    """Load the scaler fitted by preprocessing, or None when scaling was disabled."""
    artifact = (metadata.get("scaling") or {}).get("scaler_artifact")
    if not artifact:
        return None
    path = processed_dir / Path(artifact).name
    if not path.exists():
        raise FileNotFoundError(f"metadata.json trỏ tới scaler {path} nhưng file không tồn tại")
    with path.open("rb") as f:
        return pickle.load(f)  # trusted artifact produced by src.preprocess


def build_pipeline(scaler: Any | None, model: ClassifierMixin) -> Pipeline | ClassifierMixin:
    """Wrap fitted scaler + model so callers can pass raw, unscaled features."""
    if scaler is None:
        return model
    return Pipeline([("scaler", scaler), ("model", model)])


def _dump_pickle(obj: Any, path: Path) -> str:
    with path.open("wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    return str(path.as_posix())


def export_onnx(pipeline: Any, num_features: int, path: Path) -> str:
    """Export a fitted sklearn Pipeline / LightGBM classifier to ONNX (dense float32 probabilities)."""
    from onnxmltools.convert.lightgbm.operator_converters.LightGbm import convert_lightgbm
    from skl2onnx import convert_sklearn, update_registered_converter
    from skl2onnx.common.data_types import FloatTensorType
    from skl2onnx.common.shape_calculator import calculate_linear_classifier_output_shapes

    update_registered_converter(
        lgb.LGBMClassifier,
        "LightGbmLGBMClassifier",
        calculate_linear_classifier_output_shapes,
        convert_lightgbm,
        options={"nocl": [True, False], "zipmap": [True, False, "columns"]},
    )
    onnx_model = convert_sklearn(
        pipeline,
        initial_types=[("float_input", FloatTensorType([None, num_features]))],
        target_opset={"": 17, "ai.onnx.ml": 3},
        options={lgb.LGBMClassifier: {"zipmap": False}},
    )
    path.write_bytes(onnx_model.SerializeToString())
    return str(path.as_posix())


def save_artifacts(
    models: dict[str, ClassifierMixin],
    report: dict[str, Any],
    output_dir: Path,
    serving_pipeline: Any | None = None,
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: _dump_pickle(model, output_dir / f"{name}.pkl") for name, model in models.items()}
    if serving_pipeline is not None:
        paths["serving_pipeline_pkl"] = _dump_pickle(
            serving_pipeline, output_dir / SERVING_PICKLE_FILE
        )
        paths["serving_pipeline"] = export_onnx(
            serving_pipeline,
            len(report["feature_columns"]),
            output_dir / SERVING_PIPELINE_FILE,
        )
    report_path = output_dir / "metrics.json"
    report_path.write_text(
        json.dumps({**report, "model_paths": paths}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {**paths, "metrics": str(report_path.as_posix())}


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def _build_report(
    models: dict[str, ClassifierMixin],
    splits: dict[str, tuple[pd.DataFrame, pd.Series]],
    metadata: dict[str, Any],
    processed_dir: Path,
    threshold: float,
    seed: int,
) -> dict[str, Any]:
    features = list(metadata["feature_columns"])
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "processed_dir": str(processed_dir.as_posix()),
        "feature_columns": features,
        "seed": seed,
        "params": {
            "logistic_regression": {**LOGISTIC_PARAMS, "seed": seed},
            "lightgbm": {
                **LIGHTGBM_PARAMS,
                "seed": seed,
                "best_iteration": int(models["lightgbm"].best_iteration_ or 0),
                "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            },
        },
        "metrics": {
            name: evaluate_model(model, splits, threshold) for name, model in models.items()
        },
        # Read by the serving API (src.serve) to load and run the model.
        "serving": {
            "model_name": SERVING_MODEL_NAME,
            "format": "onnx",
            "pipeline_file": SERVING_PIPELINE_FILE,
            "threshold": threshold,
            "feature_columns": features,
            "input": "raw (unscaled) features; the ONNX pipeline applies the scaler",
        },
    }


def _data_params(
    metadata: dict[str, Any],
    splits: dict[str, tuple[pd.DataFrame, pd.Series]],
    processed_dir: Path,
    threshold: float,
) -> dict[str, Any]:
    """Run-level params logged on the MLflow parent run."""
    return {
        "processed_dir": str(processed_dir.as_posix()),
        "preprocessed_at_utc": metadata.get("created_at_utc", "unknown"),
        "num_features": len(metadata["feature_columns"]),
        "scaler_type": (metadata.get("scaling") or {}).get("scaler_type", "none"),
        "threshold": threshold,
        **{f"rows_{name}": len(y) for name, (_, y) in splits.items()},
    }


def _raw_example(X: pd.DataFrame, scaler: Any | None) -> pd.DataFrame:
    """Undo scaling on a few rows so the MLflow input example matches API input."""
    sample = X.head(5)
    if scaler is None:
        return sample
    return pd.DataFrame(scaler.inverse_transform(sample), columns=sample.columns)


def run_training(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    threshold: float = DEFAULT_THRESHOLD,
    seed: int = DEFAULT_SEED,
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    artifact_location: str | None = None,
) -> dict[str, Any]:
    """Train, evaluate, save artifacts and (when tracking_uri is set) log to MLflow."""
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"threshold phải nằm trong (0, 1), nhận được {threshold}")

    splits, metadata = load_all_splits(processed_dir)
    scaler = load_scaler(processed_dir, metadata)
    X_train, y_train = splits["train"]
    X_valid, y_valid = splits["valid"]
    logger.info("Đã tải dữ liệu: train=%d, valid=%d, test=%d",
                len(y_train), len(y_valid), len(splits["test"][1]))

    logger.info("Đang train Logistic Regression (baseline)...")
    logistic = train_logistic(X_train, y_train, seed)
    logger.info("Đang train LightGBM...")
    lightgbm_model = train_lightgbm(X_train, y_train, X_valid, y_valid, seed)

    models = {"logistic_regression": logistic, "lightgbm": lightgbm_model}
    pipelines = {name: build_pipeline(scaler, model) for name, model in models.items()}
    report = _build_report(models, splits, metadata, processed_dir, threshold, seed)
    artifacts = save_artifacts(models, report, output_dir, pipelines[SERVING_MODEL_NAME])

    if tracking_uri is None:
        return {**report, "artifacts": artifacts}

    mlflow_info = log_training_run(
        report=report,
        pipelines=pipelines,
        X_example_raw=_raw_example(X_valid, scaler),
        data_params=_data_params(metadata, splits, processed_dir, threshold),
        artifact_paths=[output_dir / "metrics.json", processed_dir / "metadata.json"],
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        artifact_location=artifact_location,
    )
    return {**report, "artifacts": artifacts, "mlflow": mlflow_info}


def format_summary(report: dict[str, Any]) -> str:
    header = f"{'model':<22}{'split':<8}{'ROC-AUC':>9}{'PR-AUC':>9}{'Prec':>8}{'Recall':>8}{'F1':>8}"
    rows = [header, "-" * len(header)]
    for model_name, by_split in report["metrics"].items():
        for split, m in by_split.items():
            rows.append(
                f"{model_name:<22}{split:<8}{m['roc_auc']:>9.4f}{m['pr_auc']:>9.4f}"
                f"{m['precision']:>8.4f}{m['recall']:>8.4f}{m['f1']:>8.4f}"
            )
    return "\n".join(rows)


def format_confusion_matrices(report: dict[str, Any]) -> str:
    """Render each model/split confusion matrix as a small text table.

    Rows are the true label, columns the predicted label.
    """
    blocks = []
    for model_name, by_split in report["metrics"].items():
        for split, m in by_split.items():
            cm = m["confusion_matrix"]
            total = sum(cm.values())
            blocks.append(
                "\n".join(
                    [
                        f"{model_name} | {split} | threshold={m['threshold']}",
                        f"{'':<16}{'pred hợp lệ':>14}{'pred gian lận':>16}",
                        f"{'thật hợp lệ':<16}{cm['tn']:>14,}{cm['fp']:>16,}",
                        f"{'thật gian lận':<16}{cm['fn']:>14,}{cm['tp']:>16,}",
                        f"Bỏ sót gian lận (FN): {cm['fn']:,}/{cm['fn'] + cm['tp']:,}"
                        f" | Báo nhầm (FP): {cm['fp']:,}/{cm['fp'] + cm['tn']:,}"
                        f" | Tổng: {total:,}",
                    ]
                )
            )
    return "\n\n".join(blocks)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Logistic Regression (baseline) và LightGBM."
    )
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR,
                        help="Thư mục chứa train/valid/test.csv và metadata.json.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Thư mục lưu mô hình và metrics.json.")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help="Ngưỡng xác suất để gán nhãn gian lận.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    parser.add_argument("--tracking-uri", default=None,
                        help="MLflow tracking URI. Mặc định: MLFLOW_TRACKING_URI "
                             "hoặc sqlite:///mlflow.db.")
    parser.add_argument("--experiment-name", default=DEFAULT_EXPERIMENT_NAME,
                        help="Tên experiment trong MLflow.")
    parser.add_argument("--artifact-location", default=None,
                        help="Nơi lưu artifact khi tạo experiment MLflow mới "
                             "(đường dẫn hoặc URI). Mặc định do MLflow quyết định.")
    parser.add_argument("--no-mlflow", action="store_true",
                        help="Không log run lên MLflow.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    tracking_uri = None if args.no_mlflow else resolve_tracking_uri(args.tracking_uri)
    report = run_training(
        args.processed_dir,
        args.output_dir,
        args.threshold,
        args.seed,
        tracking_uri=tracking_uri,
        experiment_name=args.experiment_name,
        artifact_location=args.artifact_location,
    )
    print(format_summary(report))
    print("\nMa trận nhầm lẫn (hàng = nhãn thật, cột = dự đoán):\n")
    print(format_confusion_matrices(report))
    print(f"\nĐã lưu: {report['artifacts']}")
    if "mlflow" in report:
        info = report["mlflow"]
        print(
            f"\nMLflow: experiment '{info['experiment_name']}', run {info['parent_run_id']}, "
            f"model '{info['registered_model']}' "
            f"v{info['runs']['lightgbm']['registered_version']}"
            f"\nXem: mlflow ui --backend-store-uri {info['tracking_uri']}"
        )


if __name__ == "__main__":
    main()
