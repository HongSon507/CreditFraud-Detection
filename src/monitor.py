"""Data drift report: training-time reference vs. recent production traffic.

Reference : raw features rebuilt from ``data/processed/train.csv`` by inverting
            ``scaler.pkl`` (the API receives unscaled features).
Current   : the last N rows of the API prediction log (``PREDICTION_LOG_PATH``).

Per feature we compute the Population Stability Index (10 quantile bins taken
from the reference). A feature is drifted if PSI >= psi_threshold (rule of
thumb: < 0.1 stable, 0.1-0.2 moderate, >= 0.2 significant); the dataset is
drifted if the share of drifted features >= drift_share. PSI is the only flag:
significance tests such as KS flag even tiny, harmless shifts on large samples.

    python -m src.monitor
    python -m src.monitor --log logs/predictions.jsonl --output-dir reports/drift

Exit codes: 0 no drift, 1 dataset drift (can trigger retraining), 2 error.
(Evidently was evaluated but cannot be imported on Python 3.14 with pandas 3.x,
so PSI is implemented here with numpy.)
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [f"V{i}" for i in range(1, 29)] + ["Amount"]
PSI_BINS = 10
PSI_EPSILON = 1e-4
DEFAULT_PARAMS: dict[str, float] = {
    "psi_threshold": 0.2,
    "drift_share": 0.3,
    "reference_rows": 20000,
    "current_rows": 5000,
}
EXIT_OK, EXIT_DRIFT, EXIT_ERROR = 0, 1, 2


def load_params(params_file: Path) -> dict[str, float]:
    """Defaults overridden by the ``monitor`` section of params.yaml (if present)."""
    params = dict(DEFAULT_PARAMS)
    if params_file.exists():
        section = (yaml.safe_load(params_file.read_text(encoding="utf-8")) or {}).get("monitor", {})
        params.update({k: v for k, v in section.items() if k in DEFAULT_PARAMS})
    return params


def load_reference(processed_dir: Path, rows: int, seed: int) -> pd.DataFrame:
    """Raw (unscaled) training features, sampled to at most ``rows`` rows."""
    train_path, scaler_path = processed_dir / "train.csv", processed_dir / "scaler.pkl"
    for path in (train_path, scaler_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run: python -m src.preprocess")
    train = pd.read_csv(train_path, usecols=FEATURE_COLUMNS)
    if len(train) > rows:
        train = train.sample(n=rows, random_state=seed)
    with scaler_path.open("rb") as handle:
        scaler = pickle.load(handle)  # noqa: S301 - local artifact written by src.preprocess
    raw = scaler.inverse_transform(train[FEATURE_COLUMNS].to_numpy())
    return pd.DataFrame(raw, columns=FEATURE_COLUMNS)


def load_current(log_path: Path, rows: int) -> pd.DataFrame:
    """Last ``rows`` feature rows from the JSONL prediction log."""
    if not log_path.exists():
        raise FileNotFoundError(
            f"Prediction log {log_path} not found. Send prediction requests "
            "to /predict or /predict/batch with PREDICTION_LOG_PATH set on the API."
        )
    frame = pd.read_json(log_path, lines=True)
    if frame.empty:
        raise ValueError(f"Prediction log {log_path} is empty.")
    missing = [c for c in FEATURE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Prediction log is missing columns: {missing}")
    return frame[FEATURE_COLUMNS].tail(rows).reset_index(drop=True)


def population_stability_index(reference: np.ndarray, current: np.ndarray) -> float:
    """PSI with up to 10 quantile bins derived from the reference distribution."""
    quantiles = np.quantile(reference, np.linspace(0, 1, PSI_BINS + 1)[1:-1])
    edges = np.concatenate(([-np.inf], np.unique(quantiles), [np.inf]))
    ref_share = np.histogram(reference, bins=edges)[0] / len(reference)
    cur_share = np.histogram(current, bins=edges)[0] / len(current)
    ref_share, cur_share = (np.clip(s, PSI_EPSILON, None) for s in (ref_share, cur_share))
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def feature_drift(reference: np.ndarray, current: np.ndarray, params: dict[str, float]) -> dict[str, Any]:
    psi = population_stability_index(reference, current)
    return {"psi": round(psi, 6), "drifted": bool(psi >= params["psi_threshold"])}


def build_report(reference: pd.DataFrame, current: pd.DataFrame, params: dict[str, float]) -> dict[str, Any]:
    per_feature = {
        col: feature_drift(reference[col].to_numpy(), current[col].to_numpy(), params)
        for col in FEATURE_COLUMNS
    }
    drifted = [col for col, result in per_feature.items() if result["drifted"]]
    share = len(drifted) / len(FEATURE_COLUMNS)
    return {
        "dataset_drift": bool(share >= params["drift_share"]),
        "share_drifted": round(share, 4),
        "threshold": params["drift_share"],
        "psi_threshold": params["psi_threshold"],
        "reference_rows": len(reference),
        "current_rows": len(current),
        "drifted_features": drifted,
        "per_feature": per_feature,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Feature drift report (reference vs. prediction log).")
    parser.add_argument("--log", type=Path, default=Path("logs/predictions.jsonl"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--params-file", type=Path, default=Path("params.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/drift"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    args = parse_args()
    params = load_params(args.params_file)
    try:
        reference = load_reference(args.processed_dir, int(params["reference_rows"]), args.seed)
        current = load_current(args.log, int(params["current_rows"]))
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return EXIT_ERROR
    report = build_report(reference, current, params)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "drift.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"dataset_drift={report['dataset_drift']} share_drifted={report['share_drifted']} "
        f"(threshold {report['threshold']}) reference={report['reference_rows']} "
        f"current={report['current_rows']}"
    )
    print(f"drifted_features={report['drifted_features']}")
    print(f"report: {out_path}")
    return EXIT_DRIFT if report["dataset_drift"] else EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
