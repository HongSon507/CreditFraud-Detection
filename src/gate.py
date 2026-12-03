"""Model quality gate for Continuous Training (CT).

Validates a newly trained model report (``models/metrics.json``) and its ONNX
serving artifact before promoting the model to DVC remote / cloud storage:

1. Serving ONNX pipeline exists on disk and is non-empty.
2. Adaptive sanity floors on the serving model's metrics: ROC-AUC, recall and
   PR-AUC skill ((PR-AUC - p) / (1 - p) >= ``min_pr_auc_skill``, where p is the
   fraud prevalence of the split, i.e. the PR-AUC of a random classifier).
   of what a random classifier scores on the same split).
3. Serving model beats or matches the internal Logistic Regression baseline on
   PR-AUC and F1 (same dataset, so the comparison is valid).
4. Champion/challenger: when ``--champion-dir`` (previous production
   ``fraud_pipeline.onnx`` + ``metrics.json``) is given, both ONNX pipelines are
   evaluated on the SAME new split and the challenger must not be worse than
   the champion by more than ``max_regression`` (PR-AUC and F1 at each model's
   own serving threshold). Skipped on first run or when the schema changed.

Exits with code 0 when all checks pass, or code 1 when any check fails.

Usage:
    python -m src.gate
    python -m src.gate --metrics models/metrics.json --champion-dir prev_champion
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, f1_score

DEFAULT_METRICS_PATH = Path("models/metrics.json")
DEFAULT_PARAMS_FILE = Path("params.yaml")
DEFAULT_TARGET_COLUMN = "Class"
DEFAULT_SERVING_THRESHOLD = 0.5
DEFAULT_SCALER_FILE = "scaler.pkl"
BASELINE_MODEL_NAME = "logistic_regression"

DEFAULT_GATE_CONFIG: dict[str, Any] = {
    "split": "test",
    "min_roc_auc": 0.80,
    "min_pr_auc_skill": 0.30,
    "min_recall": 0.50,
    "beat_baseline": True,
    "max_regression": 0.005,
}


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class EvalData:
    """Raw (unscaled) features and labels of the evaluated split."""

    features: np.ndarray
    labels: np.ndarray

    @property
    def prevalence(self) -> float:
        return float(self.labels.mean())


def load_gate_params(
    params_file: Path | None = DEFAULT_PARAMS_FILE,
    *,
    missing_ok: bool = True,
) -> dict[str, Any]:
    """Load the ``gate`` section from params.yaml, falling back to defaults."""
    if params_file is None:
        return dict(DEFAULT_GATE_CONFIG)
    if not params_file.exists():
        if missing_ok:
            return dict(DEFAULT_GATE_CONFIG)
        raise FileNotFoundError(f"Parameters file not found: {params_file}")
    raw = yaml.safe_load(params_file.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{params_file} must contain a top-level YAML mapping")
    section = raw.get("gate") or {}
    if not isinstance(section, dict):
        raise ValueError(f"'gate' section in {params_file} must be a YAML mapping")
    return {**DEFAULT_GATE_CONFIG, **section}


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Metrics file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _extract_split_metrics(report: dict[str, Any], model_name: str, split: str) -> dict[str, Any]:
    models = report.get("metrics") or {}
    if model_name not in models:
        raise ValueError(f"Model '{model_name}' missing from metrics report")
    by_split = models[model_name] or {}
    if split not in by_split:
        raise ValueError(f"Split '{split}' missing for model '{model_name}'")
    return by_split[split]


def _feature_columns(report: dict[str, Any]) -> list[str]:
    serving = report.get("serving") or {}
    return list(serving.get("feature_columns") or report.get("feature_columns") or [])


# --------------------------------------------------------------------------- #
# Evaluation data and ONNX inference
# --------------------------------------------------------------------------- #
def _load_scaler(processed_dir: Path, metadata: dict[str, Any]) -> Any | None:
    """Scaler fitted by preprocessing, or None when scaling was disabled/absent."""
    if metadata:
        artifact = (metadata.get("scaling") or {}).get("scaler_artifact")
        path = processed_dir / Path(artifact).name if artifact else None
    else:
        path = processed_dir / DEFAULT_SCALER_FILE
    if path is None or not path.exists():
        return None
    with path.open("rb") as f:
        return pickle.load(f)  # trusted artifact produced by src.preprocess


def load_eval_data(processed_dir: Path, split: str, features: list[str]) -> EvalData:
    """Load ``<split>.csv`` and undo scaling so features match the ONNX input."""
    split_path = processed_dir / f"{split}.csv"
    if not split_path.exists():
        raise FileNotFoundError(f"Evaluation data not found: {split_path}")
    meta_path = processed_dir / "metadata.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    target = str(metadata.get("target_column") or DEFAULT_TARGET_COLUMN)
    frame = pd.read_csv(split_path)
    missing = [col for col in [*features, target] if col not in frame.columns]
    if missing:
        raise ValueError(f"{split_path} is missing columns: {missing}")
    scaler = _load_scaler(processed_dir, metadata)
    scaled = frame[features].to_numpy(dtype=np.float64)
    raw = scaler.inverse_transform(scaled) if scaler is not None else scaled
    return EvalData(features=raw, labels=frame[target].to_numpy(dtype=int))


def predict_onnx(onnx_path: Path, features: np.ndarray) -> np.ndarray:
    """Fraud probabilities from an ONNX serving pipeline (raw features in)."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    outputs = session.get_outputs()
    proba_name = outputs[1].name if len(outputs) > 1 else outputs[0].name
    probs = session.run(
        [proba_name], {session.get_inputs()[0].name: features.astype(np.float32)}
    )[0]
    if isinstance(probs, np.ndarray) and probs.ndim == 2:
        return probs[:, 1]
    return np.asarray([row[1] for row in probs])


def _score_pipeline(
    onnx_path: Path, threshold: float, data: EvalData
) -> tuple[float, float]:
    """(PR-AUC, F1 at ``threshold``) of an ONNX pipeline on ``data``."""
    probs = predict_onnx(onnx_path, data.features)
    pr_auc = float(average_precision_score(data.labels, probs))
    f1 = float(f1_score(data.labels, (probs >= threshold).astype(int), zero_division=0))
    return pr_auc, f1


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
def _serving_artifact_check(metrics_path: Path, serving: dict[str, Any]) -> CheckResult:
    pipeline_file = serving.get("pipeline_file")
    if not pipeline_file:
        return CheckResult("serving_artifact", False, "metrics.json missing serving.pipeline_file")
    artifact_path = metrics_path.parent / str(pipeline_file)
    size = artifact_path.stat().st_size if artifact_path.exists() else 0
    detail = (
        f"{artifact_path.as_posix()} ({size:,} bytes)"
        if size > 0
        else f"missing or empty: {artifact_path}"
    )
    return CheckResult("serving_artifact", size > 0, detail)


def _sanity_floor_checks(
    candidate: dict[str, Any],
    label: str,
    cfg: dict[str, Any],
    data: EvalData | None,
    data_error: str,
) -> list[CheckResult]:
    checks = []
    for metric_key, cfg_key in (("roc_auc", "min_roc_auc"), ("recall", "min_recall")):
        actual, minimum = float(candidate[metric_key]), float(cfg[cfg_key])
        checks.append(
            CheckResult(
                f"min_{metric_key}",
                actual >= minimum,
                f"{label}.{metric_key} = {actual:.4f} (min >= {minimum:.4f})",
            )
        )
    if data is None:
        checks.append(CheckResult("min_pr_auc_skill", False, data_error))
        return checks
    checks.append(_pr_auc_skill_check(float(candidate["pr_auc"]), label, cfg, data.prevalence))
    return checks


def _pr_auc_skill_check(
    pr_auc: float, label: str, cfg: dict[str, Any], prevalence: float
) -> CheckResult:
    """PR-AUC skill over a random classifier: (PR-AUC - p) / (1 - p)."""
    if prevalence >= 1.0:
        return CheckResult(
            "min_pr_auc_skill", False,
            "evaluation split contains a single class (prevalence >= 1); PR-AUC skill is undefined",
        )
    minimum = float(cfg["min_pr_auc_skill"])
    skill = (pr_auc - prevalence) / (1.0 - prevalence)
    floor = prevalence + minimum * (1.0 - prevalence)
    return CheckResult(
        "min_pr_auc_skill",
        skill >= minimum,
        f"{label}.pr_auc = {pr_auc:.4f}, prevalence p = {prevalence:.4f}, skill = {skill:.4f} "
        f"(min >= {minimum:.2f}, i.e. PR-AUC >= {floor:.4f})",
    )


def _baseline_checks(
    report: dict[str, Any], candidate: dict[str, Any], serving_model: str, split: str
) -> list[CheckResult]:
    base_split = _extract_split_metrics(report, BASELINE_MODEL_NAME, split)
    return [
        CheckResult(
            f"beat_baseline_{metric_key}",
            float(candidate[metric_key]) >= float(base_split[metric_key]),
            f"{serving_model} {float(candidate[metric_key]):.4f} vs "
            f"{BASELINE_MODEL_NAME} {float(base_split[metric_key]):.4f}",
        )
        for metric_key in ("pr_auc", "f1")
    ]


def _champion_paths(champion_dir: Path | None) -> tuple[Path, Path] | str:
    """(onnx, metrics) of the champion, or a reason string when unusable."""
    if champion_dir is None:
        return "no champion provided (first training run)"
    metrics_path = champion_dir / "metrics.json"
    if not metrics_path.exists():
        return f"champion directory is missing metrics.json: {champion_dir}"
    serving = (_load_json(metrics_path).get("serving") or {})
    onnx_path = champion_dir / str(serving.get("pipeline_file") or "fraud_pipeline.onnx")
    if not onnx_path.exists():
        return f"champion directory is missing {onnx_path.name}: {champion_dir}"
    return onnx_path, metrics_path


def _champion_checks(
    report: dict[str, Any],
    metrics_path: Path,
    champion_dir: Path | None,
    data: EvalData | None,
    data_error: str,
    max_drop: float,
) -> list[CheckResult]:
    skip = lambda reason: [  # noqa: E731
        CheckResult("champion_comparison", True, f"champion comparison skipped: {reason}")
    ]
    paths = _champion_paths(champion_dir)
    if isinstance(paths, str):
        return skip(paths)
    champ_onnx, champ_metrics = paths
    champ_report = _load_json(champ_metrics)
    if _feature_columns(champ_report) != _feature_columns(report):
        return skip("feature_columns differ from the champion (schema change)")
    if data is None:
        return [CheckResult("champion_comparison", False, data_error)]

    serving, champ_serving = report.get("serving") or {}, champ_report.get("serving") or {}
    new_onnx = metrics_path.parent / str(serving.get("pipeline_file"))
    new_scores = _score_pipeline(
        new_onnx, float(serving.get("threshold", DEFAULT_SERVING_THRESHOLD)), data
    )
    old_scores = _score_pipeline(
        champ_onnx, float(champ_serving.get("threshold", DEFAULT_SERVING_THRESHOLD)), data
    )
    return [
        CheckResult(
            f"champion_{name}",
            new - old >= -max_drop,
            f"challenger {new:.4f} vs champion {old:.4f} "
            f"(delta {new - old:+.4f}, allowed >= {-max_drop:+.4f})",
        )
        for name, new, old in zip(("pr_auc", "f1"), new_scores, old_scores)
    ]


def evaluate_gate(
    metrics_path: Path = DEFAULT_METRICS_PATH,
    *,
    champion_dir: Path | None = None,
    processed_dir: Path | None = None,
    params_file: Path | None = DEFAULT_PARAMS_FILE,
    overrides: dict[str, Any] | None = None,
) -> tuple[bool, list[CheckResult]]:
    """Run all quality gate checks and return ``(passed, checks)``."""
    cfg = {
        **load_gate_params(params_file, missing_ok=(params_file == DEFAULT_PARAMS_FILE)),
        **{k: v for k, v in (overrides or {}).items() if v is not None},
    }
    split = str(cfg["split"])
    report = _load_json(metrics_path)
    serving = report.get("serving") or {}
    serving_model = str(serving.get("model_name") or "lightgbm")
    candidate = _extract_split_metrics(report, serving_model, split)

    data: EvalData | None = None
    data_error = ""
    data_dir = processed_dir or Path(str(report.get("processed_dir") or "data/processed"))
    try:
        data = load_eval_data(data_dir, split, _feature_columns(report))
    except (FileNotFoundError, ValueError) as exc:
        data_error = str(exc)

    checks = [_serving_artifact_check(metrics_path, serving)]
    checks += _sanity_floor_checks(candidate, f"{serving_model}.{split}", cfg, data, data_error)
    if bool(cfg.get("beat_baseline", True)) and BASELINE_MODEL_NAME in (report.get("metrics") or {}):
        checks += _baseline_checks(report, candidate, serving_model, split)
    checks += _champion_checks(
        report, metrics_path, champion_dir, data, data_error, float(cfg["max_regression"])
    )
    return all(c.passed for c in checks), checks


def format_gate_report(passed: bool, checks: list[CheckResult]) -> str:
    """Format gate results as a Markdown-friendly summary."""
    verdict = "PASSED" if passed else "FAILED"
    lines = [
        f"## Model Quality Gate: {verdict}",
        "",
        "| Status | Check | Detail |",
        "| :--- | :--- | :--- |",
    ]
    for item in checks:
        badge = "PASS" if item.passed else "FAIL"
        lines.append(f"| **{badge}** | `{item.name}` | {item.detail} |")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate trained model metrics and ONNX artifact before promotion."
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=DEFAULT_METRICS_PATH,
        help="Path to candidate metrics.json (default: models/metrics.json).",
    )
    parser.add_argument(
        "--champion-dir",
        type=Path,
        default=None,
        help="Directory with the previous production fraud_pipeline.onnx + metrics.json.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Processed data directory (default: 'processed_dir' from the candidate metrics.json).",
    )
    parser.add_argument(
        "--params-file",
        type=Path,
        default=DEFAULT_PARAMS_FILE,
        help="Path to params.yaml containing the 'gate' section.",
    )
    parser.add_argument("--split", default=None, help="Evaluation split to check (default: test).")
    parser.add_argument("--min-roc-auc", type=float, default=None, help="Minimum ROC-AUC.")
    parser.add_argument("--min-recall", type=float, default=None, help="Minimum recall.")
    parser.add_argument(
        "--min-pr-auc-skill",
        type=float,
        default=None,
        help="Minimum PR-AUC skill: (PR-AUC - p) / (1 - p), p = fraud prevalence of the split.",
    )
    parser.add_argument(
        "--max-regression",
        type=float,
        default=None,
        help="Maximum allowed PR-AUC / F1 drop vs the champion model.",
    )
    parser.add_argument(
        "--no-beat-baseline",
        action="store_true",
        help="Disable comparison against the Logistic Regression baseline.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    overrides = {
        "split": args.split,
        "min_roc_auc": args.min_roc_auc,
        "min_recall": args.min_recall,
        "min_pr_auc_skill": args.min_pr_auc_skill,
        "max_regression": args.max_regression,
        "beat_baseline": False if args.no_beat_baseline else None,
    }
    try:
        passed, checks = evaluate_gate(
            args.metrics,
            champion_dir=args.champion_dir,
            processed_dir=args.processed_dir,
            params_file=args.params_file,
            overrides=overrides,
        )
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"## Model Quality Gate: ERROR\n\n{exc}", file=sys.stderr)
        return 1

    print(format_gate_report(passed, checks))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
