"""Model quality gate for Continuous Training (CT).

Validates a newly trained model report (``models/metrics.json``) and its ONNX
serving artifact before promoting the model to DVC remote / cloud storage:

1. Serving ONNX pipeline exists on disk and is non-empty.
2. Serving model test metrics meet minimum thresholds (ROC-AUC, PR-AUC,
   precision, recall, F1).
3. Serving model beats or matches the internal Logistic Regression baseline on
   PR-AUC and F1 (optional, enabled by default).
4. Serving model does not regress beyond ``max_regression`` compared with the
   previous production ``metrics.json`` when ``--baseline-metrics`` is supplied.

Exits with code 0 when all checks pass, or code 1 when any check fails.

Usage:
    python -m src.gate
    python -m src.gate --metrics models/metrics.json --baseline-metrics prev_metrics.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_METRICS_PATH = Path("models/metrics.json")
DEFAULT_PARAMS_FILE = Path("params.yaml")
BASELINE_MODEL_NAME = "logistic_regression"

DEFAULT_GATE_CONFIG: dict[str, Any] = {
    "split": "test",
    "min_roc_auc": 0.98,
    "min_pr_auc": 0.98,
    "min_recall": 0.95,
    "min_precision": 0.95,
    "min_f1": 0.95,
    "beat_baseline": True,
    "max_regression": 0.005,
}

THRESHOLD_METRIC_MAP = (
    ("roc_auc", "min_roc_auc"),
    ("pr_auc", "min_pr_auc"),
    ("precision", "min_precision"),
    ("recall", "min_recall"),
    ("f1", "min_f1"),
)
REGRESSION_METRICS = ("pr_auc", "recall", "f1")


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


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


def evaluate_gate(
    metrics_path: Path = DEFAULT_METRICS_PATH,
    *,
    baseline_metrics_path: Path | None = None,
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
    pipeline_file = serving.get("pipeline_file")

    checks: list[CheckResult] = []

    # 1. ONNX serving artifact exists and is non-empty
    if not pipeline_file:
        checks.append(CheckResult("serving_artifact", False, "metrics.json missing serving.pipeline_file"))
    else:
        artifact_path = metrics_path.parent / str(pipeline_file)
        size = artifact_path.stat().st_size if artifact_path.exists() else 0
        checks.append(
            CheckResult(
                "serving_artifact",
                size > 0,
                f"{artifact_path.as_posix()} ({size:,} bytes)" if size > 0 else f"missing or empty: {artifact_path}",
            )
        )

    candidate = _extract_split_metrics(report, serving_model, split)

    # 2. Absolute minimum metric thresholds
    for metric_key, cfg_key in THRESHOLD_METRIC_MAP:
        actual = float(candidate[metric_key])
        minimum = float(cfg[cfg_key])
        checks.append(
            CheckResult(
                f"min_{metric_key}",
                actual >= minimum,
                f"{serving_model}.{split}.{metric_key} = {actual:.4f} (min >= {minimum:.4f})",
            )
        )

    # 3. Beats internal baseline model (Logistic Regression)
    if bool(cfg.get("beat_baseline", True)) and BASELINE_MODEL_NAME in (report.get("metrics") or {}):
        base_split = _extract_split_metrics(report, BASELINE_MODEL_NAME, split)
        for metric_key in ("pr_auc", "f1"):
            cand_val = float(candidate[metric_key])
            base_val = float(base_split[metric_key])
            checks.append(
                CheckResult(
                    f"beat_baseline_{metric_key}",
                    cand_val >= base_val,
                    f"{serving_model} {cand_val:.4f} vs {BASELINE_MODEL_NAME} {base_val:.4f}",
                )
            )

    # 4. Non-regression vs previous champion metrics.json (if provided and exists)
    if baseline_metrics_path is not None and baseline_metrics_path.exists():
        prev_report = _load_json(baseline_metrics_path)
        prev_serving = str((prev_report.get("serving") or {}).get("model_name") or serving_model)
        prev_metrics = _extract_split_metrics(prev_report, prev_serving, split)
        max_drop = float(cfg["max_regression"])
        for metric_key in REGRESSION_METRICS:
            cand_val = float(candidate[metric_key])
            prev_val = float(prev_metrics[metric_key])
            delta = cand_val - prev_val
            checks.append(
                CheckResult(
                    f"non_regression_{metric_key}",
                    delta >= -max_drop,
                    f"new {cand_val:.4f} vs prev {prev_val:.4f} (delta {delta:+.4f}, allowed >= {-max_drop:+.4f})",
                )
            )

    passed = all(c.passed for c in checks)
    return passed, checks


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
        "--baseline-metrics",
        type=Path,
        default=None,
        help="Optional path to previous production metrics.json for non-regression checks.",
    )
    parser.add_argument(
        "--params-file",
        type=Path,
        default=DEFAULT_PARAMS_FILE,
        help="Path to params.yaml containing the 'gate' section.",
    )
    parser.add_argument("--split", default=None, help="Evaluation split to check (default: test).")
    parser.add_argument("--min-roc-auc", type=float, default=None, help="Minimum ROC-AUC.")
    parser.add_argument("--min-pr-auc", type=float, default=None, help="Minimum PR-AUC.")
    parser.add_argument("--min-recall", type=float, default=None, help="Minimum recall.")
    parser.add_argument("--min-precision", type=float, default=None, help="Minimum precision.")
    parser.add_argument("--min-f1", type=float, default=None, help="Minimum F1 score.")
    parser.add_argument(
        "--max-regression",
        type=float,
        default=None,
        help="Maximum allowed metric drop vs previous production model.",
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
        "min_pr_auc": args.min_pr_auc,
        "min_recall": args.min_recall,
        "min_precision": args.min_precision,
        "min_f1": args.min_f1,
        "max_regression": args.max_regression,
        "beat_baseline": False if args.no_beat_baseline else None,
    }
    try:
        passed, checks = evaluate_gate(
            args.metrics,
            baseline_metrics_path=args.baseline_metrics,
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
