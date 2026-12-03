"""Visualize learning curves (loss + PR-AUC per epoch) to check overfitting.

- LightGBM: per-boosting-round curves recorded during training
  (``evals_result_`` of models/lightgbm.pkl, produced by ``python -m src.train``).
- Logistic Regression: the saved baseline is solved with lbfgs and has no
  epochs, so an equivalent logistic model (SGD, log-loss) is trained here epoch
  by epoch on the same data to get comparable curves.

Usage (from the repo root):
    python -m tests.visualize_training
    python -m tests.visualize_training --epochs 30 --output reports/figures/learning_curves.png
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: render to file, no GUI window

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import SGDClassifier  # noqa: E402
from sklearn.metrics import average_precision_score, log_loss  # noqa: E402

from src.train import DEFAULT_PROCESSED_DIR, DEFAULT_SEED, load_all_splits  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_MODELS_DIR = Path("models")
DEFAULT_OUTPUT = Path("reports/figures/learning_curves.png")
DEFAULT_EPOCHS = 20
SGD_ALPHA = 1e-4
LOSS_KEY = "binary_logloss"
METRIC_KEY = "average_precision"
# Valid loss rising more than this fraction above its minimum => overfitting.
OVERFIT_RISE_TOLERANCE = 0.05
# Valid loss exceeding train loss by more than this fraction AND by more than
# MIN_ABS_GAP => large gap. The absolute floor avoids false alarms when both
# losses are tiny (e.g. 0.0016 vs 0.0004 is 4x but practically identical).
GAP_TOLERANCE = 0.10
MIN_ABS_GAP = 0.01

Curves = dict[str, dict[str, list[float]]]  # {"train"|"valid": {metric: values}}


@dataclass(frozen=True)
class OverfitReport:
    best_epoch: int
    total_epochs: int
    final_train_loss: float
    final_valid_loss: float
    best_valid_loss: float
    generalization_gap: float
    valid_loss_rise: float
    is_overfitting: bool
    verdict: str


# --------------------------------------------------------------------------- #
# Curve collection
# --------------------------------------------------------------------------- #
def load_lightgbm_curves(model_path: Path) -> Curves:
    """Read train/valid curves stored on the fitted LGBMClassifier."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"{model_path} not found. Train first: python -m src.train"
        )
    with model_path.open("rb") as f:
        model = pickle.load(f)  # trusted artifact produced by src.train
    history = getattr(model, "evals_result_", None) or {}
    missing = [s for s in ("train", "valid") if LOSS_KEY not in history.get(s, {})]
    if missing:
        raise ValueError(
            f"Model is missing training history for {missing}. "
            "Retrain with the latest version of src.train."
        )
    return {
        split: {key: list(map(float, values)) for key, values in history[split].items()}
        for split in ("train", "valid")
    }


def _score(model: SGDClassifier, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    proba = model.predict_proba(X)[:, 1]
    return {
        LOSS_KEY: float(log_loss(y, proba, labels=[0, 1])),
        METRIC_KEY: float(average_precision_score(y, proba)),
    }


def train_logistic_sgd_curves(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    epochs: int = DEFAULT_EPOCHS,
    seed: int = DEFAULT_SEED,
) -> Curves:
    """Train a logistic model with SGD and record loss/PR-AUC after every epoch."""
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    rng = np.random.default_rng(seed)
    model = SGDClassifier(loss="log_loss", alpha=SGD_ALPHA, random_state=seed)
    classes = np.array([0, 1])
    epoch_scores = []
    for _ in range(epochs):
        order = rng.permutation(len(y_train))
        model.partial_fit(X_train.iloc[order], y_train.iloc[order], classes=classes)
        epoch_scores.append(
            {"train": _score(model, X_train, y_train), "valid": _score(model, X_valid, y_valid)}
        )
    return {
        split: {key: [s[split][key] for s in epoch_scores] for key in (LOSS_KEY, METRIC_KEY)}
        for split in ("train", "valid")
    }


# --------------------------------------------------------------------------- #
# Diagnosis
# --------------------------------------------------------------------------- #
def diagnose_overfitting(curves: Curves) -> OverfitReport:
    """Compare train and valid loss to decide whether the model overfits."""
    train_loss = np.asarray(curves["train"][LOSS_KEY])
    valid_loss = np.asarray(curves["valid"][LOSS_KEY])
    if len(train_loss) == 0 or len(train_loss) != len(valid_loss):
        raise ValueError("Train and valid curves must be non-empty and of equal length")

    best_idx = int(np.argmin(valid_loss))
    best_valid = float(valid_loss[best_idx])
    final_train, final_valid = float(train_loss[-1]), float(valid_loss[-1])
    eps = 1e-12
    rise = (final_valid - best_valid) / max(best_valid, eps)
    gap = (final_valid - final_train) / max(final_train, eps)

    keeps_rising = rise > OVERFIT_RISE_TOLERANCE
    large_gap = gap > GAP_TOLERANCE and (final_valid - final_train) > MIN_ABS_GAP
    if keeps_rising and large_gap:
        verdict = "Overfitting: valid loss rises after the best epoch and diverges from train loss."
    elif keeps_rising:
        verdict = "Signs of overfitting: valid loss rises after the best epoch."
    elif large_gap:
        verdict = "Large train/valid gap, needs further monitoring."
    else:
        verdict = "No overfitting: train and valid loss track closely."

    return OverfitReport(
        best_epoch=best_idx + 1,
        total_epochs=len(valid_loss),
        final_train_loss=final_train,
        final_valid_loss=final_valid,
        best_valid_loss=best_valid,
        generalization_gap=float(gap),
        valid_loss_rise=float(rise),
        is_overfitting=keeps_rising,
        verdict=verdict,
    )


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def _plot_panel(ax: plt.Axes, curves: Curves, key: str, best_epoch: int, title: str) -> None:
    for split, style in (("train", "-"), ("valid", "--")):
        values = curves[split][key]
        ax.plot(range(1, len(values) + 1), values, style, label=split)
    ax.axvline(best_epoch, color="grey", linestyle=":", label=f"best epoch = {best_epoch}")
    ax.set_title(title)
    ax.set_xlabel("epoch / boosting round")
    ax.grid(alpha=0.3)
    ax.legend()


def plot_learning_curves(
    all_curves: dict[str, Curves],
    reports: dict[str, OverfitReport],
    output_path: Path,
) -> Path:
    """One row per model: loss on the left, PR-AUC on the right."""
    fig, axes = plt.subplots(
        len(all_curves), 2, figsize=(12, 4 * len(all_curves)), squeeze=False
    )
    for row, (name, curves) in enumerate(all_curves.items()):
        report = reports[name]
        _plot_panel(axes[row][0], curves, LOSS_KEY, report.best_epoch, f"{name}: log loss")
        axes[row][0].set_yscale("log")  # keeps the small late-epoch gap visible
        _plot_panel(axes[row][1], curves, METRIC_KEY, report.best_epoch, f"{name}: PR-AUC")
        axes[row][0].text(
            0.02, -0.28, report.verdict, transform=axes[row][0].transAxes, fontsize=9
        )
    fig.suptitle("Learning curves: train vs valid")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return output_path


def load_confusion_matrices(metrics_path: Path, split: str = "test") -> dict[str, np.ndarray]:
    """Read 2x2 matrices [[tn, fp], [fn, tp]] per model from models/metrics.json."""
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"{metrics_path} not found. Train first: python -m src.train"
        )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))["metrics"]
    matrices = {}
    for name, by_split in metrics.items():
        if split not in by_split:
            raise ValueError(f"metrics.json has no '{split}' split for model {name}")
        cm = by_split[split]["confusion_matrix"]
        matrices[name] = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    return matrices


def plot_confusion_matrices(
    matrices: dict[str, np.ndarray], output_path: Path, split: str = "test"
) -> Path:
    """Heatmap per model showing sample counts only."""
    labels = ["legit", "fraud"]
    fig, axes = plt.subplots(1, len(matrices), figsize=(5 * len(matrices), 4.5), squeeze=False)
    for ax, (name, cm) in zip(axes[0], matrices.items()):
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(int(cm.max()), 1))
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > cm.max() / 2 else "black"
                ax.text(j, i, f"{cm[i, j]:,}",
                        ha="center", va="center", color=color, fontsize=12)
        ax.set_xticks([0, 1], labels=labels)
        ax.set_yticks([0, 1], labels=labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{name} ({split})")
    fig.suptitle("Confusion matrices (sample counts)")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return output_path


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def run_visualization(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    output_path: Path = DEFAULT_OUTPUT,
    epochs: int = DEFAULT_EPOCHS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    splits, _ = load_all_splits(processed_dir)
    X_train, y_train = splits["train"]
    X_valid, y_valid = splits["valid"]

    logger.info("Reading LightGBM curves from %s", models_dir / "lightgbm.pkl")
    lightgbm_curves = load_lightgbm_curves(models_dir / "lightgbm.pkl")
    logger.info("Training Logistic (SGD) for %d epochs to collect curves...", epochs)
    logistic_curves = train_logistic_sgd_curves(
        X_train, y_train, X_valid, y_valid, epochs, seed
    )

    all_curves = {"logistic_regression_sgd": logistic_curves, "lightgbm": lightgbm_curves}
    reports = {name: diagnose_overfitting(c) for name, c in all_curves.items()}
    figure = plot_learning_curves(all_curves, reports, output_path)
    cm_figure = plot_confusion_matrices(
        load_confusion_matrices(models_dir / "metrics.json"),
        output_path.with_name("confusion_matrices.png"),
    )

    summary = {
        "figure": str(figure.as_posix()),
        "confusion_matrix_figure": str(cm_figure.as_posix()),
        "overfit_reports": {name: asdict(r) for name, r in reports.items()},
        "curves": all_curves,
    }
    summary_path = output_path.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return {**summary, "summary": str(summary_path.as_posix())}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot learning curves to check for overfitting.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="Output PNG path. A JSON summary is saved next to it.")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS,
                        help="Number of epochs for Logistic (SGD).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    result = run_visualization(
        args.processed_dir, args.models_dir, args.output, args.epochs, args.seed
    )
    for name, report in result["overfit_reports"].items():
        logger.info(
            "%s: best epoch %d/%d, train loss %.4f, valid loss %.4f. %s",
            name, report["best_epoch"], report["total_epochs"],
            report["final_train_loss"], report["final_valid_loss"], report["verdict"],
        )
    logger.info("Saved figure: %s", result["figure"])
    logger.info("Saved confusion matrices: %s", result["confusion_matrix_figure"])
    logger.info("Saved summary: %s", result["summary"])


if __name__ == "__main__":
    main()
