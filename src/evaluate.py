"""Model evaluation: accuracy, precision, recall, F1, ROC-AUC, EER, and cross-dataset tests.

Example usage:
    python -m src.evaluate --config config.yaml
    python -m src.evaluate --config config.yaml --secondary-csv data/splits/in_the_wild_test.csv --secondary-name "In-the-Wild"
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch import nn
from torch.utils.data import DataLoader

from src.config import load_config, resolve_path
from src.data.dataset import create_dataloader
from src.models.cnn import build_model
from src.utils import (
    ensure_dir,
    get_device,
    plot_confusion_matrix,
    plot_roc_curve,
    setup_logging,
)

logger = logging.getLogger(__name__)


def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> tuple[float, float]:
    """Compute Equal Error Rate (EER) and the corresponding score threshold.

    EER is the operating point where False Positive Rate (real flagged as fake)
    equals False Negative Rate (fake missed as real). Lower is better.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1.0 - tpr
    diff = np.abs(fpr - fnr)
    idx = int(np.nanargmin(diff))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    threshold = (
        float(thresholds[idx])
        if idx < len(thresholds) and np.isfinite(thresholds[idx])
        else 0.5
    )
    return eer, threshold


def compute_classification_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute standard binary classification and anti-spoofing metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_probs = np.asarray(y_probs, dtype=float)
    y_pred = (y_probs >= threshold).astype(int)

    metrics: dict[str, Any] = {
        "n_samples": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }

    if len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_probs))
        eer, eer_threshold = compute_eer(y_true, y_probs)
        metrics["eer"] = eer
        metrics["eer_threshold"] = eer_threshold
    else:
        logger.warning("Only one class present in evaluation split; ROC-AUC and EER are undefined.")
        metrics["roc_auc"] = None
        metrics["eer"] = None
        metrics["eer_threshold"] = None

    return metrics


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference over a DataLoader and return ``(y_true, fake_probabilities)``."""
    model.eval()
    all_labels: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for features, labels in loader:
        features = features.to(device, non_blocking=True)
        logits = model(features)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.numpy().astype(int))

    return np.concatenate(all_labels), np.concatenate(all_probs)


def load_trained_model(
    checkpoint_path: str | Path,
    config: dict[str, Any],
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a trained ``DeepfakeVoiceCNN`` from a checkpoint file."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}. Train a model first with `python -m src.train`."
        )

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_config = checkpoint.get("config", config)
    model = build_model(model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, model_config


def evaluate_csv(
    model: nn.Module,
    csv_path: str | Path,
    config: dict[str, Any],
    device: torch.device,
    figures_dir: Path,
    dataset_tag: str = "test",
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate ``model`` on a CSV split, log metrics, and save ROC + confusion matrix."""
    batch_size = int(config.get("evaluation", {}).get("batch_size", 64))
    loader, df = create_dataloader(
        csv_path=csv_path,
        config=config,
        batch_size=batch_size,
        is_train=False,
    )

    y_true, y_probs = predict_loader(model=model, loader=loader, device=device)
    metrics = compute_classification_metrics(y_true, y_probs, threshold=threshold)
    metrics["dataset"] = dataset_tag
    metrics["csv_path"] = str(csv_path)

    eer_str = f"{metrics['eer'] * 100:.2f}%" if metrics["eer"] is not None else "N/A"
    auc_str = f"{metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "N/A"
    logger.info(
        "Evaluation [%s] | n=%d | acc=%.4f | prec=%.4f | rec=%.4f | f1=%.4f | AUC=%s | EER=%s",
        dataset_tag,
        len(df),
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1"],
        auc_str,
        eer_str,
    )

    safe_tag = dataset_tag.lower().replace(" ", "_").replace("-", "_")
    cm_filename = "confusion_matrix.png" if safe_tag == "test" else f"confusion_matrix_{safe_tag}.png"
    roc_filename = "roc_curve.png" if safe_tag == "test" else f"roc_curve_{safe_tag}.png"

    cm_path = plot_confusion_matrix(
        cm=np.array(metrics["confusion_matrix"]),
        class_names=["Real (0)", "Fake (1)"],
        save_path=figures_dir / cm_filename,
        title=f"Confusion Matrix — {dataset_tag}",
    )
    logger.info("Saved confusion matrix to %s", cm_path)

    if metrics["roc_auc"] is not None and metrics["eer"] is not None:
        fpr, tpr, _ = roc_curve(y_true, y_probs, pos_label=1)
        roc_path = plot_roc_curve(
            fpr=fpr,
            tpr=tpr,
            roc_auc=metrics["roc_auc"],
            eer=metrics["eer"],
            save_path=figures_dir / roc_filename,
            title=f"ROC Curve — {dataset_tag}",
        )
        logger.info("Saved ROC curve to %s", roc_path)

    return metrics


def evaluate_cross_dataset(
    checkpoint_path: str | Path,
    secondary_csv: str | Path,
    config: dict[str, Any],
    dataset_name: str = "Cross-Dataset",
    threshold: float | None = None,
) -> dict[str, Any]:
    """Evaluate a trained checkpoint on a second unseen dataset to measure generalization.

    Parameters
    ----------
    checkpoint_path:
        Path to ``best_model.pt``.
    secondary_csv:
        CSV file with ``filepath`` (or ``path``) and ``label`` (0=real, 1=fake) columns
        from another corpus such as Fake-or-Real, WaveFake, or In-the-Wild.
    config:
        Loaded YAML configuration dictionary.
    dataset_name:
        Label used in logs and saved figure filenames.
    threshold:
        Optional probability threshold (defaults to ``config['evaluation']['threshold']``).
    """
    device = get_device(config["project"].get("device", "auto"))
    model, model_config = load_trained_model(checkpoint_path, config=config, device=device)
    figures_dir = resolve_path(config["paths"]["figures_dir"])
    eval_threshold = (
        float(threshold)
        if threshold is not None
        else float(config.get("evaluation", {}).get("threshold", 0.5))
    )
    return evaluate_csv(
        model=model,
        csv_path=resolve_path(secondary_csv),
        config=model_config,
        device=device,
        figures_dir=figures_dir,
        dataset_tag=dataset_name,
        threshold=eval_threshold,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate Deep Fake Voice Analyzer.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint")
    parser.add_argument("--test-csv", type=str, default=None, help="Override primary test CSV")
    parser.add_argument(
        "--secondary-csv",
        type=str,
        default=None,
        help="Optional second dataset CSV for cross-dataset generalization testing",
    )
    parser.add_argument(
        "--secondary-name",
        type=str,
        default="Cross-Dataset",
        help="Display name for the secondary dataset",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Classification threshold for fake probability (default from config.yaml)",
    )
    return parser


def main() -> None:
    """CLI entry point for primary (and optional cross-dataset) evaluation."""
    setup_logging()
    args = build_arg_parser().parse_args()
    config = load_config(args.config)

    device = get_device(config["project"].get("device", "auto"))
    checkpoint_path = resolve_path(args.checkpoint or config["paths"]["best_model_path"])
    figures_dir = resolve_path(config["paths"]["figures_dir"])
    test_csv = resolve_path(args.test_csv or config["paths"]["test_csv"])
    threshold = (
        float(args.threshold)
        if args.threshold is not None
        else float(config.get("evaluation", {}).get("threshold", 0.5))
    )

    model, model_config = load_trained_model(checkpoint_path, config=config, device=device)

    results: dict[str, Any] = {
        "primary": evaluate_csv(
            model=model,
            csv_path=test_csv,
            config=model_config,
            device=device,
            figures_dir=figures_dir,
            dataset_tag="test",
            threshold=threshold,
        )
    }

    if args.secondary_csv:
        results["secondary"] = evaluate_cross_dataset(
            checkpoint_path=checkpoint_path,
            secondary_csv=args.secondary_csv,
            config=config,
            dataset_name=args.secondary_name,
            threshold=threshold,
        )

    metrics_path = figures_dir.parent / "evaluation_metrics.json"
    ensure_dir(metrics_path.parent)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    logger.info("Saved evaluation metrics JSON to %s", metrics_path)


if __name__ == "__main__":
    main()
