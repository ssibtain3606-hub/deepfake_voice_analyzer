"""Shared utilities: seeding, logging, device selection, and diagnostic plots."""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Sequence

import matplotlib

# Use a non-interactive backend so plotting works cleanly on headless servers / CI.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def setup_logging(level: int = logging.INFO, name: str | None = None) -> logging.Logger:
    """Configure root logging with a concise timestamped format and return a logger."""
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    else:
        root_logger.setLevel(level)
    return logging.getLogger(name or "deepfake_voice_analyzer")


def seed_everything(seed: int = 42) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # Deterministic algorithms improve reproducibility at a slight speed cost on GPU.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_pref: str = "auto") -> torch.device:
    """Resolve the PyTorch compute device from a config preference string."""
    pref = device_pref.lower().strip()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref == "cuda" and not torch.cuda.is_available():
        logging.getLogger(__name__).warning("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    if pref == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        logging.getLogger(__name__).warning("MPS requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(pref)


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if missing and return its ``Path``."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def plot_training_curves(
    history: dict[str, Sequence[float]],
    save_path: str | Path,
) -> Path:
    """Save side-by-side loss and accuracy curves for train and validation splits."""
    output_path = Path(save_path)
    ensure_dir(output_path.parent)

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Loss subplot
    axes[0].plot(epochs, history["train_loss"], marker="o", markersize=4, label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], marker="s", markersize=4, label="Val Loss")
    axes[0].set_title("Loss over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    # Accuracy subplot
    axes[1].plot(epochs, history["train_acc"], marker="o", markersize=4, label="Train Acc")
    axes[1].plot(epochs, history["val_acc"], marker="s", markersize=4, label="Val Acc")
    axes[1].set_title("Accuracy over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.suptitle("Training History — Deep Fake Voice Analyzer", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    save_path: str | Path,
    title: str = "Confusion Matrix",
) -> Path:
    """Plot and save a labelled confusion matrix with raw counts and row percentages."""
    output_path = Path(save_path)
    ensure_dir(output_path.parent)

    cm = np.asarray(cm)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted Label",
        ylabel="True Label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text_color = "white" if cm[i, j] > thresh else "black"
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({cm_norm[i, j] * 100:.1f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=11,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_roc_curve(
    fpr: np.ndarray,
    tpr: np.ndarray,
    roc_auc: float,
    eer: float,
    save_path: str | Path,
    title: str = "ROC Curve",
) -> Path:
    """Plot and save the ROC curve annotated with ROC-AUC and Equal Error Rate (EER)."""
    output_path = Path(save_path)
    ensure_dir(output_path.parent)

    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    ax.plot(fpr, tpr, color="#1f77b4", lw=2.2, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="#888888", lw=1.2, linestyle="--", label="Random Chance")

    # Mark the Equal Error Rate point where FPR ≈ FNR (= 1 - TPR).
    fnr = 1.0 - tpr
    eer_idx = int(np.nanargmin(np.abs(fpr - fnr)))
    ax.scatter(
        [fpr[eer_idx]],
        [tpr[eer_idx]],
        color="#d62728",
        s=70,
        zorder=5,
        label=f"EER = {eer * 100:.2f}%",
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate (Real flagged as Fake)")
    ax.set_ylabel("True Positive Rate (Fake correctly detected)")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path
