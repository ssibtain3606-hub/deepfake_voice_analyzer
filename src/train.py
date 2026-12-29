"""Training script for the Deep Fake Voice Analyzer CNN.

Example usage:
    python -m src.train --config config.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from src.config import load_config, resolve_path
from src.data.dataset import compute_pos_weight, create_dataloader
from src.models.cnn import build_model, count_parameters
from src.utils import ensure_dir, get_device, plot_training_curves, seed_everything, setup_logging

logger = logging.getLogger(__name__)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip_norm: float | None = 1.0,
    log_interval: int = 50,
    threshold: float = 0.5,
) -> tuple[float, float]:
    """Run one training epoch and return ``(avg_loss, accuracy)``."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for step, (features, labels) in enumerate(loader, start=1):
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(features)
        loss = criterion(logits, labels)
        loss.backward()

        if grad_clip_norm is not None and grad_clip_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)

        optimizer.step()

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        probs = torch.sigmoid(logits)
        preds = (probs >= threshold).float()
        correct += int((preds == labels).sum().item())
        total += batch_size

        if log_interval > 0 and step % log_interval == 0:
            logger.info(
                "  batch %4d/%4d | running_loss=%.4f | running_acc=%.4f",
                step,
                len(loader),
                running_loss / total,
                correct / total,
            )

    avg_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
) -> tuple[float, float]:
    """Run one validation epoch and return ``(avg_loss, accuracy)``."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for features, labels in loader:
        features = features.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(features)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        running_loss += float(loss.item()) * batch_size
        probs = torch.sigmoid(logits)
        preds = (probs >= threshold).float()
        correct += int((preds == labels).sum().item())
        total += batch_size

    avg_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_loss: float,
    val_acc: float,
    config: dict[str, Any],
) -> None:
    """Save the best model weights together with training metadata and config snapshot."""
    ensure_dir(path.parent)
    payload = {
        "epoch": epoch,
        "val_loss": float(val_loss),
        "val_acc": float(val_acc),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
    }
    torch.save(payload, path)


def train(config: dict[str, Any]) -> dict[str, list[float]]:
    """Execute the full training loop with early stopping and checkpoint saving."""
    seed = int(config["project"]["seed"])
    seed_everything(seed)

    device = get_device(config["project"].get("device", "auto"))
    logger.info("Using compute device: %s | seed=%d", device, seed)

    paths_cfg = config["paths"]
    train_cfg = config["training"]
    batch_size = int(train_cfg["batch_size"])
    threshold = float(config.get("evaluation", {}).get("threshold", 0.5))

    train_loader, train_df = create_dataloader(
        csv_path=resolve_path(paths_cfg["train_csv"]),
        config=config,
        batch_size=batch_size,
        is_train=True,
    )
    val_loader, val_df = create_dataloader(
        csv_path=resolve_path(paths_cfg["val_csv"]),
        config=config,
        batch_size=batch_size,
        is_train=False,
    )
    logger.info(
        "Loaded splits | train=%d samples | val=%d samples | feature_type=%s",
        len(train_df),
        len(val_df),
        config["features"]["feature_type"],
    )

    model = build_model(config).to(device)
    n_params = count_parameters(model)
    logger.info("Initialized DeepfakeVoiceCNN with %s trainable parameters.", f"{n_params:,}")

    # Class imbalance handling via BCEWithLogitsLoss pos_weight.
    cfg_pos_weight = train_cfg.get("pos_weight")
    pos_weight_val = float(cfg_pos_weight) if cfg_pos_weight is not None else compute_pos_weight(train_df)
    pos_weight_tensor = torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

    optimizer = AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(train_cfg.get("lr_scheduler_factor", 0.5)),
        patience=int(train_cfg.get("lr_scheduler_patience", 3)),
        min_lr=float(train_cfg.get("lr_scheduler_min_lr", 1e-6)),
    )

    epochs = int(train_cfg["epochs"])
    early_stop_patience = int(train_cfg.get("early_stopping_patience", 7))
    raw_grad_clip = train_cfg.get("grad_clip_norm", 1.0)
    grad_clip_norm: float | None = float(raw_grad_clip) if raw_grad_clip is not None else None
    log_interval = int(train_cfg.get("log_interval", 50))
    best_model_path = resolve_path(paths_cfg["best_model_path"])

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "lr": [],
    }

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        current_lr = float(optimizer.param_groups[0]["lr"])
        logger.info("Epoch %d/%d | lr=%.6f", epoch, epochs, current_lr)

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            grad_clip_norm=grad_clip_norm,
            log_interval=log_interval,
            threshold=threshold,
        )
        val_loss, val_acc = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            threshold=threshold,
        )

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        logger.info(
            "Epoch %d/%d summary | train_loss=%.4f | train_acc=%.4f | val_loss=%.4f | val_acc=%.4f",
            epoch,
            epochs,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            save_checkpoint(
                path=best_model_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                val_loss=val_loss,
                val_acc=val_acc,
                config=config,
            )
            logger.info("Saved new best checkpoint to %s (val_loss=%.4f)", best_model_path, val_loss)
        else:
            epochs_without_improvement += 1
            logger.info(
                "No val_loss improvement for %d/%d epoch(s).",
                epochs_without_improvement,
                early_stop_patience,
            )
            if epochs_without_improvement >= early_stop_patience:
                logger.info("Early stopping triggered at epoch %d.", epoch)
                break

    figures_dir = resolve_path(paths_cfg["figures_dir"])
    curves_path = plot_training_curves(history, save_path=figures_dir / "training_curves.png")
    logger.info("Saved training curves to %s", curves_path)

    history_path = resolve_path(paths_cfg.get("history_path", "reports/training_history.csv"))
    ensure_dir(history_path.parent)
    pd.DataFrame(history).to_csv(history_path, index_label="epoch")
    logger.info("Saved training history CSV to %s", history_path)

    return history


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for model training."""
    parser = argparse.ArgumentParser(description="Train the Deep Fake Voice Analyzer CNN.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    return parser


def main() -> None:
    """CLI entry point for training."""
    setup_logging()
    args = build_arg_parser().parse_args()
    config = load_config(args.config)
    train(config)


if __name__ == "__main__":
    main()
