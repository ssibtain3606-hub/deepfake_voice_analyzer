"""Compact 2D CNN architecture for audio deepfake (spoof vs. bonafide) detection."""

from __future__ import annotations

from typing import Any, Sequence

import torch
from torch import nn


class ConvBlock(nn.Module):
    """Standard convolutional block: Conv2d -> BatchNorm -> ReLU -> MaxPool2d."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,  # BatchNorm2d already includes a learnable shift parameter.
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DeepfakeVoiceCNN(nn.Module):
    """Lightweight 4-block CNN outputting a single logit for binary classification.

    Works seamlessly with both log-Mel spectrograms ``(B, 1, 128, T)`` and MFCCs
    ``(B, 1, 40, T)`` because ``AdaptiveAvgPool2d((1, 1))`` collapses spatial
    dimensions before the linear classifier.

    With default channels ``[16, 32, 64, 128]``, the model has 97,521 parameters
    (well under 1M), keeping training fast and overfitting manageable.
    """

    def __init__(
        self,
        in_channels: int = 1,
        channels: Sequence[int] = (16, 32, 64, 128),
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError(f"Expected 4 channel sizes for the 4 conv blocks, got {len(channels)}.")

        layers: list[nn.Module] = []
        current_in = in_channels
        for out_ch in channels:
            layers.append(ConvBlock(current_in, int(out_ch)))
            current_in = int(out_ch)

        self.features = nn.Sequential(*layers)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=float(dropout))
        self.classifier = nn.Linear(current_in, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw binary logits of shape ``(batch_size,)``."""
        x = self.features(x)
        x = self.global_pool(x)
        x = torch.flatten(x, start_dim=1)
        x = self.dropout(x)
        logits = self.classifier(x).squeeze(-1)
        return logits


def build_model(config: dict[str, Any]) -> DeepfakeVoiceCNN:
    """Instantiate ``DeepfakeVoiceCNN`` from the ``model`` section of config.yaml."""
    model_cfg = config["model"]
    return DeepfakeVoiceCNN(
        in_channels=int(model_cfg.get("in_channels", 1)),
        channels=tuple(int(c) for c in model_cfg.get("channels", (16, 32, 64, 128))),
        dropout=float(model_cfg.get("dropout", 0.4)),
    )


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Return the number of (trainable) parameters in a PyTorch module."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())
