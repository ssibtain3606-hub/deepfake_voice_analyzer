"""Single-file inference module with model caching and sliding-window aggregation.

Public API:
    predict(path) -> {
        "label": "Likely Real" | "Likely AI-Generated",
        "confidence": float (0-100),
        "fake_probability": float (0-1),
    }

For longer recordings (> 4 seconds), audio is split into overlapping 4-second windows
and window-level fake probabilities are averaged.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from src.config import get_expected_num_samples, load_config, resolve_path
from src.features.audio_features import (
    DEFAULT_SUPPORTED_EXTENSIONS,
    extract_features_from_waveform,
    load_audio,
    split_into_windows,
)
from src.models.cnn import build_model
from src.utils import get_device

logger = logging.getLogger(__name__)

# Module-level cache so repeated calls to predict() load the model weights only once.
_MODEL_CACHE: dict[tuple[str, str, int, int], tuple[nn.Module, dict[str, Any], torch.device]] = {}


def clear_model_cache() -> None:
    """Clear the cached inference model(s) from memory."""
    _MODEL_CACHE.clear()


def load_inference_model(
    checkpoint_path: str | Path | None = None,
    config_path: str | Path | None = None,
    device_pref: str | None = None,
) -> tuple[nn.Module, dict[str, Any], torch.device]:
    """Load and cache the trained CNN model and its configuration.

    If the model for the given ``(checkpoint_path, device)`` has already been loaded,
    the cached instance is reused without reading from disk again.
    """
    base_config = load_config(config_path)
    ckpt_setting = checkpoint_path or base_config.get("inference", {}).get(
        "checkpoint_path", base_config["paths"]["best_model_path"]
    )
    resolved_ckpt = resolve_path(ckpt_setting)
    device = get_device(device_pref or base_config["project"].get("device", "auto"))

    if not resolved_ckpt.exists():
        raise FileNotFoundError(
            f"Trained model checkpoint not found at '{resolved_ckpt}'. "
            "Train the model first with `python -m src.train` before running inference."
        )

    stat = resolved_ckpt.stat()
    cache_key = (str(resolved_ckpt), str(device), stat.st_mtime_ns, stat.st_size)
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    try:
        checkpoint = torch.load(resolved_ckpt, map_location=device, weights_only=False)
    except Exception as exc:
        raise RuntimeError(f"Failed to load model checkpoint '{resolved_ckpt}': {exc}") from exc

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model_config = checkpoint.get("config", base_config)
        state_dict = checkpoint["model_state_dict"]
    else:
        model_config = base_config
        state_dict = checkpoint

    model = build_model(model_config).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    _MODEL_CACHE[cache_key] = (model, model_config, device)
    logger.info("Loaded inference model from %s on device %s", resolved_ckpt, device)
    return model, model_config, device


def _format_prediction(
    fake_probability: float,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Convert a fake probability in [0, 1] into the standardized output dictionary."""
    prob = float(np.clip(fake_probability, 0.0, 1.0))
    if prob >= threshold:
        label = "Likely AI-Generated"
        confidence = prob * 100.0
    else:
        label = "Likely Real"
        confidence = (1.0 - prob) * 100.0

    return {
        "label": label,
        "confidence": round(float(confidence), 2),
        "fake_probability": float(prob),
    }


@torch.no_grad()
def predict_detailed(
    path: str | Path,
    checkpoint_path: str | Path | None = None,
    config_path: str | Path | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Analyze an audio file and return verdict plus window-level details and arrays.

    Intended for UIs (e.g., Streamlit) that display waveform, spectrogram, and a
    window-by-window timeline for clips longer than the model's 4-second window.
    """
    model, config, device = load_inference_model(
        checkpoint_path=checkpoint_path,
        config_path=config_path,
    )

    audio_cfg = config["audio"]
    sample_rate = int(audio_cfg["sample_rate"])
    window_samples = get_expected_num_samples(config)
    hop_seconds = float(audio_cfg.get("inference_window_hop_seconds", audio_cfg["duration_seconds"] / 2.0))
    hop_samples = max(1, int(round(hop_seconds * sample_rate)))
    supported_exts = config.get("data", {}).get("supported_extensions", DEFAULT_SUPPORTED_EXTENSIONS)
    decision_threshold = (
        float(threshold)
        if threshold is not None
        else float(config.get("inference", {}).get("threshold", 0.5))
    )

    waveform = load_audio(
        path=path,
        sample_rate=sample_rate,
        trim_silence=bool(audio_cfg.get("trim_silence", True)),
        trim_top_db=float(audio_cfg.get("trim_top_db", 25.0)),
        min_duration_seconds=float(audio_cfg.get("min_duration_seconds", 0.1)),
        supported_extensions=supported_exts,
    )

    windows = split_into_windows(
        waveform=waveform,
        window_samples=window_samples,
        hop_samples=hop_samples,
    )

    features_batch = np.stack(
        [extract_features_from_waveform(seg, config=config) for _, _, seg in windows],
        axis=0,
    ).astype(np.float32, copy=False)

    tensor = torch.from_numpy(features_batch).to(device)
    logits = model(tensor)
    window_probs = torch.sigmoid(logits).detach().cpu().numpy().reshape(-1)

    mean_fake_prob = float(np.mean(window_probs))
    summary = _format_prediction(mean_fake_prob, threshold=decision_threshold)

    window_results = [
        {
            "window_index": idx,
            "start_sec": round(start_idx / float(sample_rate), 2),
            "end_sec": round(end_idx / float(sample_rate), 2),
            "fake_probability": float(prob),
        }
        for idx, ((start_idx, end_idx, _), prob) in enumerate(zip(windows, window_probs))
    ]

    return {
        **summary,
        "duration_sec": round(waveform.shape[0] / float(sample_rate), 2),
        "sample_rate": sample_rate,
        "waveform": waveform,
        "windows": window_results,
        "feature_type": str(config["features"].get("feature_type", "log_mel")),
        "threshold": decision_threshold,
    }


def predict(
    path: str | Path,
    checkpoint_path: str | Path | None = None,
    config_path: str | Path | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Classify an audio file as likely real or likely AI-generated.

    Parameters
    ----------
    path:
        Path to an audio file (wav, mp3, flac, ogg, m4a).
    checkpoint_path:
        Optional override path to ``best_model.pt``.
    config_path:
        Optional override path to ``config.yaml``.
    threshold:
        Optional decision threshold on ``fake_probability`` (default 0.5).

    Returns
    -------
    dict[str, Any]
        Dictionary with keys:
        - ``"label"``: ``"Likely Real"`` or ``"Likely AI-Generated"``
        - ``"confidence"``: float in ``[0, 100]``
        - ``"fake_probability"``: float in ``[0, 1]``
    """
    detailed = predict_detailed(
        path=path,
        checkpoint_path=checkpoint_path,
        config_path=config_path,
        threshold=threshold,
    )
    return {
        "label": detailed["label"],
        "confidence": detailed["confidence"],
        "fake_probability": detailed["fake_probability"],
    }
