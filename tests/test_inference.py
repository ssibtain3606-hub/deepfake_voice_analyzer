"""Unit tests for CNN architecture, model caching, and inference output contract."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from src.config import load_config
from src.evaluate import compute_classification_metrics, compute_eer
from src.features.audio_features import AudioProcessingError
from src.inference import clear_model_cache, load_inference_model, predict, predict_detailed
from src.models.cnn import build_model, count_parameters


def _write_temp_wav(path: Path, duration_sec: float = 4.0, sr: int = 16000) -> Path:
    t = np.linspace(0.0, duration_sec, int(round(duration_sec * sr)), endpoint=False)
    waveform = (0.4 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    sf.write(str(path), waveform, sr)
    return path


def _save_dummy_checkpoint(path: Path, config: dict) -> Path:
    model = build_model(config)
    torch.save(
        {
            "epoch": 1,
            "val_loss": 0.5,
            "val_acc": 0.8,
            "model_state_dict": model.state_dict(),
            "config": config,
        },
        path,
    )
    return path


def test_cnn_parameter_budget_and_output_shapes() -> None:
    config = load_config()
    model = build_model(config)
    n_params = count_parameters(model)

    assert n_params < 1_000_000

    # Batch of log-Mel spectrograms (B, 1, 128, 251)
    mel_batch = torch.randn(4, 1, 128, 251)
    assert model(mel_batch).shape == (4,)

    # Single MFCC sample (1, 1, 40, 251) must still produce shape (1,)
    mfcc_single = torch.randn(1, 1, 40, 251)
    assert model(mfcc_single).shape == (1,)


def test_predict_output_contract_and_range(tmp_path: Path) -> None:
    clear_model_cache()
    config = load_config()
    ckpt_path = _save_dummy_checkpoint(tmp_path / "best_model.pt", config)
    wav_path = _write_temp_wav(tmp_path / "sample.wav", duration_sec=3.0)

    result = predict(wav_path, checkpoint_path=ckpt_path)

    assert set(result.keys()) == {"label", "confidence", "fake_probability"}
    assert result["label"] in {"Likely Real", "Likely AI-Generated"}
    assert isinstance(result["confidence"], float)
    assert isinstance(result["fake_probability"], float)
    assert 0.0 <= result["fake_probability"] <= 1.0
    assert 0.0 <= result["confidence"] <= 100.0


def test_predict_long_audio_uses_overlapping_windows(tmp_path: Path) -> None:
    clear_model_cache()
    config = load_config()
    ckpt_path = _save_dummy_checkpoint(tmp_path / "best_model.pt", config)
    wav_path = _write_temp_wav(tmp_path / "long_sample.wav", duration_sec=9.0)

    detailed = predict_detailed(wav_path, checkpoint_path=ckpt_path)

    assert len(detailed["windows"]) >= 3
    mean_window_prob = float(np.mean([w["fake_probability"] for w in detailed["windows"]]))
    assert detailed["fake_probability"] == pytest.approx(mean_window_prob, abs=1e-6)


def test_model_cache_reuses_loaded_model(tmp_path: Path) -> None:
    clear_model_cache()
    config = load_config()
    ckpt_path = _save_dummy_checkpoint(tmp_path / "best_model.pt", config)

    model_a, _, _ = load_inference_model(checkpoint_path=ckpt_path)
    model_b, _, _ = load_inference_model(checkpoint_path=ckpt_path)
    assert model_a is model_b


def test_predict_handles_invalid_inputs(tmp_path: Path) -> None:
    clear_model_cache()
    config = load_config()
    ckpt_path = _save_dummy_checkpoint(tmp_path / "best_model.pt", config)

    # Unsupported format
    bad_file = tmp_path / "notes.pdf"
    bad_file.write_bytes(b"%PDF-1.4")
    with pytest.raises(AudioProcessingError):
        predict(bad_file, checkpoint_path=ckpt_path)

    # Missing checkpoint
    wav_path = _write_temp_wav(tmp_path / "sample.wav", duration_sec=1.5)
    with pytest.raises(FileNotFoundError):
        predict(wav_path, checkpoint_path=tmp_path / "missing.pt")


def test_evaluation_metrics_and_eer() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_probs = np.array([0.05, 0.1, 0.2, 0.35, 0.65, 0.8, 0.9, 0.95])

    eer, _ = compute_eer(y_true, y_probs)
    metrics = compute_classification_metrics(y_true, y_probs, threshold=0.5)

    assert eer == pytest.approx(0.0)
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["confusion_matrix"] == [[4, 0], [0, 4]]
