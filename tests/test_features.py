"""Unit tests for audio preprocessing and feature extraction."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from src.config import load_config
from src.features.audio_features import (
    AudioProcessingError,
    add_gaussian_noise,
    apply_spec_augment,
    compute_log_mel_spectrogram,
    compute_mfcc,
    crop_or_pad,
    extract_features_from_waveform,
    load_audio,
    split_into_windows,
)


def _make_sine_wave(duration_sec: float = 4.0, sr: int = 16000, freq: float = 440.0) -> np.ndarray:
    """Generate a deterministic mono sine wave for testing."""
    t = np.linspace(0.0, duration_sec, int(round(duration_sec * sr)), endpoint=False)
    return (0.5 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def test_log_mel_shape_and_normalization() -> None:
    sr = 16000
    wav = _make_sine_wave(duration_sec=4.0, sr=sr)
    feat = compute_log_mel_spectrogram(wav, sample_rate=sr, n_fft=1024, hop_length=256, n_mels=128)

    assert feat.ndim == 3
    assert feat.shape[0] == 1
    assert feat.shape[1] == 128
    assert feat.shape[2] == 1 + len(wav) // 256
    assert feat.dtype == np.float32
    assert np.isfinite(feat).all()
    assert abs(float(feat.mean())) < 1e-4
    assert abs(float(feat.std()) - 1.0) < 1e-3


def test_mfcc_shape_and_normalization() -> None:
    sr = 16000
    wav = _make_sine_wave(duration_sec=4.0, sr=sr)
    feat = compute_mfcc(wav, sample_rate=sr, n_mfcc=40, n_fft=1024, hop_length=256, n_mels=128)

    assert feat.shape == (1, 40, 1 + len(wav) // 256)
    assert feat.dtype == np.float32
    assert np.isfinite(feat).all()
    assert abs(float(feat.mean())) < 1e-4
    assert abs(float(feat.std()) - 1.0) < 1e-3


def test_crop_or_pad_exact_length() -> None:
    target = 64000
    short = _make_sine_wave(duration_sec=1.5, sr=16000)
    long = _make_sine_wave(duration_sec=6.0, sr=16000)

    padded = crop_or_pad(short, target)
    cropped = crop_or_pad(long, target)

    assert padded.shape == (target,)
    assert np.allclose(padded[len(short) :], 0.0)
    assert cropped.shape == (target,)


def test_split_into_windows_short_and_long() -> None:
    sr = 16000
    window = 4 * sr
    hop = 2 * sr

    short = _make_sine_wave(duration_sec=2.0, sr=sr)
    short_windows = split_into_windows(short, window_samples=window, hop_samples=hop)
    assert len(short_windows) == 1
    assert short_windows[0][2].shape == (window,)

    long = _make_sine_wave(duration_sec=7.0, sr=sr)
    long_windows = split_into_windows(long, window_samples=window, hop_samples=hop)
    assert len(long_windows) >= 2
    assert all(seg.shape == (window,) for _, _, seg in long_windows)
    # Last window must reach the end of the clip.
    assert long_windows[-1][1] == pytest.approx(float(len(long)))


def test_extract_features_respects_config_selection() -> None:
    config = load_config()
    wav = _make_sine_wave(duration_sec=4.0, sr=int(config["audio"]["sample_rate"]))

    mel = extract_features_from_waveform(wav, config=config, feature_type="log_mel")
    mfcc = extract_features_from_waveform(wav, config=config, feature_type="mfcc")

    assert mel.shape[1] == int(config["features"]["n_mels"])
    assert mfcc.shape[1] == int(config["features"]["n_mfcc"])

    with pytest.raises(ValueError, match="Unsupported feature_type"):
        extract_features_from_waveform(wav, config=config, feature_type="invalid_feat")


def test_augmentations_preserve_shape() -> None:
    wav = _make_sine_wave(duration_sec=4.0, sr=16000)
    rng = np.random.default_rng(0)
    noisy = add_gaussian_noise(wav, noise_std=0.005, rng=rng)
    assert noisy.shape == wav.shape
    assert np.isfinite(noisy).all()

    feat = compute_log_mel_spectrogram(wav)
    masked = apply_spec_augment(feat, freq_mask_prob=1.0, time_mask_prob=1.0, rng=rng)
    assert masked.shape == feat.shape
    assert np.isfinite(masked).all()


def test_load_audio_error_handling(tmp_path) -> None:
    # Unsupported extension
    bad_ext = tmp_path / "audio.txt"
    bad_ext.write_text("not audio", encoding="utf-8")
    with pytest.raises(AudioProcessingError, match="Unsupported audio format"):
        load_audio(bad_ext)

    # Corrupt file
    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"definitely-not-a-valid-wav")
    with pytest.raises(AudioProcessingError):
        load_audio(corrupt)

    # Too short clip (< 0.1 s)
    too_short = tmp_path / "short.wav"
    sf.write(str(too_short), _make_sine_wave(duration_sec=0.02, sr=16000), 16000)
    with pytest.raises(AudioProcessingError, match="too short"):
        load_audio(too_short, min_duration_seconds=0.1)

    # Missing file
    with pytest.raises(FileNotFoundError):
        load_audio(tmp_path / "does_not_exist.wav")
