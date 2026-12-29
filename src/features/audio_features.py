"""Audio preprocessing and feature extraction (log-Mel spectrogram & MFCC)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import librosa
import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_SUPPORTED_EXTENSIONS: tuple[str, ...] = (".wav", ".mp3", ".flac", ".ogg", ".m4a")


class AudioProcessingError(ValueError):
    """Raised when an audio file cannot be loaded, validated, or converted to features."""


def validate_audio_path(
    path: str | Path,
    supported_extensions: tuple[str, ...] | list[str] = DEFAULT_SUPPORTED_EXTENSIONS,
) -> Path:
    """Validate that an audio path exists, is a file, and has a supported extension."""
    audio_path = Path(path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    if not audio_path.is_file():
        raise AudioProcessingError(f"Path is not a file: {audio_path}")

    ext = audio_path.suffix.lower()
    allowed = tuple(e.lower() for e in supported_extensions)
    if ext not in allowed:
        raise AudioProcessingError(
            f"Unsupported audio format '{ext or '<none>'}'. Supported formats: {', '.join(allowed)}"
        )
    return audio_path


def _trim_silence(
    waveform: np.ndarray,
    top_db: float = 25.0,
    frame_length: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Trim leading and trailing silence below ``top_db`` relative to peak RMS energy.

    Matches the energy-threshold logic of ``librosa.effects.trim`` while avoiding
    lazy imports of unrelated clustering modules during inference.
    """
    if waveform.size == 0 or np.max(np.abs(waveform)) == 0.0:
        return waveform

    effective_frame = min(frame_length, waveform.shape[0])
    rms = librosa.feature.rms(y=waveform, frame_length=effective_frame, hop_length=hop_length)[0]
    db = librosa.amplitude_to_db(rms, ref=np.max)
    nonzero_frames = np.flatnonzero(db > -abs(top_db))
    if nonzero_frames.size == 0:
        return np.empty(0, dtype=np.float32)

    start_sample = int(nonzero_frames[0]) * hop_length
    end_sample = min(int(waveform.shape[0]), (int(nonzero_frames[-1]) + 1) * hop_length)
    return waveform[start_sample:end_sample].astype(np.float32, copy=False)


def load_audio(
    path: str | Path,
    sample_rate: int = 16000,
    trim_silence: bool = True,
    trim_top_db: float = 25.0,
    min_duration_seconds: float = 0.1,
    supported_extensions: tuple[str, ...] | list[str] = DEFAULT_SUPPORTED_EXTENSIONS,
) -> np.ndarray:
    """Load an audio file as mono float32 waveform resampled to ``sample_rate``.

    Steps:
    1. Validate file existence and format.
    2. Load audio with Librosa (mono + resample to 16 kHz).
    3. Reject empty, corrupt, non-finite, or excessively short clips.
    4. Optionally trim leading and trailing silence (falling back to untrimmed
       audio if trimming removes almost everything).
    """
    audio_path = validate_audio_path(path, supported_extensions=supported_extensions)

    try:
        waveform, _ = librosa.load(str(audio_path), sr=sample_rate, mono=True)
    except Exception as exc:
        raise AudioProcessingError(
            f"Failed to read audio file '{audio_path.name}'. The file may be corrupt or "
            f"require a system codec (e.g., ffmpeg for m4a/mp3). Details: {exc}"
        ) from exc

    if waveform is None or waveform.size == 0:
        raise AudioProcessingError(f"Audio file '{audio_path.name}' contains no samples.")

    waveform = np.asarray(waveform, dtype=np.float32)
    if not np.all(np.isfinite(waveform)):
        raise AudioProcessingError(f"Audio file '{audio_path.name}' contains NaN or Inf values.")

    min_samples = max(1, int(round(min_duration_seconds * sample_rate)))
    if waveform.shape[0] < min_samples:
        duration = waveform.shape[0] / float(sample_rate)
        raise AudioProcessingError(
            f"Audio clip '{audio_path.name}' is too short ({duration:.3f}s). "
            f"Minimum required duration is {min_duration_seconds:.2f}s."
        )

    if trim_silence:
        trimmed = _trim_silence(waveform, top_db=trim_top_db)
        # Keep the trimmed clip only if meaningful audio remains; otherwise retain original.
        if trimmed.shape[0] >= min_samples:
            waveform = trimmed.astype(np.float32, copy=False)
        else:
            logger.warning(
                "Silence trimming left < %.2fs for '%s'; using untrimmed waveform.",
                min_duration_seconds,
                audio_path.name,
            )

    return waveform


def crop_or_pad(
    waveform: np.ndarray,
    target_num_samples: int,
    random_crop: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Crop or right-pad a 1D waveform to exactly ``target_num_samples`` samples.

    Parameters
    ----------
    waveform:
        1D mono audio array.
    target_num_samples:
        Desired output length in samples (e.g., 64000 for 4 s at 16 kHz).
    random_crop:
        If True and waveform is longer than target, pick a random window start
        (useful during training). Otherwise take the leading crop (or center).
    rng:
        Optional NumPy random generator for reproducible random cropping.
    """
    if target_num_samples <= 0:
        raise ValueError(f"target_num_samples must be positive, got {target_num_samples}")

    waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
    n_samples = waveform.shape[0]

    if n_samples == target_num_samples:
        return waveform
    if n_samples > target_num_samples:
        if random_crop:
            generator = rng if rng is not None else np.random.default_rng()
            max_start = n_samples - target_num_samples
            start = int(generator.integers(0, max_start + 1))
        else:
            start = 0
        return waveform[start : start + target_num_samples].copy()

    # Short clips are zero-padded at the end so speech onset stays aligned.
    pad_width = target_num_samples - n_samples
    return np.pad(waveform, (0, pad_width), mode="constant", constant_values=0.0).astype(
        np.float32, copy=False
    )


def split_into_windows(
    waveform: np.ndarray,
    window_samples: int,
    hop_samples: int,
) -> list[tuple[float, float, np.ndarray]]:
    """Split a 1D waveform into overlapping fixed-length windows.

    Clips shorter than or equal to ``window_samples`` return a single padded window.
    For longer clips, windows slide by ``hop_samples`` and a final tail-aligned
    window is added if needed so the end of the recording is always inspected.

    Returns
    -------
    list[tuple[float, float, np.ndarray]]
        Tuples of ``(start_sample, end_sample, window_waveform)``. Note: start/end
        are returned in sample indices; callers divide by ``sample_rate`` for seconds.
    """
    if window_samples <= 0 or hop_samples <= 0:
        raise ValueError("window_samples and hop_samples must be positive integers.")

    waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
    total = waveform.shape[0]

    if total <= window_samples:
        return [(0.0, float(total), crop_or_pad(waveform, window_samples))]

    windows: list[tuple[float, float, np.ndarray]] = []
    start = 0
    while start + window_samples <= total:
        segment = waveform[start : start + window_samples]
        windows.append((float(start), float(start + window_samples), segment.copy()))
        start += hop_samples

    # Ensure trailing audio beyond the last full window is also evaluated.
    last_start = total - window_samples
    if windows[-1][0] < last_start:
        segment = waveform[last_start:total]
        windows.append((float(last_start), float(total), segment.copy()))

    return windows


def normalize_per_sample(feature: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Standardize a single 2D feature map to zero mean and unit variance."""
    mean = float(np.mean(feature))
    std = float(np.std(feature))
    return ((feature - mean) / (std + eps)).astype(np.float32, copy=False)


def compute_log_mel_spectrogram(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int | None = 1024,
    n_mels: int = 128,
    f_min: float = 0.0,
    f_max: float | None = 8000.0,
    normalize: bool = True,
    norm_eps: float = 1e-6,
) -> np.ndarray:
    """Compute a log-Mel spectrogram with shape ``(1, n_mels, time)``.

    The power Mel spectrogram is converted to decibels via ``librosa.power_to_db``
    and optionally standardized per sample.
    """
    if waveform.size == 0:
        raise AudioProcessingError("Cannot compute log-Mel spectrogram from an empty waveform.")

    mel_power = librosa.feature.melspectrogram(
        y=waveform.astype(np.float32, copy=False),
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        n_mels=n_mels,
        fmin=f_min,
        fmax=f_max,
        power=2.0,
    )
    ref = float(np.max(mel_power)) if np.max(mel_power) > 0 else 1.0
    log_mel = librosa.power_to_db(mel_power, ref=ref).astype(np.float32, copy=False)

    if normalize:
        log_mel = normalize_per_sample(log_mel, eps=norm_eps)

    return log_mel[np.newaxis, :, :]


def compute_mfcc(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    n_mfcc: int = 40,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int | None = 1024,
    n_mels: int = 128,
    f_min: float = 0.0,
    f_max: float | None = 8000.0,
    normalize: bool = True,
    norm_eps: float = 1e-6,
) -> np.ndarray:
    """Compute MFCC features with shape ``(1, n_mfcc, time)``."""
    if waveform.size == 0:
        raise AudioProcessingError("Cannot compute MFCC from an empty waveform.")

    mfcc = librosa.feature.mfcc(
        y=waveform.astype(np.float32, copy=False),
        sr=sample_rate,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        n_mels=n_mels,
        fmin=f_min,
        fmax=f_max,
    ).astype(np.float32, copy=False)

    if normalize:
        mfcc = normalize_per_sample(mfcc, eps=norm_eps)

    return mfcc[np.newaxis, :, :]


def add_gaussian_noise(
    waveform: np.ndarray,
    noise_std: float = 0.005,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Add light zero-mean Gaussian noise to a waveform for data augmentation."""
    generator = rng if rng is not None else np.random.default_rng()
    noise = generator.normal(loc=0.0, scale=noise_std, size=waveform.shape).astype(np.float32)
    return (waveform + noise).astype(np.float32, copy=False)


def apply_spec_augment(
    feature: np.ndarray,
    freq_mask_prob: float = 0.5,
    freq_mask_param: int = 16,
    num_freq_masks: int = 1,
    time_mask_prob: float = 0.5,
    time_mask_param: int = 32,
    num_time_masks: int = 2,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply SpecAugment-style frequency and time masking to a ``(C, F, T)`` tensor."""
    generator = rng if rng is not None else np.random.default_rng()
    augmented = feature.copy()
    _, num_freq, num_time = augmented.shape
    fill_value = float(np.mean(augmented))

    if freq_mask_param > 0 and num_freq > 1:
        for _ in range(num_freq_masks):
            if generator.random() < freq_mask_prob:
                width = int(generator.integers(1, min(freq_mask_param, num_freq) + 1))
                start = int(generator.integers(0, num_freq - width + 1))
                augmented[:, start : start + width, :] = fill_value

    if time_mask_param > 0 and num_time > 1:
        for _ in range(num_time_masks):
            if generator.random() < time_mask_prob:
                width = int(generator.integers(1, min(time_mask_param, num_time) + 1))
                start = int(generator.integers(0, num_time - width + 1))
                augmented[:, :, start : start + width] = fill_value

    return augmented


def extract_features_from_waveform(
    waveform: np.ndarray,
    config: dict[str, Any],
    feature_type: str | None = None,
    normalize: bool | None = None,
) -> np.ndarray:
    """Extract the configured 2D audio feature map ``(1, F, T)`` from a waveform."""
    audio_cfg = config["audio"]
    feat_cfg = config["features"]
    selected = (feature_type or feat_cfg.get("feature_type", "log_mel")).lower().strip()
    do_norm = feat_cfg.get("normalize_per_sample", True) if normalize is None else normalize
    norm_eps = float(feat_cfg.get("norm_eps", 1e-6))

    raw_win_length = feat_cfg.get("win_length")
    win_length = int(raw_win_length) if raw_win_length is not None else int(feat_cfg["n_fft"])
    raw_f_max = feat_cfg.get("f_max")
    f_max = float(raw_f_max) if raw_f_max is not None else float(audio_cfg["sample_rate"]) / 2.0

    if selected == "log_mel":
        return compute_log_mel_spectrogram(
            waveform=waveform,
            sample_rate=int(audio_cfg["sample_rate"]),
            n_fft=int(feat_cfg["n_fft"]),
            hop_length=int(feat_cfg["hop_length"]),
            win_length=win_length,
            n_mels=int(feat_cfg["n_mels"]),
            f_min=float(feat_cfg.get("f_min", 0.0)),
            f_max=f_max,
            normalize=do_norm,
            norm_eps=norm_eps,
        )
    if selected == "mfcc":
        return compute_mfcc(
            waveform=waveform,
            sample_rate=int(audio_cfg["sample_rate"]),
            n_mfcc=int(feat_cfg["n_mfcc"]),
            n_fft=int(feat_cfg["n_fft"]),
            hop_length=int(feat_cfg["hop_length"]),
            win_length=win_length,
            n_mels=int(feat_cfg["n_mels"]),
            f_min=float(feat_cfg.get("f_min", 0.0)),
            f_max=f_max,
            normalize=do_norm,
            norm_eps=norm_eps,
        )

    raise ValueError(f"Unsupported feature_type '{selected}'. Choose 'log_mel' or 'mfcc'.")


def extract_features_from_file(
    path: str | Path,
    config: dict[str, Any],
    random_crop: bool = False,
    feature_type: str | None = None,
) -> np.ndarray:
    """Convenience wrapper: load, trim, crop/pad, and extract features from a file."""
    audio_cfg = config["audio"]
    supported_exts = config.get("data", {}).get("supported_extensions", DEFAULT_SUPPORTED_EXTENSIONS)
    sample_rate = int(audio_cfg["sample_rate"])
    target_samples = int(round(sample_rate * float(audio_cfg["duration_seconds"])))

    waveform = load_audio(
        path=path,
        sample_rate=sample_rate,
        trim_silence=bool(audio_cfg.get("trim_silence", True)),
        trim_top_db=float(audio_cfg.get("trim_top_db", 25.0)),
        min_duration_seconds=float(audio_cfg.get("min_duration_seconds", 0.1)),
        supported_extensions=supported_exts,
    )
    waveform = crop_or_pad(waveform, target_num_samples=target_samples, random_crop=random_crop)
    return extract_features_from_waveform(waveform, config=config, feature_type=feature_type)
