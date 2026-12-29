"""Optional pretrained W2V2-AASIST (ONNX) wrapper for side-by-side comparison.

Uses the self-contained ONNX export from Hugging Face:
    SpeechAntiSpoofingBenchmarks/W2V2-AASIST -> w2v2-aasist.onnx (~1.26 GB)

Using ONNX Runtime avoids installing ``fairseq`` (which is difficult to build on
Windows / Python 3.12) and avoids downloading the separate base ``xlsr2_300m.pt``
checkpoint (~3.8 GB).

Important label convention verified from the upstream ``w2v2_aasist.py`` wrapper:
    logits[:, 0] -> spoof (AI-generated / fake)
    logits[:, 1] -> bona fide (real human speech)

Therefore:
    fake_probability = softmax(logits, axis=-1)[:, 0]

Install optional runtime dependency with:
    pip install onnxruntime
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from src.features.audio_features import (
    DEFAULT_SUPPORTED_EXTENSIONS,
    load_audio,
)

logger = logging.getLogger(__name__)

W2V2_REPO_ID = "SpeechAntiSpoofingBenchmarks/W2V2-AASIST"
W2V2_ONNX_FILENAME = "w2v2-aasist.onnx"
W2V2_SAMPLE_RATE = 16000
W2V2_WINDOW_SAMPLES = 64600  # ~4.0375 s at 16 kHz; matches TakHemlata/SSL_Anti-spoofing
W2V2_DEFAULT_HOP_SAMPLES = 32300  # 50% overlap for clips longer than 4.04 s

# Module-level cache keyed by (resolved_onnx_path, mtime_ns, size, providers_tuple)
_ORT_SESSION_CACHE: dict[tuple[str, int, int, tuple[str, ...]], tuple[Any, str, str, list[str]]] = {}


def clear_pretrained_cache() -> None:
    """Release cached ONNX Runtime sessions from memory."""
    _ORT_SESSION_CACHE.clear()


def _check_onnxruntime() -> Any:
    """Import ``onnxruntime`` lazily or raise an actionable error message."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "The pretrained W2V2-AASIST detector requires 'onnxruntime'. "
            "Install it inside your virtual environment, for example:\n"
            "    pip --python .\\.venv\\Scripts\\python.exe install onnxruntime"
        ) from exc
    return ort


def get_cached_onnx_path(
    repo_id: str = W2V2_REPO_ID,
    filename: str = W2V2_ONNX_FILENAME,
) -> Path | None:
    """Return the locally cached ONNX file path if already downloaded, else None."""
    try:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(repo_id=repo_id, filename=filename)
        if isinstance(cached, str) and Path(cached).exists():
            return Path(cached)
    except Exception:
        return None
    return None


def is_pretrained_available(
    local_model_path: str | Path | None = None,
    repo_id: str = W2V2_REPO_ID,
    filename: str = W2V2_ONNX_FILENAME,
) -> dict[str, Any]:
    """Check whether ``onnxruntime`` and the W2V2-AASIST ONNX file are ready locally.

    Never triggers a network download or raises on missing optional packages.
    """
    try:
        import onnxruntime  # noqa: F401

        has_ort = True
    except ImportError:
        has_ort = False

    if local_model_path is not None:
        p = Path(local_model_path)
        cached_path = p if p.exists() else None
    else:
        cached_path = get_cached_onnx_path(repo_id=repo_id, filename=filename)

    return {
        "onnxruntime_installed": has_ort,
        "weights_cached": cached_path is not None,
        "cached_path": str(cached_path) if cached_path is not None else None,
        "ready_offline": has_ort and cached_path is not None,
    }


def pad_tile_fixed(waveform: np.ndarray, max_len: int = W2V2_WINDOW_SAMPLES) -> np.ndarray:
    """Deterministic W2V2-AASIST windowing: truncate or tile-repeat to ``max_len``.

    Mirrors ``w2v2_aasist.py::pad_fixed`` from ``SpeechAntiSpoofingBenchmarks/W2V2-AASIST``.
    """
    if max_len <= 0:
        raise ValueError(f"max_len must be positive, got {max_len}")

    x = np.asarray(waveform, dtype=np.float32).reshape(-1)
    n = x.shape[0]
    if n == 0:
        return np.zeros(max_len, dtype=np.float32)
    if n >= max_len:
        return x[:max_len].astype(np.float32, copy=False)
    reps = max_len // n + 1
    return np.tile(x, reps)[:max_len].astype(np.float32, copy=False)


def split_w2v2_windows(
    waveform: np.ndarray,
    window_samples: int = W2V2_WINDOW_SAMPLES,
    hop_samples: int = W2V2_DEFAULT_HOP_SAMPLES,
) -> list[tuple[float, float, np.ndarray]]:
    """Split audio into overlapping 64,600-sample windows for W2V2-AASIST inference.

    Clips shorter than or equal to ``window_samples`` return a single tile-padded window.
    """
    if window_samples <= 0 or hop_samples <= 0:
        raise ValueError("window_samples and hop_samples must be positive integers.")

    x = np.asarray(waveform, dtype=np.float32).reshape(-1)
    total = x.shape[0]
    if total <= window_samples:
        return [(0.0, float(total), pad_tile_fixed(x, max_len=window_samples))]

    windows: list[tuple[float, float, np.ndarray]] = []
    start = 0
    while start + window_samples <= total:
        seg = x[start : start + window_samples].copy()
        windows.append((float(start), float(start + window_samples), seg))
        start += hop_samples

    last_start = total - window_samples
    if windows[-1][0] < last_start:
        seg = x[last_start:total].copy()
        windows.append((float(last_start), float(total), seg))

    return windows


def logits_to_fake_probability(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert raw ``(B, 2)`` W2V2-AASIST logits into ``(fake_probs, bonafide_logits)``.

    Index 0 = spoof (fake), index 1 = bona fide (real).
    """
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 1 and arr.shape[0] == 2:
        arr = arr.reshape(1, 2)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(
            f"Expected W2V2-AASIST logits with shape (B, 2), got {arr.shape}."
        )

    shifted = arr - np.max(arr, axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    probs = exp_vals / np.sum(exp_vals, axis=1, keepdims=True)
    fake_probs = np.clip(probs[:, 0], 0.0, 1.0).astype(np.float32)
    bonafide_logits = arr[:, 1].astype(np.float32)
    return fake_probs, bonafide_logits


def resolve_w2v2_onnx_path(
    local_model_path: str | Path | None = None,
    auto_download: bool = True,
    repo_id: str = W2V2_REPO_ID,
    filename: str = W2V2_ONNX_FILENAME,
) -> Path:
    """Resolve local W2V2-AASIST ONNX path, optionally downloading from Hugging Face."""
    if local_model_path is not None:
        resolved = Path(local_model_path).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"W2V2-AASIST ONNX model not found at: {resolved}")
        return resolved

    cached = get_cached_onnx_path(repo_id=repo_id, filename=filename)
    if cached is not None:
        return cached

    if not auto_download:
        raise FileNotFoundError(
            f"W2V2-AASIST ONNX weights ({repo_id}/{filename}) are not cached locally. "
            "Run with auto_download=True or download the ONNX file first."
        )

    from huggingface_hub import hf_hub_download

    logger.info("Downloading %s/%s (~1.26 GB) from Hugging Face Hub...", repo_id, filename)
    downloaded = hf_hub_download(repo_id=repo_id, filename=filename)
    return Path(downloaded)


def load_w2v2_aasist(
    local_model_path: str | Path | None = None,
    auto_download: bool = True,
    repo_id: str = W2V2_REPO_ID,
    filename: str = W2V2_ONNX_FILENAME,
) -> tuple[Any, str, str, list[str]]:
    """Load and cache the W2V2-AASIST ONNX Runtime session.

    Returns
    -------
    tuple
        ``(session, input_name, output_name, active_providers)``
    """
    ort = _check_onnxruntime()
    onnx_path = resolve_w2v2_onnx_path(
        local_model_path=local_model_path,
        auto_download=auto_download,
        repo_id=repo_id,
        filename=filename,
    )

    available = ort.get_available_providers()
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
    if not providers:
        providers = list(available)

    stat = onnx_path.stat()
    cache_key = (str(onnx_path), stat.st_mtime_ns, stat.st_size, tuple(providers))
    if cache_key in _ORT_SESSION_CACHE:
        return _ORT_SESSION_CACHE[cache_key]

    logger.info("Loading W2V2-AASIST ONNX session from %s (providers=%s)", onnx_path, providers)
    session = ort.InferenceSession(str(onnx_path), providers=providers)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    active_providers = list(session.get_providers())

    _ORT_SESSION_CACHE[cache_key] = (session, input_name, output_name, active_providers)
    return _ORT_SESSION_CACHE[cache_key]


def _format_prediction(fake_probability: float, threshold: float = 0.5) -> dict[str, Any]:
    """Match ``src.inference._format_prediction`` output contract."""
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


def predict_w2v2_detailed(
    path: str | Path,
    threshold: float = 0.5,
    local_model_path: str | Path | None = None,
    auto_download: bool = True,
    trim_silence: bool = False,
    trim_top_db: float = 25.0,
    min_duration_seconds: float = 0.1,
    hop_samples: int = W2V2_DEFAULT_HOP_SAMPLES,
    supported_extensions: tuple[str, ...] | list[str] = DEFAULT_SUPPORTED_EXTENSIONS,
) -> dict[str, Any]:
    """Analyze an audio file using pretrained W2V2-AASIST (ONNX) with window aggregation.

    Note: ``trim_silence`` defaults to ``False`` to match the upstream
    ``SpeechAntiSpoofingBenchmarks/W2V2-AASIST`` preprocessing; trimming silence
    severely shifts W2V2-AASIST logits toward spoof on bona-fide recordings.
    """
    session, input_name, output_name, active_providers = load_w2v2_aasist(
        local_model_path=local_model_path,
        auto_download=auto_download,
    )

    waveform = load_audio(
        path=path,
        sample_rate=W2V2_SAMPLE_RATE,
        trim_silence=trim_silence,
        trim_top_db=trim_top_db,
        min_duration_seconds=min_duration_seconds,
        supported_extensions=supported_extensions,
    )

    windows = split_w2v2_windows(
        waveform=waveform,
        window_samples=W2V2_WINDOW_SAMPLES,
        hop_samples=hop_samples,
    )

    # Run per-window to handle both fixed-batch (1, 64600) and dynamic-batch ONNX exports.
    window_fake_probs: list[float] = []
    window_bonafide_logits: list[float] = []
    for _, _, seg in windows:
        batch_input = seg.reshape(1, W2V2_WINDOW_SAMPLES).astype(np.float32, copy=False)
        raw_logits = session.run([output_name], {input_name: batch_input})[0]
        fake_p, bona_l = logits_to_fake_probability(raw_logits)
        window_fake_probs.append(float(fake_p[0]))
        window_bonafide_logits.append(float(bona_l[0]))

    mean_fake_prob = float(np.mean(window_fake_probs))
    mean_bonafide_logit = float(np.mean(window_bonafide_logits))
    summary = _format_prediction(mean_fake_prob, threshold=float(threshold))

    window_results = [
        {
            "window_index": idx,
            "start_sec": round(start_idx / float(W2V2_SAMPLE_RATE), 2),
            "end_sec": round(end_idx / float(W2V2_SAMPLE_RATE), 2),
            "fake_probability": float(prob),
            "bonafide_logit": float(bona_l),
        }
        for idx, ((start_idx, end_idx, _), prob, bona_l) in enumerate(
            zip(windows, window_fake_probs, window_bonafide_logits)
        )
    ]

    return {
        **summary,
        "duration_sec": round(waveform.shape[0] / float(W2V2_SAMPLE_RATE), 2),
        "sample_rate": W2V2_SAMPLE_RATE,
        "waveform": waveform,
        "windows": window_results,
        "feature_type": "raw_waveform",
        "threshold": float(threshold),
        "bonafide_logit": mean_bonafide_logit,
        "model_name": "W2V2-AASIST (ONNX)",
        "providers": active_providers,
    }


def predict_w2v2(
    path: str | Path,
    threshold: float = 0.5,
    local_model_path: str | Path | None = None,
    auto_download: bool = True,
) -> dict[str, Any]:
    """Classify an audio file with pretrained W2V2-AASIST (ONNX)."""
    detailed = predict_w2v2_detailed(
        path=path,
        threshold=threshold,
        local_model_path=local_model_path,
        auto_download=auto_download,
    )
    return {
        "label": detailed["label"],
        "confidence": detailed["confidence"],
        "fake_probability": detailed["fake_probability"],
    }
