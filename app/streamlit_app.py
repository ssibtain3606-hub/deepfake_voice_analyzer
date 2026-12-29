"""Light Audio Forensics Streamlit dashboard for Deep Fake Voice Analyzer.

Only the UI layer lives here. All model loading, audio preprocessing, feature
extraction, and inference reuse the existing functions in ``src/`` unchanged.

Hands-free mode:
  Upload or record any clip (>= 1 s) and the app automatically runs all
  available models (Custom CNN + Pretrained W2V2-AASIST), combines them via a
  performance-weighted ensemble, and displays the full breakdown immediately.

Run with:
    .\\.venv\\Scripts\\python.exe -m streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import hashlib
import re
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_path
from src.features.audio_features import (
    DEFAULT_SUPPORTED_EXTENSIONS,
    AudioProcessingError,
    compute_log_mel_spectrogram,
)
from src.inference import load_inference_model, predict_detailed
from src.pretrained import (
    W2V2_DEFAULT_HOP_SAMPLES,
    W2V2_SAMPLE_RATE,
    W2V2_WINDOW_SAMPLES,
    is_pretrained_available,
    load_w2v2_aasist,
    predict_w2v2_detailed,
)
from ui.components import (
    clip_meta_html,
    details_card_html,
    empty_result_card_html,
    footer_html,
    hero_html,
    model_breakdown_card_html,
    timeline_html,
    topbar_html,
    verdict_card_html,
    waveform_html,
)
from ui.style import APP_CSS

MIN_ANALYSIS_SECONDS = 1.0

# Automatic ensemble weights based on verified ASVspoof 2019 LA test performance
# (W2V2-AASIST AUC 0.9922 vs Custom CNN subset AUC 0.8302 / 0.7373 local).
ENSEMBLE_WEIGHT_W2V2 = 0.75
ENSEMBLE_WEIGHT_CNN = 0.25
ENSEMBLE_AUTO_THRESHOLD = 0.50

DISCLAIMER_TEXT = (
    "This is a probabilistic estimate, not proof. It can be wrong for noisy audio, "
    "voice generators the model has not seen, or compressed recordings."
)


@st.cache_resource(show_spinner=False)
def get_cached_cnn() -> tuple[Any, dict[str, Any], Any]:
    """Load the trained Custom CNN checkpoint once and cache it across reruns."""
    return load_inference_model()


def _probe_audio_metadata(audio_bytes: bytes, suffix: str) -> tuple[float | None, int | None]:
    """Quickly inspect clip duration and sample rate without running inference."""
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_path = Path(tmp_file.name)
        try:
            info = sf.info(str(tmp_path))
            return float(info.duration), int(info.samplerate)
        except Exception:
            duration = float(librosa.get_duration(path=str(tmp_path)))
            return duration, None
    except Exception:
        return None, None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _render_spectrogram(waveform: np.ndarray, config: dict[str, Any]) -> plt.Figure:
    """Create a clean, frameless log-Mel spectrogram Matplotlib figure."""
    audio_cfg = config["audio"]
    feat_cfg = config["features"]
    sample_rate = int(audio_cfg["sample_rate"])
    hop_length = int(feat_cfg["hop_length"])

    raw_win_length = feat_cfg.get("win_length")
    win_length = int(raw_win_length) if raw_win_length is not None else int(feat_cfg["n_fft"])
    raw_f_max = feat_cfg.get("f_max")
    f_max = float(raw_f_max) if raw_f_max is not None else float(sample_rate) / 2.0

    log_mel = compute_log_mel_spectrogram(
        waveform=waveform,
        sample_rate=sample_rate,
        n_fft=int(feat_cfg["n_fft"]),
        hop_length=hop_length,
        win_length=win_length,
        n_mels=int(feat_cfg["n_mels"]),
        f_min=float(feat_cfg.get("f_min", 0.0)),
        f_max=f_max,
        normalize=False,
    )[0]

    fig, ax = plt.subplots(figsize=(8.0, 2.75))
    fig.patch.set_alpha(0.0)
    ax.set_facecolor("#FFFFFF")

    librosa.display.specshow(
        log_mel,
        sr=sample_rate,
        hop_length=hop_length,
        x_axis="time",
        y_axis="mel",
        fmin=float(feat_cfg.get("f_min", 0.0)),
        fmax=f_max,
        cmap="magma",
        ax=ax,
    )

    ax.set_yticks([0, 4000, 8000])
    ax.set_yticklabels(["0", "4 kHz", "8 kHz"], fontsize=9, color="#5B6577")
    ax.tick_params(axis="x", labelsize=9, colors="#5B6577", length=0)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.set_xlabel("")
    ax.set_ylabel("")
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout(pad=0.35)
    return fig


def _save_own_voice_clip(audio_bytes: bytes, original_name: str, category: str) -> Path:
    """Save the active clip into ``data/own_voice/<category>`` with a safe filename."""
    target_dir = resolve_path(Path("data") / "own_voice" / category)
    target_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(original_name).stem or "recording"
    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_") or "clip"
    suffix = Path(original_name).suffix.lower() or ".wav"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = target_dir / f"{timestamp}_{safe_stem}{suffix}"
    dest.write_bytes(audio_bytes)
    return dest


def _detect_available_models(config: dict[str, Any]) -> dict[str, Any]:
    """Detect locally ready models without triggering unexpected downloads."""
    cnn_ready = False
    cnn_error: str | None = None
    try:
        get_cached_cnn()
        cnn_ready = True
    except Exception as exc:
        cnn_error = str(exc)

    w2v2_status = is_pretrained_available()
    w2v2_ready = bool(w2v2_status["ready_offline"])

    if cnn_ready and w2v2_ready:
        pill_label = "Auto · CNN + W2V2-AASIST"
        mode_label = "Automatically combining both models (75% W2V2-AASIST + 25% Custom CNN)."
        threshold = ENSEMBLE_AUTO_THRESHOLD
    elif w2v2_ready:
        pill_label = "Auto · W2V2-AASIST (ONNX)"
        mode_label = "Running Pretrained W2V2-AASIST automatically (Custom CNN unavailable)."
        threshold = ENSEMBLE_AUTO_THRESHOLD
    elif cnn_ready:
        pill_label = f"Auto · Custom CNN ({Path(config['paths']['best_model_path']).name})"
        mode_label = "Running Custom CNN automatically (W2V2-AASIST weights not cached locally)."
        threshold = float(config.get("inference", {}).get("threshold", 0.5))
    else:
        pill_label = "No model ready"
        mode_label = "No trained model checkpoint was found locally."
        threshold = 0.50

    return {
        "cnn_ready": cnn_ready,
        "w2v2_ready": w2v2_ready,
        "any_ready": cnn_ready or w2v2_ready,
        "cnn_error": cnn_error,
        "pill_label": pill_label,
        "mode_label": mode_label,
        "threshold": float(threshold),
    }


def _combine_windows(
    w2v2_windows: list[dict[str, Any]],
    cnn_windows: list[dict[str, Any]],
    w_w2v2: float = ENSEMBLE_WEIGHT_W2V2,
    w_cnn: float = ENSEMBLE_WEIGHT_CNN,
) -> list[dict[str, Any]]:
    """Combine per-window fake probabilities aligned in time."""
    if not cnn_windows:
        return w2v2_windows
    if not w2v2_windows:
        return cnn_windows

    if len(w2v2_windows) == len(cnn_windows):
        combined: list[dict[str, Any]] = []
        for idx, (ww, cw) in enumerate(zip(w2v2_windows, cnn_windows)):
            prob = w_w2v2 * float(ww["fake_probability"]) + w_cnn * float(cw["fake_probability"])
            combined.append(
                {
                    "window_index": idx,
                    "start_sec": float(ww["start_sec"]),
                    "end_sec": float(ww["end_sec"]),
                    "fake_probability": float(np.clip(prob, 0.0, 1.0)),
                }
            )
        return combined

    # Fallback: interpolate CNN window scores onto W2V2 window centers.
    cnn_centers = np.array(
        [(float(w["start_sec"]) + float(w["end_sec"])) / 2.0 for w in cnn_windows],
        dtype=np.float64,
    )
    cnn_probs = np.array([float(w["fake_probability"]) for w in cnn_windows], dtype=np.float64)

    combined = []
    for idx, ww in enumerate(w2v2_windows):
        center = (float(ww["start_sec"]) + float(ww["end_sec"])) / 2.0
        interp_cnn = float(np.interp(center, cnn_centers, cnn_probs))
        prob = w_w2v2 * float(ww["fake_probability"]) + w_cnn * interp_cnn
        combined.append(
            {
                "window_index": idx,
                "start_sec": float(ww["start_sec"]),
                "end_sec": float(ww["end_sec"]),
                "fake_probability": float(np.clip(prob, 0.0, 1.0)),
            }
        )
    return combined


def _run_auto_analysis(
    audio_bytes: bytes,
    filename: str,
    availability: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Automatically run all available models and return a combined result dict."""
    suffix = Path(filename).suffix.lower() or ".wav"
    threshold = float(availability["threshold"])
    tmp_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(audio_bytes)
            tmp_path = Path(tmp_file.name)

        t0 = time.perf_counter()
        cnn_res: dict[str, Any] | None = None
        w2v2_res: dict[str, Any] | None = None

        if availability["cnn_ready"]:
            cnn_res = predict_detailed(tmp_path, threshold=threshold)

        if availability["w2v2_ready"]:
            load_w2v2_aasist(auto_download=False)
            w2v2_res = predict_w2v2_detailed(
                tmp_path,
                threshold=threshold,
                auto_download=False,
                trim_silence=False,  # Matches upstream W2V2-AASIST preprocessing.
                min_duration_seconds=float(config["audio"].get("min_duration_seconds", 0.1)),
                supported_extensions=config.get("data", {}).get(
                    "supported_extensions", DEFAULT_SUPPORTED_EXTENSIONS
                ),
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        model_scores: list[dict[str, Any]] = []
        if cnn_res is not None and w2v2_res is not None:
            combined_prob = (
                ENSEMBLE_WEIGHT_W2V2 * float(w2v2_res["fake_probability"])
                + ENSEMBLE_WEIGHT_CNN * float(cnn_res["fake_probability"])
            )
            windows = _combine_windows(w2v2_res["windows"], cnn_res["windows"])
            waveform = w2v2_res["waveform"]
            sample_rate = int(w2v2_res["sample_rate"])
            duration_sec = float(w2v2_res["duration_sec"])
            window_sec = W2V2_WINDOW_SAMPLES / float(W2V2_SAMPLE_RATE)
            hop_sec = W2V2_DEFAULT_HOP_SAMPLES / float(W2V2_SAMPLE_RATE)
            model_display = "CNN + W2V2-AASIST"
            model_scores = [
                {
                    "name": "W2V2-AASIST",
                    "fake_probability": float(w2v2_res["fake_probability"]),
                    "weight": ENSEMBLE_WEIGHT_W2V2,
                },
                {
                    "name": "Custom CNN",
                    "fake_probability": float(cnn_res["fake_probability"]),
                    "weight": ENSEMBLE_WEIGHT_CNN,
                },
            ]
        elif w2v2_res is not None:
            combined_prob = float(w2v2_res["fake_probability"])
            windows = w2v2_res["windows"]
            waveform = w2v2_res["waveform"]
            sample_rate = int(w2v2_res["sample_rate"])
            duration_sec = float(w2v2_res["duration_sec"])
            window_sec = W2V2_WINDOW_SAMPLES / float(W2V2_SAMPLE_RATE)
            hop_sec = W2V2_DEFAULT_HOP_SAMPLES / float(W2V2_SAMPLE_RATE)
            model_display = "W2V2-AASIST (ONNX)"
            model_scores = [
                {
                    "name": "W2V2-AASIST",
                    "fake_probability": combined_prob,
                    "weight": 1.0,
                }
            ]
        elif cnn_res is not None:
            combined_prob = float(cnn_res["fake_probability"])
            windows = cnn_res["windows"]
            waveform = cnn_res["waveform"]
            sample_rate = int(cnn_res["sample_rate"])
            duration_sec = float(cnn_res["duration_sec"])
            window_sec = float(config["audio"]["duration_seconds"])
            hop_sec = float(
                config["audio"].get(
                    "inference_window_hop_seconds",
                    config["audio"]["duration_seconds"] / 2.0,
                )
            )
            model_display = "Custom CNN"
            model_scores = [
                {
                    "name": "Custom CNN",
                    "fake_probability": combined_prob,
                    "weight": 1.0,
                }
            ]
        else:
            raise RuntimeError("No trained models are available to run analysis.")

        prob = float(np.clip(combined_prob, 0.0, 1.0))
        label = "Likely AI-Generated" if prob >= threshold else "Likely Real"
        confidence = (prob if prob >= threshold else 1.0 - prob) * 100.0

        return {
            "label": label,
            "confidence": round(float(confidence), 2),
            "fake_probability": prob,
            "threshold": threshold,
            "duration_sec": duration_sec,
            "sample_rate": sample_rate,
            "waveform": waveform,
            "windows": windows,
            "window_sec": window_sec,
            "hop_sec": hop_sec,
            "model_display": model_display,
            "model_scores": model_scores,
            "mode_label": availability["mode_label"],
            "inference_ms": elapsed_ms,
            "filename": filename,
            "audio_hash": hashlib.sha256(audio_bytes).hexdigest()[:16],
        }
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def main() -> None:
    """Streamlit dashboard entry point."""
    st.set_page_config(page_title="Deep Fake Voice Analyzer", layout="wide")
    st.markdown(APP_CSS, unsafe_allow_html=True)

    config = load_config()
    allowed_exts = [ext.lstrip(".") for ext in config["data"]["supported_extensions"]]

    if "dfa_result" not in st.session_state:
        st.session_state["dfa_result"] = None

    availability = _detect_available_models(config)

    # 1. Top bar & 2. Hero heading
    st.markdown(
        topbar_html(availability["pill_label"], model_ready=availability["any_ready"]),
        unsafe_allow_html=True,
    )
    st.markdown(hero_html(), unsafe_allow_html=True)

    # 3. Row 1: Input card (left) + Result card (right)
    col_input, col_result = st.columns([1.2, 1.0], gap="large")

    clip_bytes: bytes | None = None
    clip_name: str | None = None
    clip_duration: float | None = None
    clip_sr: int | None = None
    current_hash: str | None = None

    with col_input:
        with st.container(border=True):
            st.markdown('<p class="dfa-eyebrow">Audio Input</p>', unsafe_allow_html=True)
            tab_upload, tab_record = st.tabs(["Upload file", "Record with mic"])

            uploaded_file = None
            recorded_file = None

            with tab_upload:
                uploaded_file = st.file_uploader(
                    "Drop an audio clip or browse",
                    type=allowed_exts,
                    help="Supported formats: WAV, MP3, FLAC, OGG, M4A.",
                    label_visibility="collapsed",
                )

            with tab_record:
                if hasattr(st, "audio_input"):
                    recorded_file = st.audio_input("Record a short voice clip")
                else:
                    st.markdown(
                        '<div class="dfa-info-box">'
                        'Live microphone recording requires <strong>Streamlit 1.40+</strong> '
                        f'(currently running {st.__version__}). Record a short clip using your '
                        'phone or Windows Voice Recorder, then upload it in the '
                        '<strong>Upload file</strong> tab.'
                        '</div>',
                        unsafe_allow_html=True,
                    )

            active_file = uploaded_file if uploaded_file is not None else recorded_file
            if active_file is not None:
                clip_bytes = active_file.getvalue()
                clip_name = active_file.name or "mic_recording.wav"
                current_hash = hashlib.sha256(clip_bytes).hexdigest()[:16]

                suffix = Path(clip_name).suffix.lower() or ".wav"
                clip_duration, clip_sr = _probe_audio_metadata(clip_bytes, suffix=suffix)

                st.audio(clip_bytes)
                if clip_duration is not None:
                    sr_display = clip_sr if clip_sr is not None else int(config["audio"]["sample_rate"])
                    st.markdown(
                        clip_meta_html(clip_name, clip_duration, sr_display),
                        unsafe_allow_html=True,
                    )
                else:
                    st.error(
                        "This audio file could not be decoded. Please upload a valid "
                        "WAV, MP3, FLAC, OGG, or M4A recording."
                    )

                if clip_duration is not None and clip_duration < MIN_ANALYSIS_SECONDS:
                    st.error(
                        f"This clip is too short ({clip_duration:.2f} s). "
                        f"Please upload or record at least {MIN_ANALYSIS_SECONDS:.0f} s of speech."
                    )

            if not availability["any_ready"]:
                st.error(
                    "No model is ready yet. Make sure `checkpoints/best_model.pt` exists "
                    "or install `onnxruntime` and cache W2V2-AASIST weights."
                )

            # Auto-run analysis as soon as a new valid clip is inserted!
            can_analyze = (
                clip_bytes is not None
                and clip_name is not None
                and clip_duration is not None
                and clip_duration >= MIN_ANALYSIS_SECONDS
                and availability["any_ready"]
            )
            cached: dict[str, Any] | None = st.session_state.get("dfa_result")
            already_analyzed = (
                cached is not None
                and current_hash is not None
                and cached.get("audio_hash") == current_hash
            )

            if can_analyze and not already_analyzed:
                try:
                    spinner_msg = (
                        "Automatically analyzing with Custom CNN + W2V2-AASIST..."
                        if (availability["cnn_ready"] and availability["w2v2_ready"])
                        else "Automatically analyzing audio..."
                    )
                    with st.spinner(spinner_msg):
                        analysis = _run_auto_analysis(
                            audio_bytes=clip_bytes,
                            filename=clip_name,
                            availability=availability,
                            config=config,
                        )
                    st.session_state["dfa_result"] = analysis
                except (AudioProcessingError, FileNotFoundError, ImportError) as exc:
                    st.session_state["dfa_result"] = None
                    st.error(f"Could not analyze this clip: {exc}")
                except Exception as exc:
                    st.session_state["dfa_result"] = None
                    st.error(f"Unexpected error while analyzing audio: {exc}")
            elif can_analyze and already_analyzed:
                st.caption("Analysis runs automatically when you upload or replace a clip.")

    # Retrieve active cached result (if it matches the currently loaded clip)
    result: dict[str, Any] | None = st.session_state.get("dfa_result")
    if result is None or current_hash is None or result.get("audio_hash") != current_hash:
        result = None

    # Render Result card
    with col_result:
        if result is None:
            st.markdown(empty_result_card_html(), unsafe_allow_html=True)
        else:
            st.markdown(
                verdict_card_html(
                    fake_prob=float(result["fake_probability"]),
                    threshold=float(result["threshold"]),
                    windows=result["windows"],
                    disclaimer_text=DISCLAIMER_TEXT,
                ),
                unsafe_allow_html=True,
            )

    # 4. Row 2: Main column (~2/3) + Side column (~1/3)
    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)
    col_main, col_side = st.columns([2.0, 1.0], gap="large")

    with col_main:
        if result is not None:
            # a) Waveform
            st.markdown(
                waveform_html(result["waveform"], sample_rate=int(result["sample_rate"])),
                unsafe_allow_html=True,
            )

            # b) Spectrogram
            with st.container(border=True):
                st.markdown(
                    '<div class="dfa-card-header" style="margin-bottom:8px;">'
                    '  <h2 class="dfa-card-title">Spectrogram</h2>'
                    '  <span class="dfa-card-meta">Brighter means more energy</span>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                spec_fig = _render_spectrogram(result["waveform"], config=config)
                st.pyplot(spec_fig, use_container_width=True)
                plt.close(spec_fig)

            st.markdown("<div style='height:16px;'></div>", unsafe_allow_html=True)

            # c) Where it looks fake (per-window timeline)
            st.markdown(
                timeline_html(
                    windows=result["windows"],
                    threshold=float(result["threshold"]),
                    window_sec=float(result.get("window_sec", 4.0)),
                    hop_sec=float(result.get("hop_sec", 2.0)),
                ),
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="dfa-card">'
                '  <p class="dfa-eyebrow">Audio Forensics Breakdown</p>'
                '  <p class="dfa-subtitle" style="margin-top:4px;">'
                '    Just insert a voice clip above — its waveform envelope, log-Mel spectrogram, '
                '    and combined window-by-window score timeline will appear here automatically.'
                '  </p>'
                '</div>',
                unsafe_allow_html=True,
            )

    with col_side:
        # a) Auto Detection breakdown (combined scores + individual models)
        if result is not None:
            st.markdown(
                model_breakdown_card_html(
                    model_scores=result["model_scores"],
                    threshold=float(result["threshold"]),
                    mode_label=str(result["mode_label"]),
                ),
                unsafe_allow_html=True,
            )

            # b) Clip details
            st.markdown(
                details_card_html(
                    duration_sec=float(result["duration_sec"]),
                    sample_rate=int(result["sample_rate"]),
                    num_windows=len(result["windows"]),
                    model_display=str(result["model_display"]),
                    inference_ms=float(result["inference_ms"]),
                ),
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="dfa-card" style="margin-bottom:16px;">'
                '  <div class="dfa-card-header" style="margin-bottom:6px;">'
                '    <h2 class="dfa-card-title">Auto Detection</h2>'
                f'    <span class="dfa-card-meta">thr {availability["threshold"]:.2f}</span>'
                '  </div>'
                f'  <p class="dfa-timeline-note" style="margin:0;">{availability["mode_label"]}</p>'
                '</div>',
                unsafe_allow_html=True,
            )

        # c) Test with your own voice card (indigo tint)
        st.markdown('<span class="dfa-marker dfa-own-voice-marker"></span>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(
                '<h2 class="dfa-own-title">Test with your own voice</h2>'
                '<p class="dfa-own-desc">'
                '  Save this clip as a real or fake example to check how the model handles your voice.'
                '</p>',
                unsafe_allow_html=True,
            )
            save_disabled = clip_bytes is None or clip_name is None
            btn_real_col, btn_fake_col = st.columns(2, gap="small")
            with btn_real_col:
                st.markdown('<span class="dfa-marker dfa-btn-real-marker"></span>', unsafe_allow_html=True)
                mark_real = st.button("Mark as real", use_container_width=True, disabled=save_disabled)
            with btn_fake_col:
                st.markdown('<span class="dfa-marker dfa-btn-fake-marker"></span>', unsafe_allow_html=True)
                mark_fake = st.button("Mark as fake", use_container_width=True, disabled=save_disabled)

            if mark_real and clip_bytes is not None and clip_name is not None:
                saved = _save_own_voice_clip(clip_bytes, clip_name, "real")
                st.success(f"Saved as real: `{saved.relative_to(PROJECT_ROOT)}`")
            if mark_fake and clip_bytes is not None and clip_name is not None:
                saved = _save_own_voice_clip(clip_bytes, clip_name, "fake")
                st.success(f"Saved as fake: `{saved.relative_to(PROJECT_ROOT)}`")

    # 5. Footer
    st.markdown(footer_html(DISCLAIMER_TEXT), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
