"""Reusable SVG and HTML component builders for the Audio Forensics UI."""

from __future__ import annotations

import html
import math
from typing import Any, Sequence

import numpy as np

# Semicircle arc radius = 90 -> arc length = pi * 90 = 282.7433...
GAUGE_ARC_LENGTH = math.pi * 90.0

FAKE_COLOR = "#D6403A"
REAL_COLOR = "#0B7A60"

_WAVEFORM_LOGO_SVG = """
<svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">
  <rect x="3" y="10" width="2.4" height="4" rx="1.2" fill="#FFFFFF"/>
  <rect x="7.5" y="6" width="2.4" height="12" rx="1.2" fill="#FFFFFF"/>
  <rect x="12" y="3.5" width="2.4" height="17" rx="1.2" fill="#FFFFFF"/>
  <rect x="16.5" y="7.5" width="2.4" height="9" rx="1.2" fill="#FFFFFF"/>
  <rect x="20.5" y="10" width="2" height="4" rx="1" fill="#FFFFFF"/>
</svg>
""".strip()

_WARN_ICON_SVG = """
<svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
  <path d="M12 3.5L2.8 19.5h18.4L12 3.5z" stroke="#A42A25" stroke-width="2" stroke-linejoin="round"/>
  <path d="M12 9.5v4.5" stroke="#A42A25" stroke-width="2" stroke-linecap="round"/>
  <circle cx="12" cy="17" r="1.1" fill="#A42A25"/>
</svg>
""".strip()

_CHECK_ICON_SVG = """
<svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
  <circle cx="12" cy="12" r="9" stroke="#0B7A60" stroke-width="2"/>
  <path d="M8.5 12.2l2.3 2.3 4.8-5" stroke="#0B7A60" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
</svg>
""".strip()

_EMPTY_WAVE_ICON_SVG = """
<svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true">
  <rect x="3" y="10" width="2.5" height="4" rx="1.2" fill="#5B6577"/>
  <rect x="7.8" y="6.5" width="2.5" height="11" rx="1.2" fill="#5B6577"/>
  <rect x="12.6" y="4" width="2.5" height="16" rx="1.2" fill="#5B6577"/>
  <rect x="17.4" y="8" width="2.5" height="8" rx="1.2" fill="#5B6577"/>
</svg>
""".strip()


def topbar_html(active_model_label: str, model_ready: bool = True) -> str:
    """Render the white top navigation bar with logo, active nav pill, and model badge."""
    safe_model = html.escape(active_model_label)
    dot_cls = "dfa-dot" if model_ready else "dfa-dot dfa-dot-warn"
    return (
        '<div class="dfa-topbar">'
        '  <div class="dfa-brand">'
        f'    <span class="dfa-logo">{_WAVEFORM_LOGO_SVG}</span>'
        '    <span class="dfa-brand-title">Deep Fake Voice Analyzer</span>'
        '  </div>'
        '  <div class="dfa-nav">'
        '    <span class="dfa-nav-pill">Analyze</span>'
        '  </div>'
        f'  <div class="dfa-model-pill" title="Model: {safe_model}">'
        f'    <span class="{dot_cls}"></span>'
        f'    <span>Model: {safe_model}</span>'
        '  </div>'
        '</div>'
    )


def hero_html() -> str:
    """Render the main page heading and concise muted subtitle."""
    return (
        '<div class="dfa-hero">'
        '  <h1 class="dfa-heading">Is this voice real or AI-generated?</h1>'
        '  <p class="dfa-subtitle">'
        '    Just upload or record a clip. Both models run automatically and combine '
        '    their scores to show where the audio looks synthetic.'
        '  </p>'
        '</div>'
    )


def clip_meta_html(filename: str, duration_sec: float, sample_rate: int) -> str:
    """Render escaped metadata strip for the currently selected clip."""
    safe_name = html.escape(filename)
    return (
        '<div class="dfa-clip-meta">'
        f'  <span>File: <strong>{safe_name}</strong></span>'
        f'  <span>Length: <strong>{duration_sec:.2f} s</strong></span>'
        f'  <span>Sample rate: <strong>{sample_rate:,} Hz</strong></span>'
        '</div>'
    )


def empty_result_card_html() -> str:
    """Render the neutral empty state before any clip is uploaded or analyzed."""
    return (
        '<div class="dfa-card">'
        '  <p class="dfa-eyebrow">Result</p>'
        '  <div class="dfa-empty-state">'
        f'    <div class="dfa-empty-icon">{_EMPTY_WAVE_ICON_SVG}</div>'
        '    <p class="dfa-empty-title">No analysis yet</p>'
        '    <p class="dfa-empty-text">Upload or record a clip to see the result.</p>'
        '  </div>'
        '</div>'
    )


def gauge_svg(fake_prob: float, threshold: float) -> str:
    """Return an inline semicircle SVG gauge (220x132 viewBox) for fake probability.

    The arc spans ``M20 110 A90 90 0 0 1 200 110`` with length ``pi * 90 = 282.74``.
    A short dark tick mark indicates the live decision threshold.
    """
    p = float(np.clip(fake_prob, 0.0, 1.0))
    t = float(np.clip(threshold, 0.0, 1.0))

    arc_color = FAKE_COLOR if p >= t else REAL_COLOR
    dash_value = p * GAUGE_ARC_LENGTH

    angle = math.pi * t
    x_in = 110.0 - 76.0 * math.cos(angle)
    y_in = 110.0 - 76.0 * math.sin(angle)
    x_out = 110.0 - 104.0 * math.cos(angle)
    y_out = 110.0 - 104.0 * math.sin(angle)

    # Position threshold caption cleanly outside the arc without clipping.
    label_x = 110.0 - 110.0 * math.cos(angle)
    label_y = 110.0 - 110.0 * math.sin(angle) - 2.0
    label_x = min(max(label_x, 38.0), 182.0)
    label_y = max(label_y, 11.0)
    anchor = "middle"
    if t < 0.2:
        anchor = "start"
    elif t > 0.8:
        anchor = "end"

    pct_text = f"{p * 100.0:.1f}%"
    thr_text = html.escape(f"threshold {t:.2f}")

    return (
        '<div class="dfa-gauge-wrap">'
        '  <svg viewBox="0 0 220 132" width="100%" style="max-width:290px;height:auto;overflow:visible;" '
        f'role="img" aria-label="Fake probability {pct_text}">'
        '    <path d="M20 110 A90 90 0 0 1 200 110" fill="none" stroke="#E8EBF1" '
        'stroke-width="16" stroke-linecap="round"/>'
        f'    <path d="M20 110 A90 90 0 0 1 200 110" fill="none" stroke="{arc_color}" '
        f'stroke-width="16" stroke-linecap="round" stroke-dasharray="{dash_value:.2f} {GAUGE_ARC_LENGTH:.2f}"/>'
        f'    <line x1="{x_in:.1f}" y1="{y_in:.1f}" x2="{x_out:.1f}" y2="{y_out:.1f}" '
        'stroke="#111827" stroke-width="2.5" stroke-linecap="round"/>'
        f'    <text x="{label_x:.1f}" y="{label_y:.1f}" text-anchor="{anchor}" '
        'font-family="Inter, sans-serif" font-size="9.5" font-weight="600" fill="#5B6577">'
        f'{thr_text}</text>'
        f'    <text x="110" y="96" text-anchor="middle" font-family="Space Grotesk, Inter, sans-serif" '
        f'font-size="40" font-weight="700" fill="#111827">{pct_text}</text>'
        '    <text x="110" y="118" text-anchor="middle" font-family="Inter, sans-serif" '
        'font-size="12" font-weight="500" fill="#5B6577">fake probability</text>'
        '  </svg>'
        '</div>'
    )


def _window_summary_sentence(windows: Sequence[dict[str, Any]], threshold: float) -> str:
    """Build a truthful one-sentence summary strictly from the real window scores."""
    total = len(windows)
    if total == 0:
        return ""

    above = sum(1 for w in windows if float(w["fake_probability"]) >= threshold)
    strongest = max(windows, key=lambda w: float(w["fake_probability"]))
    start_s = int(round(float(strongest["start_sec"])))
    end_s = int(round(float(strongest["end_sec"])))

    if total == 1:
        status = "above" if above == 1 else "below"
        return (
            f"The clip fits in 1 window, which is {status} the threshold "
            f"({start_s} s to {end_s} s)."
        )
    if above == 0:
        return (
            f"0 of {total} windows are above the threshold. "
            f"The highest score is between {start_s} s and {end_s} s."
        )
    return (
        f"{above} of {total} windows are above the threshold. "
        f"The strongest signal is between {start_s} s and {end_s} s."
    )


def verdict_card_html(
    fake_prob: float,
    threshold: float,
    windows: Sequence[dict[str, Any]],
    disclaimer_text: str,
) -> str:
    """Render the complete Result card with gauge, verdict badge, summary, and disclaimer."""
    is_fake = float(fake_prob) >= float(threshold)
    badge_cls = "dfa-badge dfa-badge-fake" if is_fake else "dfa-badge dfa-badge-real"
    badge_icon = _WARN_ICON_SVG if is_fake else _CHECK_ICON_SVG
    badge_text = "Likely AI-generated" if is_fake else "Likely real"

    summary = html.escape(_window_summary_sentence(windows, float(threshold)))
    safe_disclaimer = html.escape(disclaimer_text)

    return (
        '<div class="dfa-card">'
        '  <p class="dfa-eyebrow">Result</p>'
        f'  {gauge_svg(fake_prob, threshold)}'
        '  <div class="dfa-verdict-row">'
        f'    <span class="{badge_cls}">{badge_icon}<span>{badge_text}</span></span>'
        '  </div>'
        f'  <p class="dfa-verdict-note">{summary}</p>'
        f'  <div class="dfa-disclaimer">{safe_disclaimer}</div>'
        '</div>'
    )


def waveform_html(waveform: np.ndarray, sample_rate: int, num_bars: int = 72) -> str:
    """Render a 72-bar RMS amplitude envelope from the real uploaded waveform."""
    arr = np.asarray(waveform, dtype=np.float32).reshape(-1)
    duration_sec = arr.shape[0] / float(max(sample_rate, 1))

    if arr.size == 0:
        rms_vals = np.zeros(num_bars, dtype=np.float32)
    else:
        chunks = np.array_split(arr, num_bars)
        rms_vals = np.array(
            [float(np.sqrt(np.mean(np.square(c)))) if c.size else 0.0 for c in chunks],
            dtype=np.float32,
        )

    peak = float(np.max(rms_vals)) if rms_vals.size else 0.0
    if peak > 1e-8:
        norm_vals = rms_vals / peak
    else:
        norm_vals = np.zeros_like(rms_vals)

    bars_markup = "".join(
        f'<span class="dfa-wave-bar" style="height:{max(4.0, float(v) * 68.0):.1f}px;"></span>'
        for v in norm_vals
    )

    return (
        '<div class="dfa-card" style="margin-bottom:16px;">'
        '  <div class="dfa-card-header">'
        '    <h2 class="dfa-card-title">Waveform</h2>'
        f'    <span class="dfa-card-meta">0.0 s – {duration_sec:.2f} s</span>'
        '  </div>'
        f'  <div class="dfa-waveform-bars" role="img" aria-label="Audio waveform envelope">'
        f'    {bars_markup}'
        '  </div>'
        '</div>'
    )


def timeline_html(
    windows: Sequence[dict[str, Any]],
    threshold: float,
    window_sec: float = 4.0,
    hop_sec: float = 2.0,
) -> str:
    """Render the per-window fake probability bar timeline with a live threshold line."""
    t = float(np.clip(threshold, 0.0, 1.0))
    line_bottom_px = max(0.0, min(112.0, t * 112.0))

    bar_cols = []
    time_cols = []
    for w in windows:
        p = float(np.clip(w["fake_probability"], 0.0, 1.0))
        color = FAKE_COLOR if p >= t else REAL_COLOR
        bar_h = max(4.0, p * 92.0)
        pct_lbl = f"{round(p * 100)}%"
        t_lbl = f"{int(round(float(w['start_sec'])))}s"
        bar_cols.append(
            '<div class="dfa-win-col">'
            f'  <span class="dfa-win-pct">{pct_lbl}</span>'
            f'  <span class="dfa-win-bar" style="height:{bar_h:.1f}px;background:{color};"></span>'
            '</div>'
        )
        time_cols.append(f'<span class="dfa-win-time">{html.escape(t_lbl)}</span>')

    thr_label = html.escape(f"threshold {t:.2f}")
    win_label = f"{window_sec:g}"
    hop_label = f"{hop_sec:g}"

    return (
        '<div class="dfa-card">'
        '  <div class="dfa-card-header">'
        '    <h2 class="dfa-card-title">Where it looks fake</h2>'
        f'    <span class="dfa-card-meta">{len(windows)} window(s)</span>'
        '  </div>'
        '  <div class="dfa-timeline-stage">'
        '    <div class="dfa-timeline-inner">'
        f'      <div class="dfa-timeline-thresh" style="bottom:{line_bottom_px:.1f}px;">'
        f'        <span class="dfa-timeline-thresh-label">{thr_label}</span>'
        '      </div>'
        f'      {"".join(bar_cols)}'
        '    </div>'
        f'    <div class="dfa-timeline-times">{"".join(time_cols)}</div>'
        '  </div>'
        '  <div class="dfa-legend">'
        f'    <span class="dfa-legend-item"><span class="dfa-swatch" style="background:{FAKE_COLOR};"></span>Above threshold</span>'
        f'    <span class="dfa-legend-item"><span class="dfa-swatch" style="background:{REAL_COLOR};"></span>Below threshold</span>'
        '  </div>'
        f'  <p class="dfa-timeline-note">'
        f'    Each bar is a {win_label} second window, moving forward {hop_label} seconds at a time. '
        '    The final result is the average of all windows.'
        '  </p>'
        '</div>'
    )


def details_card_html(
    duration_sec: float,
    sample_rate: int,
    num_windows: int,
    model_display: str,
    inference_ms: float,
) -> str:
    """Render the Clip details definition-list card."""
    safe_model = html.escape(model_display)
    time_str = f"{inference_ms / 1000.0:.2f} s" if inference_ms >= 1000 else f"{inference_ms:.0f} ms"
    return (
        '<div class="dfa-card" style="margin-bottom:16px;">'
        '  <div class="dfa-card-header" style="margin-bottom:6px;">'
        '    <h2 class="dfa-card-title">Clip details</h2>'
        '  </div>'
        '  <dl class="dfa-dl">'
        f'    <div class="dfa-dl-row"><dt>Length</dt><dd>{duration_sec:.2f} s</dd></div>'
        f'    <div class="dfa-dl-row"><dt>Sample rate</dt><dd>{sample_rate:,} Hz</dd></div>'
        f'    <div class="dfa-dl-row"><dt>Windows checked</dt><dd>{num_windows}</dd></div>'
        f'    <div class="dfa-dl-row"><dt>Model</dt><dd>{safe_model}</dd></div>'
        f'    <div class="dfa-dl-row"><dt>Time taken</dt><dd>{time_str}</dd></div>'
        '  </dl>'
        '</div>'
    )


def model_breakdown_card_html(
    model_scores: Sequence[dict[str, Any]],
    threshold: float,
    mode_label: str,
) -> str:
    """Render an automatic model-combination summary card (replaces manual Settings)."""
    safe_mode = html.escape(mode_label)
    rows_html = []
    for item in model_scores:
        name = html.escape(str(item["name"]))
        prob = float(np.clip(item["fake_probability"], 0.0, 1.0))
        weight_pct = int(round(float(item.get("weight", 1.0)) * 100))
        is_fake = prob >= float(threshold)
        color = FAKE_COLOR if is_fake else REAL_COLOR
        tag = "AI-generated" if is_fake else "Real"
        rows_html.append(
            '<div class="dfa-dl-row">'
            f'  <dt>{name} <span style="font-size:11.5px;color:#5B6577;">({weight_pct}%)</span></dt>'
            f'  <dd style="color:{color};">{prob * 100.0:.1f}% · {tag}</dd>'
            '</div>'
        )

    return (
        '<div class="dfa-card" style="margin-bottom:16px;">'
        '  <div class="dfa-card-header" style="margin-bottom:6px;">'
        '    <h2 class="dfa-card-title">Auto Detection</h2>'
        f'    <span class="dfa-card-meta">thr {threshold:.2f}</span>'
        '  </div>'
        f'  <p class="dfa-timeline-note" style="margin:0 0 8px 0;">{safe_mode}</p>'
        f'  <dl class="dfa-dl">{"".join(rows_html)}</dl>'
        '</div>'
    )


def footer_html(disclaimer_text: str) -> str:
    """Render the subtle muted footer repeating the disclaimer."""
    return f'<div class="dfa-footer">{html.escape(disclaimer_text)}</div>'
