"""Design tokens and global CSS for the light Audio Forensics Streamlit dashboard."""

from __future__ import annotations

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@600;700&display=swap');

:root {
  --bg: #F2F4F8;
  --surface: #FFFFFF;
  --ink: #111827;
  --muted: #5B6577;
  --line: #E3E7EE;

  --accent: #4C4FE0;
  --accent-dark: #3336B8;
  --accent-tint: #ECECFD;
  --accent-soft: #F7F7FF;
  --accent-border: #C3C9FA;

  --fake: #D6403A;
  --fake-tint: #FDECEA;
  --fake-text: #A42A25;

  --real: #0B7A60;
  --real-tint: #E3F5EF;

  --warn-tint: #FFF6E5;
  --warn-border: #F3DDB0;
  --warn-text: #6B4A00;

  --radius-card: 16px;
  --radius-ctrl: 10px;
}

/* Base layout & typography */
html, body, [class*="css"], .stApp {
  background-color: var(--bg) !important;
  color: var(--ink) !important;
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
  font-size: 15px;
}

h1, h2, h3, .dfa-heading, .dfa-brand-title, .dfa-gauge-pct {
  font-family: 'Space Grotesk', 'Inter', sans-serif !important;
  color: var(--ink);
}

/* Hide Streamlit chrome */
#MainMenu,
header[data-testid="stHeader"],
footer,
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"] {
  display: none !important;
  visibility: hidden !important;
}

/* Centered wide workspace */
.block-container {
  max-width: 1240px !important;
  padding-top: 1.25rem !important;
  padding-bottom: 2.5rem !important;
  padding-left: 1.5rem !important;
  padding-right: 1.5rem !important;
  margin: 0 auto !important;
}

/* Top bar */
.dfa-topbar {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: var(--radius-card);
  padding: 14px 20px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  margin-bottom: 26px;
  flex-wrap: wrap;
}

.dfa-brand {
  display: flex;
  align-items: center;
  gap: 12px;
  min-width: 0;
}

.dfa-logo {
  width: 36px;
  height: 36px;
  border-radius: 10px;
  background: var(--accent);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.dfa-brand-title {
  font-size: 20px;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--ink);
  line-height: 1.2;
}

.dfa-nav {
  display: flex;
  align-items: center;
  gap: 8px;
}

.dfa-nav-pill {
  font-size: 13px;
  font-weight: 600;
  color: var(--accent-dark);
  background: var(--accent-tint);
  padding: 6px 14px;
  border-radius: 999px;
}

.dfa-model-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 13px;
  font-weight: 500;
  color: var(--ink);
  background: var(--bg);
  border: 1px solid var(--line);
  border-radius: 999px;
  padding: 6px 14px;
  max-width: 100%;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.dfa-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #10B981;
  flex-shrink: 0;
}

.dfa-dot-warn {
  background: #D97706;
}

/* Hero heading */
.dfa-hero {
  margin-bottom: 22px;
}

.dfa-heading {
  font-size: 34px;
  font-weight: 700;
  letter-spacing: -0.025em;
  line-height: 1.18;
  margin: 0 0 8px 0;
  color: var(--ink);
}

.dfa-subtitle {
  font-size: 15px;
  color: var(--muted);
  margin: 0;
  line-height: 1.5;
  max-width: 68ch;
}

/* Bordered Streamlit containers styled as clean white cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--surface) !important;
  border: 1px solid var(--line) !important;
  border-radius: var(--radius-card) !important;
  padding: 20px 22px !important;
  box-shadow: none !important;
}

div[data-testid="stVerticalBlockBorderWrapper"] > div {
  gap: 0.75rem !important;
}

/* Own-voice indigo tint card marker */
.dfa-own-voice-card-wrap div[data-testid="stVerticalBlockBorderWrapper"],
div.element-container:has(.dfa-own-voice-marker) + div[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--accent-tint) !important;
  border-color: var(--accent-border) !important;
}

/* Card helper class for pure HTML cards */
.dfa-card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: var(--radius-card);
  padding: 22px 24px;
  height: 100%;
  box-sizing: border-box;
}

.dfa-card-header {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 14px;
  flex-wrap: wrap;
}

.dfa-eyebrow {
  font-size: 12px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted);
  margin: 0 0 10px 0;
}

.dfa-card-title {
  font-family: 'Space Grotesk', 'Inter', sans-serif;
  font-size: 17px;
  font-weight: 700;
  color: var(--ink);
  margin: 0;
  letter-spacing: -0.01em;
}

.dfa-card-meta {
  font-size: 12px;
  color: var(--muted);
  margin: 0;
}

/* Segmented tabs inside Input card */
div[data-baseweb="tab-list"] {
  background: var(--bg) !important;
  border: 1px solid var(--line) !important;
  border-radius: var(--radius-ctrl) !important;
  padding: 4px !important;
  gap: 4px !important;
  width: fit-content !important;
  margin-bottom: 12px !important;
}

button[data-baseweb="tab"] {
  background: transparent !important;
  border-radius: 7px !important;
  padding: 7px 16px !important;
  font-size: 13px !important;
  font-weight: 600 !important;
  color: var(--muted) !important;
  border: none !important;
  height: auto !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
  background: var(--surface) !important;
  color: var(--ink) !important;
  box-shadow: 0 1px 2px rgba(17, 24, 39, 0.06) !important;
}

div[data-baseweb="tab-highlight"],
div[data-baseweb="tab-border"] {
  display: none !important;
}

/* Dashed indigo file uploader */
section[data-testid="stFileUploaderDropzone"] {
  background: var(--accent-soft) !important;
  border: 1.5px dashed var(--accent-border) !important;
  border-radius: 12px !important;
  padding: 20px 16px !important;
}

section[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--accent) !important;
}

section[data-testid="stFileUploaderDropzone"] button {
  border-radius: var(--radius-ctrl) !important;
  border: 1px solid var(--accent-border) !important;
  background: var(--surface) !important;
  color: var(--accent-dark) !important;
  font-weight: 600 !important;
  font-size: 13px !important;
}

/* Buttons */
.stButton > button {
  border-radius: var(--radius-ctrl) !important;
  font-weight: 600 !important;
  font-size: 14px !important;
  padding: 0.55rem 1.1rem !important;
  border: 1px solid var(--line) !important;
  transition: background-color 0.15s ease, border-color 0.15s ease, transform 0.05s ease !important;
}

.stButton > button[kind="primary"],
.stButton > button[data-testid="baseButton-primary"] {
  background: var(--accent) !important;
  border-color: var(--accent) !important;
  color: #FFFFFF !important;
}

.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="baseButton-primary"]:hover {
  background: var(--accent-dark) !important;
  border-color: var(--accent-dark) !important;
}

.stButton > button:focus-visible {
  outline: 2.5px solid var(--accent) !important;
  outline-offset: 2px !important;
}

/* Teal and coral action buttons for "Test with your own voice" */
div[data-testid="column"]:has(.dfa-btn-real-marker) .stButton > button,
div.element-container:has(.dfa-btn-real-marker) + div.element-container .stButton > button {
  background: var(--real) !important;
  border-color: var(--real) !important;
  color: #FFFFFF !important;
}

div[data-testid="column"]:has(.dfa-btn-real-marker) .stButton > button:hover,
div.element-container:has(.dfa-btn-real-marker) + div.element-container .stButton > button:hover {
  background: #08614D !important;
  border-color: #08614D !important;
}

div[data-testid="column"]:has(.dfa-btn-fake-marker) .stButton > button,
div.element-container:has(.dfa-btn-fake-marker) + div.element-container .stButton > button {
  background: var(--fake) !important;
  border-color: var(--fake) !important;
  color: #FFFFFF !important;
}

div[data-testid="column"]:has(.dfa-btn-fake-marker) .stButton > button:hover,
div.element-container:has(.dfa-btn-fake-marker) + div.element-container .stButton > button:hover {
  background: var(--fake-text) !important;
  border-color: var(--fake-text) !important;
}

/* Clip metadata strip */
.dfa-clip-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 16px;
  font-size: 13px;
  color: var(--muted);
  background: var(--bg);
  border: 1px solid var(--line);
  border-radius: var(--radius-ctrl);
  padding: 9px 12px;
}

.dfa-clip-meta strong {
  color: var(--ink);
  font-weight: 600;
}

/* Radio model selector styled as selectable cards */
div[data-testid="stRadio"] > div[role="radiogroup"] {
  display: flex !important;
  flex-direction: column !important;
  gap: 8px !important;
}

div[data-testid="stRadio"] label[data-baseweb="radio"] {
  background: var(--surface) !important;
  border: 1px solid var(--line) !important;
  border-radius: var(--radius-ctrl) !important;
  padding: 10px 12px !important;
  margin: 0 !important;
  cursor: pointer !important;
  transition: border-color 0.15s ease, background-color 0.15s ease !important;
  width: 100% !important;
  box-sizing: border-box !important;
}

div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
  border: 2px solid var(--accent) !important;
  background: var(--accent-soft) !important;
}

div[data-testid="stRadio"] label[data-baseweb="radio"] p {
  font-size: 14px !important;
  font-weight: 500 !important;
  color: var(--ink) !important;
  margin: 0 !important;
}

/* Threshold slider ends */
.dfa-slider-ends {
  display: flex;
  justify-content: space-between;
  font-size: 12px;
  color: var(--muted);
  margin-top: -6px;
}

/* Gauge & verdict card */
.dfa-gauge-wrap {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  margin: 2px 0 10px 0;
}

.dfa-verdict-row {
  display: flex;
  justify-content: center;
  margin: 6px 0 12px 0;
}

.dfa-badge {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-size: 14px;
  font-weight: 600;
  padding: 7px 14px;
  border-radius: 999px;
}

.dfa-badge-fake {
  background: var(--fake-tint);
  color: var(--fake-text);
  border: 1px solid #F6C5C2;
}

.dfa-badge-real {
  background: var(--real-tint);
  color: var(--real);
  border: 1px solid #B7E4D6;
}

.dfa-verdict-note {
  font-size: 14px;
  color: var(--ink);
  text-align: center;
  line-height: 1.5;
  margin: 0 0 14px 0;
}

.dfa-disclaimer {
  background: var(--warn-tint);
  border: 1px solid var(--warn-border);
  color: var(--warn-text);
  border-radius: var(--radius-ctrl);
  padding: 10px 12px;
  font-size: 12.5px;
  line-height: 1.45;
  margin: 0;
}

/* Empty state card */
.dfa-empty-state {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  text-align: center;
  min-height: 280px;
  padding: 24px 16px;
  color: var(--muted);
}

.dfa-empty-icon {
  width: 52px;
  height: 52px;
  border-radius: 14px;
  background: var(--bg);
  border: 1px solid var(--line);
  display: inline-flex;
  align-items: center;
  justify-content: center;
  margin-bottom: 14px;
}

.dfa-empty-title {
  font-family: 'Space Grotesk', 'Inter', sans-serif;
  font-size: 17px;
  font-weight: 700;
  color: var(--ink);
  margin: 0 0 6px 0;
}

.dfa-empty-text {
  font-size: 14px;
  color: var(--muted);
  margin: 0;
  max-width: 30ch;
  line-height: 1.5;
}

/* Waveform bars */
.dfa-waveform-bars {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 2px;
  height: 84px;
  padding: 6px 4px;
  background: #FAFBFD;
  border: 1px solid var(--line);
  border-radius: 12px;
  overflow: hidden;
}

.dfa-wave-bar {
  flex: 1 1 0;
  min-width: 2px;
  border-radius: 2px;
  background: #6A6DEB;
}

/* Window timeline */
.dfa-timeline-stage {
  position: relative;
  height: 168px;
  padding: 24px 8px 0 8px;
  background: #FAFBFD;
  border: 1px solid var(--line);
  border-radius: 12px;
  box-sizing: border-box;
  overflow-x: auto;
}

.dfa-timeline-inner {
  position: relative;
  display: flex;
  align-items: flex-end;
  justify-content: space-around;
  gap: 10px;
  height: 112px;
  min-width: 100%;
  border-bottom: 1px solid var(--line);
}

.dfa-timeline-thresh {
  position: absolute;
  left: 0;
  right: 0;
  border-top: 1.5px dashed #111827;
  pointer-events: none;
  z-index: 2;
}

.dfa-timeline-thresh-label {
  position: absolute;
  right: 4px;
  top: -17px;
  font-size: 11px;
  font-weight: 600;
  color: #111827;
  background: rgba(250, 251, 253, 0.92);
  padding: 0 5px;
  border-radius: 4px;
}

.dfa-win-col {
  flex: 1 1 28px;
  max-width: 56px;
  min-width: 26px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: flex-end;
  height: 100%;
  position: relative;
  z-index: 1;
}

.dfa-win-pct {
  font-size: 11px;
  font-weight: 600;
  color: var(--ink);
  margin-bottom: 4px;
  white-space: nowrap;
}

.dfa-win-bar {
  width: 100%;
  max-width: 34px;
  border-radius: 6px 6px 0 0;
  min-height: 4px;
}

.dfa-timeline-times {
  display: flex;
  justify-content: space-around;
  gap: 10px;
  padding-top: 6px;
  min-width: 100%;
}

.dfa-win-time {
  flex: 1 1 28px;
  max-width: 56px;
  min-width: 26px;
  text-align: center;
  font-size: 11px;
  color: var(--muted);
}

.dfa-legend {
  display: flex;
  flex-wrap: wrap;
  gap: 14px;
  font-size: 12px;
  color: var(--muted);
  margin-top: 10px;
}

.dfa-legend-item {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.dfa-swatch {
  width: 10px;
  height: 10px;
  border-radius: 3px;
  display: inline-block;
}

.dfa-timeline-note {
  font-size: 12.5px;
  color: var(--muted);
  margin: 8px 0 0 0;
  line-height: 1.45;
}

/* Clip details definition list */
.dfa-dl {
  margin: 0;
  padding: 0;
}

.dfa-dl-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 9px 0;
  border-bottom: 1px solid var(--line);
  font-size: 13.5px;
}

.dfa-dl-row:last-child {
  border-bottom: none;
  padding-bottom: 0;
}

.dfa-dl-row dt {
  color: var(--muted);
  font-weight: 500;
  margin: 0;
}

.dfa-dl-row dd {
  color: var(--ink);
  font-weight: 600;
  margin: 0;
  text-align: right;
  word-break: break-word;
}

/* Own-voice card text */
.dfa-own-title {
  font-family: 'Space Grotesk', 'Inter', sans-serif;
  font-size: 17px;
  font-weight: 700;
  color: var(--ink);
  margin: 0 0 6px 0;
}

.dfa-own-desc {
  font-size: 13.5px;
  color: #374151;
  line-height: 1.45;
  margin: 0 0 6px 0;
}

/* Notice banner for unsupported mic widget in older Streamlit */
.dfa-info-box {
  background: var(--bg);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 16px;
  font-size: 13.5px;
  color: var(--muted);
  line-height: 1.5;
}

/* Footer */
.dfa-footer {
  margin-top: 28px;
  padding-top: 16px;
  border-top: 1px solid var(--line);
  font-size: 12.5px;
  color: var(--muted);
  text-align: center;
  line-height: 1.5;
}

/* Marker elements take zero space */
.dfa-marker {
  display: none;
}

/* Responsive stacking for tablet/phone widths */
@media (max-width: 900px) {
  .block-container {
    padding-left: 1rem !important;
    padding-right: 1rem !important;
  }

  .dfa-heading {
    font-size: 26px;
  }

  .dfa-topbar {
    padding: 12px 14px;
  }

  div[data-testid="stHorizontalBlock"] {
    flex-direction: column !important;
    gap: 1rem !important;
  }

  div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
    width: 100% !important;
    flex: 1 1 100% !important;
    min-width: 100% !important;
  }
}
</style>
"""
