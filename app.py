"""
NeuroAlert v3.0: ECG / heart-rate-variability seizure-risk screening (research prototype)

Pipeline: EDF -> ECG channel -> powerline notch + bandpass -> Pan-Tompkins R-peaks
-> signal-quality gate -> 15 HRV features per 2-min segment -> XGBoost probability
+ patient-adaptive rules -> confidence-weighted fusion -> temporal smoothing.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

Model files (neuroalert_hybrid_ecg_only.pkl, scaler.pkl) must sit next to this file.
A sample recording ships in sample_data/ so the app can be tried without an EDF file.
Research and educational use only. Not a medical device.
"""

import streamlit as st
import numpy as np
import pandas as pd
from scipy import signal
from scipy.signal import butter, sosfilt, sosfiltfilt, find_peaks
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pickle
import joblib  # Using joblib for robust model loading
import warnings
import tempfile
import os
import time
import re
import base64
from io import StringIO, BytesIO

warnings.filterwarnings('ignore')

# Try to import MNE for EDF reading
try:
    import mne
    EDF_SUPPORT = True
except ImportError:
    EDF_SUPPORT = False

# Try to import ReportLab for PDF export
try:
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib import colors
    from reportlab.lib.units import inch
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

# ============================================================================
# CONFIGURATION - Default values (now controlled by sidebar)
# ============================================================================
BASELINE_DURATION_MIN_DEFAULT = 10.0
ALPHA_AI_WEIGHT_DEFAULT = 0.6
ADAPTIVE_THRESHOLD_MULTIPLIER_DEFAULT = 2.0
MIN_BASELINE_PEAKS = 50
MIN_SEGMENT_PEAKS = 15
CONFIDENCE_THRESHOLD_DEFAULT = 0.65
DEMO_MODE_STEP_SIZE_MIN = 1.0
DEMO_MODE_DELAY_SEC = 3
ANALYSIS_SEGMENT_DURATION_SEC = 120
ANALYSIS_SEGMENT_OVERLAP_SEC = 60

# Bundled sample recording (ECG channel of PN00-4, Siena Scalp EEG Database, CC BY 4.0)
APP_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_EDF_PATH = os.path.join(APP_DIR, "sample_data", "PN00-4_ECG.edf")
SAMPLE_DEFAULT_WINDOW_START_MIN = 10.0  # 10-20 min contains the recorded seizure (16.8-18.0 min)
GITHUB_URL = "https://github.com/parthkapoorrr/neuro-alert-demo"

V_TO_MV = 1000.0  # MNE reads EDF signals in volts; charts and read-outs show millivolts

# Signal Quality Index thresholds
SQI_REJECT_THRESHOLD = 0.3
SQI_LOW_CONFIDENCE_THRESHOLD = 0.5
SQI_BASELINE_THRESHOLD = 0.4

# Population median fallbacks for feature imputation
POPULATION_MEDIANS = {
    'lf_power': 400.0,
    'hf_power': 200.0,
    'lf_hf_ratio': 1.5,
}

# Design tokens. One cohesive palette: deep ink, teal for the product and for
# "clear" / this patient's rules, warm coral for "flagged", plum for the recorded
# seizure, slate for the AI model's part. Teal and coral differ in both hue and
# lightness, so they stay apart with colour blindness. ECG-paper pink is the one
# decorative element (the header strip and, softer, the window chart's grid).
INK = '#0F1B2D'            # text and ECG traces
INK_MUTED = '#556070'      # secondary text, axis labels
PAGE = '#F6F8FA'           # page background
PANEL = '#FFFFFF'          # chart and table background
RULE = '#DFE4EA'           # hairlines
GRID_MAJOR = '#F2B5A7'     # ECG paper, 5 mm squares
GRID_MINOR = '#FBE1DA'     # ECG paper, 1 mm squares
CHART_GRID_MAJOR = '#F6CEC4'  # the same paper, softer, behind a 10-minute trace
CHART_GRID_MINOR = '#FDEEEA'
CLEAR = '#0F766E'          # teal: brand, buttons, "clear", this patient's rules
CLEAR_DARK = '#0B5D57'     # teal, hover
CLEAR_SOFT = '#A9DAD3'     # teal tint for "clear" cells
CLEAR_TINT = 'rgba(15, 118, 110, 0.08)'
FLAGGED = '#E4572E'        # coral: flagged / high risk (fills)
FLAGGED_TEXT = '#B23C17'   # coral for text on white (AA contrast)
EVENT = '#8A3FA0'          # plum: recorded seizure
EVENT_FILL = 'rgba(138, 63, 160, 0.12)'
AI_LINE = '#8A93A6'        # AI probability line
FONT_FAMILY = "'Atkinson Hyperlegible Next', 'Atkinson Hyperlegible', system-ui, -apple-system, 'Segoe UI', sans-serif"

# Older names, still used by the PDF report
PRIMARY_COLOR = '#9AA5B5'
SECONDARY_COLOR = '#EEF1F5'
BACKGROUND_COLOR = PAGE
ACCENT_COLOR = CLEAR
DARK_TEXT = INK
LIGHT_BORDER = '#F5F7FA'
COLOR_HIGH_RISK = FLAGGED
COLOR_BORDERLINE = '#E69F00'
COLOR_LOW_RISK = CLEAR

# ============================================================================
# STREAMLIT CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="NeuroAlert: ECG seizure-risk screening",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="auto"
)

# Upload limit (500 MB) and theme are set in .streamlit/config.toml

# ============================================================================
# EMBEDDED SEIZURE DATABASE (for ground truth validation)
# ============================================================================
SEIZURE_DATABASE = {
    'PN00-1.edf': [('19:58:36', '19:59:46', '19:39:33')],
    'PN00-2.edf': [('02:38:37', '02:39:31', '02:18:17')],
    'PN00-3.edf': [('18:28:29', '19:29:29', '18:15:44')],
    'PN00-4.edf': [('21:08:29', '21:09:43', '20:51:43')],
    'PN00-5.edf': [('22:37:08', '22:38:15', '22:22:04')],
    'PN01.edf': [('21:51:02', '21:51:56', '19:00:44'), ('07:53:17', '07:54:31', '19:00:44')],
    'PN03-1.edf': [('09:29:10', '09:31:01', '22:44:37')],
    'PN03-2.edf': [('07:13:05', '07:15:18', '21:31:04')],
    'PN05-2.edf': [('08:45:25', '08:46:00', '06:46:02')],
    'PN05-3.edf': [('07:55:19', '07:55:49', '06:01:23')],
    'PN05-4.edf': [('07:38:43', '07:39:22', '06:38:35')],
    'PN06-1.edf': [('05:54:25', '05:55:29', '04:21:22')],
    'PN06-2.edf': [('23:39:09', '23:40:18', '21:11:29')],
    'PN06-3.edf': [('08:10:26', '08:11:08', '06:25:51')],
    'PN06-4.edf': [('12:55:08', '12:56:11', '11:16:09')],
    'PN06-5.edf': [('14:44:24', '14:45:08', '13:24:41')],
    'PN07-1.edf': [('05:25:49', '05:26:51', '23:18:10')],
    'PN09-1.edf': [('11:26:42', '11:27:21', '10:29:48')],
    'PN09-2.edf': [('09:35:03', '09:36:25', '08:41:17')],
    'PN10-1.edf': [('12:08:33', '12:09:06', '11:30:54')],
    'PN10-2.3.edf': [('16:27:38', '16:28:37', '15:37:43'), ('18:45:31', '18:46:34', '15:37:43')],
    'PN10-4.5.edf': [('13:16:02', '13:17:07', '12:05:08'), ('16:01:57', '16:02:16', '12:05:08')],
    'PN10-6.edf': [('15:18:26', '15:19:23', '14:31:53')],
    'PN10-7.8.9.edf': [('17:35:13', '17:36:01', '16:49:25'), ('18:20:24', '18:20:42', '16:49:25'), ('20:24:48', '20:25:03', '16:49:25')],
    'PN10-10.edf': [('10:58:19', '10:58:33', '08:45:22')],
    'PN11.edf': [('13:37:19', '13:38:14', '11:31:25')],
    'PN12-1.2.edf': [('16:13:23', '16:14:26', '15:51:31'), ('18:31:01', '18:32:09', '15:51:31')],
    'PN12-3.edf': [('08:55:27', '08:57:03', '08:42:35')],
    'PN12-4.edf': [('18:42:51', '18:43:54', '15:59:19')],
    'PN13-1.edf': [('10:22:10', '10:22:58', '08:24:28')],
    'PN13-2.edf': [('08:55:51', '08:56:56', '06:55:02')],
    'PN13-3.edf': [('14:05:54', '14:08:25', '12:00:01')],
    'PN14-1.edf': [('13:46:00', '13:46:27', '11:44:58')],
    'PN14-2.edf': [('17:54:52', '17:55:04', '15:50:13')],
    'PN14-3.edf': [('21:10:05', '21:10:46', '16:17:45')],
    'PN14-4.edf': [('15:49:33', '15:50:56', '14:18:30')],
    'PN16-1.edf': [('22:45:05', '22:47:08', '20:45:21')],
    'PN16-2.edf': [('03:16:49', '03:18:36', '00:53:55')],
    'PN17-1.edf': [('22:34:48', '22:35:58', '20:14:28')],
    'PN17-2.edf': [('16:01:09', '16:02:32', '13:52:18')],
}

def parse_time_to_seconds(time_str):
    """Convert HH:MM:SS to seconds"""
    try:
        parts = time_str.strip().replace('.', ':').split(':')
        if len(parts) == 3:
            h, m, s = map(int, parts)
            return h * 3600 + m * 60 + s
        return None
    except:
        return None

def get_seizure_intervals_for_file(filename):
    """Get seizure intervals in seconds from recording start"""
    # Normalize filename, e.g. "PN10-2.3.edf"
    simple_filename = os.path.basename(filename)
    
    if simple_filename not in SEIZURE_DATABASE:
        # Try matching pattern like "PN10-2.edf"
        match = re.match(r"(PN\d+-\d+)", simple_filename)
        if match:
            for key in SEIZURE_DATABASE.keys():
                if key.startswith(match.group(1)):
                    simple_filename = key
                    break
    
    if simple_filename not in SEIZURE_DATABASE:
        return []

    intervals = []
    for seizure_start, seizure_end, rec_start in SEIZURE_DATABASE[simple_filename]:
        start_sec = parse_time_to_seconds(seizure_start)
        end_sec = parse_time_to_seconds(seizure_end)
        rec_start_sec = parse_time_to_seconds(rec_start)
        if all(x is not None for x in [start_sec, end_sec, rec_start_sec]):
            # Handle day rollover
            if start_sec < rec_start_sec:
                start_sec += 24 * 3600
            if end_sec < start_sec:
                end_sec += 24 * 3600
                
            offset_start = start_sec - rec_start_sec
            offset_end = end_sec - rec_start_sec
            if offset_start >= 0:
                intervals.append((offset_start, offset_end))
    return intervals

# ============================================================================
# STYLES
# ============================================================================
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible+Next:ital,wght@0,400;0,600;0,700;1,400&display=swap');

:root {{
    --ink: {INK}; --muted: {INK_MUTED}; --page: {PAGE}; --panel: {PANEL}; --rule: {RULE};
    --grid-major: {GRID_MAJOR}; --grid-minor: {GRID_MINOR};
    --clear: {CLEAR}; --flagged: {FLAGGED}; --flagged-text: {FLAGGED_TEXT}; --event: {EVENT};
}}
html, body, .stApp, [data-testid="stSidebar"], button, input, textarea, select,
[data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"] {{ font-family: {FONT_FAMILY}; }}
.stApp {{ background: var(--page); color: var(--ink); }}
#MainMenu, footer {{ visibility: hidden; }}
/* Streamlit's top bar (60 px) holds the sidebar button: give it the page colour so content
   scrolls under it instead of colliding with the button, and start the page below it */
[data-testid="stHeader"] {{ background: rgba(246, 248, 250, 0.92); backdrop-filter: blur(6px); }}
.block-container {{ max-width: 1120px; padding-top: 4.6rem; padding-bottom: 3rem; }}
p, li {{ line-height: 1.55; }}
h1, h2, h3, h4 {{ color: var(--ink); font-family: {FONT_FAMILY}; letter-spacing: -0.01em; }}

/* Hero: the ECG paper strip is the page's one decorative element */
.na-top {{ display: flex; justify-content: space-between; align-items: center; gap: 1rem; margin-bottom: 2rem; }}
.na-brand {{ font-weight: 700; font-size: 1.6rem; letter-spacing: -0.01em; color: var(--ink); display: inline-flex; align-items: center; gap: 0.65rem; }}
.na-brand svg {{ width: 3.1rem; height: 2.2rem; flex: none; }}
.na-top a {{ color: var(--clear); text-decoration: none; font-size: 1rem; white-space: nowrap; }}
.na-top a:hover {{ text-decoration: underline; }}
.na-hero h1 {{ font-size: clamp(2rem, 4.4vw, 3.2rem); line-height: 1.08; font-weight: 700; margin: 0 0 0.9rem 0; padding: 0; max-width: 17ch; }}
.na-lede {{ font-size: 1.15rem; color: var(--muted); max-width: 62ch; margin: 0 0 1.6rem 0; }}
.na-strip {{ margin: 0 0 0.6rem 0; background: #fff; border: 1px solid var(--grid-major); }}
.na-strip .na-paper {{ overflow: hidden; }}
.na-strip svg {{ display: block; width: 100%; height: auto; }}
.na-strip figcaption {{ font-size: 0.85rem; color: var(--muted); padding: 0.45rem 0.75rem; border-top: 1px solid var(--grid-minor); }}

/* Steps: the content is a real sequence, so the steps are numbered */
.na-step {{ display: flex; align-items: center; gap: 0.8rem; margin: 2.4rem 0 0.4rem 0; padding-top: 1.5rem; border-top: 1px solid var(--rule); }}
.na-step .n {{ display: inline-flex; align-items: center; justify-content: center; width: 2rem; height: 2rem; border-radius: 50%;
              background: {CLEAR_TINT}; color: var(--clear); font-weight: 700; font-size: 1.05rem; font-variant-numeric: tabular-nums; flex: none; }}
.na-step h2 {{ font-size: 1.5rem; font-weight: 700; margin: 0; padding: 0; }}
.na-help {{ color: var(--muted); margin: 0 0 1.1rem 0; max-width: 72ch; }}

/* Baseline figures */
/* Wrapping row: boxes on the last line stretch to fill it (no empty cells), and a 1 px shadow
   on each box draws the dividers; the outer ones are clipped by the container */
.na-stats {{ display: flex; flex-wrap: wrap; background: var(--panel); border: 1px solid var(--rule); overflow: hidden; margin: 0.4rem 0 1.2rem 0; }}
.na-stat {{ flex: 1 1 150px; padding: 0.75rem 1rem; box-shadow: 1px 0 0 var(--rule), 0 1px 0 var(--rule); }}
.na-stat .v {{ font-size: 1.35rem; font-weight: 700; font-variant-numeric: tabular-nums; }}
.na-stat .v small {{ font-size: 0.85rem; font-weight: 400; color: var(--muted); }}
.na-stat .k {{ font-size: 0.88rem; color: var(--muted); }}

/* Notes */
.na-note {{ border-left: 3px solid var(--rule); padding: 0.15rem 0 0.15rem 0.9rem; margin: 0.4rem 0 1rem 0; max-width: 80ch; }}
.na-note.event {{ border-left-color: var(--event); }}
.na-note.warn {{ border-left-color: #E69F00; }}
.na-swatch {{ display: inline-block; width: 0.8em; height: 0.8em; vertical-align: -0.05em; margin-right: 0.25em; }}

/* Verdict */
.na-verdict {{ background: var(--panel); border: 1px solid var(--rule); border-left: 6px solid var(--clear); padding: 1.1rem 1.3rem; margin: 0.6rem 0 1.4rem 0; }}
.na-verdict.flagged {{ border-left-color: var(--flagged); }}
.na-verdict h3 {{ margin: 0 0 0.35rem 0; padding: 0; font-size: 1.55rem; color: var(--clear); }}
.na-verdict.flagged h3 {{ color: var(--flagged-text); }}
.na-verdict p {{ margin: 0; }}
.na-cells {{ display: flex; gap: 4px; margin-top: 0.9rem; max-width: 560px; }}
.na-cells span {{ flex: 1; height: 12px; background: {CLEAR_SOFT}; }}
.na-cells span.on {{ background: var(--flagged); }}
.na-cells span.off {{ background: repeating-linear-gradient(45deg, #E3E7EC, #E3E7EC 3px, #fff 3px, #fff 6px); }}

/* Controls */
.stButton > button, .stDownloadButton > button {{ border-radius: 6px; font-weight: 600; }}
.stButton > button[kind="primary"] {{ background: var(--clear); border: 1px solid var(--clear); color: #fff; }}
.stButton > button[kind="primary"]:hover {{ background: {CLEAR_DARK}; border-color: {CLEAR_DARK}; color: #fff; }}
.stButton > button[kind="primary"]:disabled {{ background: {CLEAR_SOFT}; border-color: {CLEAR_SOFT}; color: var(--ink); }}
.stButton > button[kind="secondary"] {{ background: #fff; border: 1px solid #AEB7C4; color: var(--ink); }}
.stButton > button[kind="secondary"]:hover {{ border-color: var(--clear); color: var(--clear); }}
button:focus-visible {{ outline: 3px solid var(--clear) !important; outline-offset: 2px; }}
[data-testid="stSidebar"] {{ border-right: 1px solid var(--rule); }}
[data-testid="stSidebar"] h3 {{ font-size: 1rem; margin: 1.3rem 0 0.2rem 0; padding: 0; }}
[data-testid="stFileUploaderDropzone"] {{ background: #fff; border: 1px dashed #AEB7C4; border-radius: 6px; }}
[data-testid="stExpander"] details {{ border: 1px solid var(--rule); border-radius: 6px; background: #fff; }}
[data-testid="stDataFrame"] {{ border: 1px solid var(--rule); }}
/* Streamlit's link icons next to headings add clutter (and show permanently on touch screens) */
[data-testid="stHeaderActionElements"] {{ display: none !important; }}

.na-foot {{ margin-top: 3rem; padding-top: 1rem; border-top: 1px solid var(--rule); color: var(--muted); font-size: 0.92rem; }}

@media (max-width: 640px) {{
    .block-container {{ padding-top: 4.4rem; padding-left: 1rem; padding-right: 1rem; }}
    .na-top {{ gap: 0.75rem; margin-bottom: 1.5rem; }}
    .na-brand {{ font-size: 1.35rem; gap: 0.5rem; }}
    .na-brand svg {{ width: 2.6rem; height: 1.85rem; }}
    .na-top a {{ font-size: 0.95rem; }}
    .na-top .na-long {{ display: none; }}
    .na-stat {{ padding: 0.65rem 0.8rem; }}
    .na-stat .v {{ font-size: 1.2rem; }}
    .na-step h2 {{ font-size: 1.35rem; }}
    /* On a phone, show the first seconds of the strip at a readable size rather than all of it squeezed */
    .na-strip .na-paper svg {{ width: 230%; max-width: none; }}
}}
/* Large screens: give the charts more room; text blocks keep their own max line lengths */
@media (min-width: 1440px) {{
    .block-container {{ max-width: 1260px; }}
}}
@media (prefers-reduced-motion: reduce) {{
    * {{ transition: none !important; animation: none !important; }}
}}
</style>
""", unsafe_allow_html=True)


# ============================================================================
# SIGNAL PROCESSING FUNCTIONS
# ============================================================================

def butter_bandpass(lowcut, highcut, fs, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    sos = butter(order, [low, high], btype='band', output='sos')
    return sos

def bandpass_filter(data, lowcut, highcut, fs, order=5):
    """
    Zero-phase band-pass. The median is removed first: EDF ECG often sits on a large
    DC offset, and a one-directional filter turns that offset into a big start-up
    transient at the beginning of every segment.
    """
    sos = butter_bandpass(lowcut, highcut, fs, order=order)
    data = np.asarray(data, dtype=np.float64)
    return sosfiltfilt(sos, data - np.median(data))

def notch_filter(data, freq, fs, Q=30):
    """Remove powerline interference at a specific frequency."""
    if freq >= fs / 2:
        return data
    from scipy.signal import iirnotch
    b, a = iirnotch(freq, Q, fs)
    return sosfilt(np.array([[b[0], b[1], b[2], 1.0, a[1], a[2]]]), data)

def remove_powerline(data, fs):
    """Remove both 50 Hz and 60 Hz powerline interference."""
    from scipy.signal import iirnotch, filtfilt
    cleaned = data.copy()
    for freq in [50.0, 60.0]:
        if freq < fs / 2:
            b, a = iirnotch(freq, 30, fs)
            cleaned = filtfilt(b, a, cleaned)
    return cleaned

def resample_signal(signal_data, original_fs, target_fs=256):
    if original_fs == target_fs:
        return signal_data, original_fs
    num_samples = int(len(signal_data) * target_fs / original_fs)
    from scipy import signal as sp_signal
    resampled = sp_signal.resample(signal_data, num_samples)
    return resampled, target_fs

# ============================================================================
# PAN-TOMPKINS QRS DETECTOR
# ============================================================================

def pan_tompkins_detector(ecg_signal, fs):
    """
    Pan-Tompkins QRS detection algorithm (Pan & Tompkins, 1985).

    Full pipeline: bandpass(5-15Hz) -> derivative -> squaring ->
    moving-window integration -> adaptive dual-threshold -> search-back
    -> RR validation.

    Returns indices of detected R-peaks in the original signal.
    """
    ecg = np.array(ecg_signal, dtype=np.float64).flatten()
    ecg = ecg - np.median(ecg)  # remove DC offset so it can't masquerade as a QRS at the segment start
    n_samples = len(ecg)

    if n_samples < int(2 * fs):
        peaks, _ = find_peaks(ecg, height=np.mean(ecg) + 0.5 * np.std(ecg),
                              distance=max(1, int(0.6 * fs)))
        return peaks

    # Stage 1: Bandpass filter (5-15 Hz) — isolates QRS energy (zero-phase, no start-up transient)
    nyq = 0.5 * fs
    low = 5.0 / nyq
    high = min(15.0 / nyq, 0.99)
    if low >= high:
        low = 0.1 * high
    sos_bp = butter(2, [low, high], btype='band', output='sos')
    bp_filtered = sosfiltfilt(sos_bp, ecg)

    # Stage 2: Five-point derivative filter
    h_deriv = np.array([-1, -2, 0, 2, 1]) * (fs / 8.0)
    deriv = np.convolve(bp_filtered, h_deriv, mode='same')

    # Stage 3: Squaring
    squared = deriv ** 2

    # Stage 4: Moving-window integration (~150 ms window)
    win_width = max(1, int(round(0.150 * fs)))
    integrator = np.convolve(squared, np.ones(win_width) / win_width, mode='same')

    # Stage 5 & 6: Adaptive thresholding with learning phase
    learn_samples = int(2.0 * fs)
    learn_seg = integrator[:learn_samples]

    spki = np.max(learn_seg) * 0.25
    npki = np.mean(learn_seg) * 0.50
    threshold_i1 = npki + 0.25 * (spki - npki)
    threshold_i2 = 0.5 * threshold_i1

    bp_learn = np.abs(bp_filtered[:learn_samples])
    spkf = np.max(bp_learn) * 0.25
    npkf = np.mean(bp_learn) * 0.50
    threshold_f1 = npkf + 0.25 * (spkf - npkf)
    threshold_f2 = 0.5 * threshold_f1

    refractory_samples = int(0.200 * fs)
    rr_history = []
    rr_average1 = fs
    rr_average2 = fs
    rr_low_limit = int(0.92 * rr_average2)
    rr_high_limit = int(1.16 * rr_average2)
    rr_missed_limit = int(1.66 * rr_average2)

    detected_peaks = []

    min_dist = max(1, int(0.25 * fs))
    candidate_indices, _ = find_peaks(integrator, distance=min_dist)

    for idx in candidate_indices:
        if detected_peaks and (idx - detected_peaks[-1]) < refractory_samples:
            continue

        peak_val = integrator[idx]
        is_qrs = False

        if peak_val > threshold_i1:
            search_left = max(0, idx - int(0.075 * fs))
            search_right = min(n_samples, idx + int(0.075 * fs))
            bp_segment = np.abs(bp_filtered[search_left:search_right])
            if len(bp_segment) > 0 and np.max(bp_segment) > threshold_f1:
                is_qrs = True

        if is_qrs:
            refine_left = max(0, idx - int(0.150 * fs))
            refine_right = min(n_samples, idx + int(0.150 * fs))
            local_ecg = ecg[refine_left:refine_right]
            if len(local_ecg) == 0:
                continue
            r_peak = refine_left + np.argmax(local_ecg)

            if detected_peaks and abs(r_peak - detected_peaks[-1]) < refractory_samples:
                continue

            detected_peaks.append(r_peak)
            spki = 0.125 * peak_val + 0.875 * spki
            spkf = 0.125 * np.max(np.abs(bp_filtered[refine_left:refine_right])) + 0.875 * spkf
        else:
            npki = 0.125 * peak_val + 0.875 * npki
            bp_left = max(0, idx - int(0.075 * fs))
            bp_right = min(n_samples, idx + int(0.075 * fs))
            bp_val = np.max(np.abs(bp_filtered[bp_left:bp_right])) if bp_right > bp_left else 0
            npkf = 0.125 * bp_val + 0.875 * npkf

        threshold_i1 = npki + 0.25 * (spki - npki)
        threshold_i2 = 0.5 * threshold_i1
        threshold_f1 = npkf + 0.25 * (spkf - npkf)
        threshold_f2 = 0.5 * threshold_f1

        # RR tracking & search-back
        if len(detected_peaks) >= 2:
            rr_last = detected_peaks[-1] - detected_peaks[-2]
            rr_history.append(rr_last)
            if len(rr_history) > 8:
                rr_history = rr_history[-8:]
            rr_average1 = np.mean(rr_history)
            regular_rrs = [rr for rr in rr_history if rr_low_limit < rr < rr_high_limit]
            if regular_rrs:
                rr_average2 = np.mean(regular_rrs)
            rr_low_limit = int(0.92 * rr_average2)
            rr_high_limit = int(1.16 * rr_average2)
            rr_missed_limit = int(1.66 * rr_average2)

            if rr_last > rr_missed_limit:
                search_start = detected_peaks[-2] + refractory_samples
                search_end = detected_peaks[-1] - refractory_samples
                if search_end > search_start:
                    sb_segment = integrator[search_start:search_end]
                    sb_candidates, _ = find_peaks(sb_segment, distance=min_dist)
                    for sb_idx in sb_candidates:
                        abs_idx = search_start + sb_idx
                        if integrator[abs_idx] > threshold_i2:
                            sb_left = max(0, abs_idx - int(0.075 * fs))
                            sb_right = min(n_samples, abs_idx + int(0.075 * fs))
                            bp_seg = np.abs(bp_filtered[sb_left:sb_right])
                            if len(bp_seg) > 0 and np.max(bp_seg) > threshold_f2:
                                ref_l = max(0, abs_idx - int(0.150 * fs))
                                ref_r = min(n_samples, abs_idx + int(0.150 * fs))
                                local_e = ecg[ref_l:ref_r]
                                if len(local_e) > 0:
                                    sb_peak = ref_l + np.argmax(local_e)
                                    detected_peaks.append(sb_peak)
                                    spki = 0.25 * integrator[abs_idx] + 0.75 * spki
                                    break

    detected_peaks = sorted(set(detected_peaks))
    qrs_peaks = np.array(detected_peaks, dtype=int)

    # Stage 7: RR-interval physiological validation (0.3-2.0s = 30-200 BPM)
    if len(qrs_peaks) > 2:
        valid = [qrs_peaks[0]]
        for i in range(1, len(qrs_peaks)):
            rr_sec = (qrs_peaks[i] - valid[-1]) / fs
            if 0.3 <= rr_sec <= 2.0:
                valid.append(qrs_peaks[i])
            elif rr_sec > 2.0:
                valid.append(qrs_peaks[i])
        qrs_peaks = np.array(valid, dtype=int)

    return qrs_peaks

# ============================================================================
# SIGNAL QUALITY INDEX (SQI)
# ============================================================================

def compute_signal_quality_index(ecg_segment, fs):
    """
    Multi-metric Signal Quality Index for artifact rejection.

    Computes 5 sub-indices:
      kSQI  - kurtosis (QRS creates high kurtosis, 5-40 is clean)
      sSQI  - skewness (extreme = baseline wander/saturation)
      pSQI  - power ratio in QRS band vs total
      basSQI - baseline stability
      cSQI  - R-peak consistency (CV of RR intervals)

    Returns (sqi_score: float 0-1, sqi_metrics: dict)
    """
    from scipy.stats import kurtosis, skew

    ecg = np.array(ecg_segment, dtype=np.float64).flatten()
    ecg = ecg - np.median(ecg)  # DC offset says nothing about quality
    n = len(ecg)

    if n < int(fs * 2):
        return 0.0, {'kSQI': 0, 'sSQI': 0, 'pSQI': 0, 'basSQI': 0, 'cSQI': 0, 'composite': 0}

    # Shape statistics are taken on the 0.5-40 Hz band-passed ECG, as is standard for kSQI/sSQI
    try:
        ecg_bp = bandpass_filter(ecg, 0.5, 40, fs, order=3) if fs > 80 else ecg
    except Exception:
        ecg_bp = ecg

    # kSQI: Kurtosis — clean ECG has kurtosis 5-40
    k = kurtosis(ecg_bp, fisher=True)
    if 5 <= k <= 40:
        k_sqi = 1.0
    elif k < 5:
        k_sqi = max(0, k / 5.0)
    else:
        k_sqi = max(0, 1.0 - (k - 40) / 60.0)

    # sSQI: Skewness — clean ECG has moderate skewness
    s = abs(skew(ecg_bp))
    s_sqi = max(0, 1.0 - s / 3.0)

    # pSQI: Power ratio in QRS band (5-15 Hz) vs total (5-40 Hz)
    try:
        nperseg = min(256, n // 2)
        if nperseg >= 4:
            freqs, psd = signal.welch(ecg, fs=fs, nperseg=nperseg)
            qrs_band = (freqs >= 5) & (freqs <= 15)
            total_band = (freqs >= 5) & (freqs <= 40)
            qrs_power = np.trapz(psd[qrs_band], freqs[qrs_band]) if np.any(qrs_band) else 0
            total_power = np.trapz(psd[total_band], freqs[total_band]) if np.any(total_band) else 1e-9
            p_sqi = min(1.0, qrs_power / max(total_power, 1e-9))
        else:
            p_sqi = 0.5
    except:
        p_sqi = 0.5

    # basSQI: Baseline stability — low-pass at 1 Hz, check amplitude variation
    try:
        nyq = 0.5 * fs
        if 1.0 / nyq < 1.0:
            sos_lp = butter(2, 1.0 / nyq, btype='low', output='sos')
            baseline = sosfiltfilt(sos_lp, ecg)
            baseline_var = np.std(baseline)
            signal_amp = np.std(ecg)
            ratio = baseline_var / max(signal_amp, 1e-9)
            bas_sqi = max(0, 1.0 - ratio * 2.0)
        else:
            bas_sqi = 0.5
    except:
        bas_sqi = 0.5

    # cSQI: R-peak consistency — CV of RR intervals
    try:
        peaks = pan_tompkins_detector(ecg, fs)
        if len(peaks) > 3:
            rr = np.diff(peaks) / fs
            cv = np.std(rr) / max(np.mean(rr), 1e-9)
            c_sqi = max(0, 1.0 - cv / 0.5)
        else:
            c_sqi = 0.2
    except:
        c_sqi = 0.2

    # Weighted composite
    composite = 0.3 * p_sqi + 0.25 * k_sqi + 0.2 * c_sqi + 0.15 * bas_sqi + 0.1 * s_sqi
    composite = float(np.clip(composite, 0, 1))

    metrics = {
        'kSQI': round(k_sqi, 3), 'sSQI': round(s_sqi, 3),
        'pSQI': round(p_sqi, 3), 'basSQI': round(bas_sqi, 3),
        'cSQI': round(c_sqi, 3), 'composite': round(composite, 3)
    }
    return composite, metrics

# ============================================================================
# FEATURE IMPUTATION
# ============================================================================

def impute_missing_features(features, feature_mask, baseline_metrics=None):
    """
    Replace NaN features with baseline means or population medians.
    Returns (imputed_features, confidence_modifier).

    confidence_modifier:
      1.0 = all features valid
      0.7 = frequency features imputed from baseline
      0.5 = frequency features imputed from population defaults
    """
    imputed = features.copy()
    confidence = 1.0

    # Feature indices: 6=lf_power, 7=hf_power, 8=lf_hf_ratio
    freq_indices = [6, 7, 8]
    freq_keys = ['lf_power', 'hf_power', 'lf_hf_ratio']

    any_freq_missing = any(not feature_mask[i] for i in freq_indices if i < len(feature_mask))

    if any_freq_missing:
        if baseline_metrics and 'LFHF' in baseline_metrics:
            lfhf_mean = baseline_metrics['LFHF'].get('mean', np.nan)
            if not np.isnan(lfhf_mean):
                if 6 < len(imputed) and not feature_mask[6]:
                    imputed[6] = POPULATION_MEDIANS['lf_power']
                if 7 < len(imputed) and not feature_mask[7]:
                    imputed[7] = POPULATION_MEDIANS['hf_power']
                if 8 < len(imputed) and not feature_mask[8]:
                    imputed[8] = lfhf_mean
                confidence = 0.7
            else:
                for idx, key in zip(freq_indices, freq_keys):
                    if idx < len(imputed) and not feature_mask[idx]:
                        imputed[idx] = POPULATION_MEDIANS[key]
                confidence = 0.5
        else:
            for idx, key in zip(freq_indices, freq_keys):
                if idx < len(imputed) and not feature_mask[idx]:
                    imputed[idx] = POPULATION_MEDIANS[key]
            confidence = 0.5

    # Replace any remaining NaN with 0
    imputed = np.nan_to_num(imputed, nan=0.0)

    return imputed, confidence

# ============================================================================
# HRV FEATURE EXTRACTION (with LF/HF bug fix)
# ============================================================================

def extract_comprehensive_hrv_features(ecg_signal, fs=256):
    """
    Extract comprehensive HRV biomarkers from ECG segment.

    v3.0 improvements:
      - Pan-Tompkins QRS detector (replaces naive find_peaks)
      - Dual bandpass: 0.5-40 Hz for display, 5-15 Hz for peak detection
      - Powerline removal (50/60 Hz notch)
      - Signal Quality Index (SQI) per segment
      - Feature mask tracking for imputation
      - Minimum 60s for frequency domain analysis
    """
    ecg_signal = np.array(ecg_signal).flatten()

    # Remove powerline interference first
    cleaned_ecg = remove_powerline(ecg_signal, fs)

    # Dual bandpass: display filter (0.5-40 Hz) and QRS filter (5-15 Hz)
    filtered_ecg = bandpass_filter(cleaned_ecg, 0.5, 40, fs, order=5)

    # Pan-Tompkins R-peak detection on cleaned signal
    peaks = pan_tompkins_detector(cleaned_ecg, fs)

    # Compute SQI
    sqi_score, sqi_metrics = compute_signal_quality_index(cleaned_ecg, fs)

    features = []
    feature_mask = []  # True = valid, False = missing/imputed
    metrics = {}

    if len(peaks) > 2:
        rr_intervals = np.diff(peaks) / fs * 1000  # ms

        # RR outlier rejection: keep only physiological intervals (300-2000 ms)
        valid_rr = rr_intervals[(rr_intervals >= 300) & (rr_intervals <= 2000)]
        if len(valid_rr) < 3:
            valid_rr = rr_intervals  # fallback if too aggressive

        mean_rr = np.mean(valid_rr)
        sdnn = np.std(valid_rr)
        rmssd = np.sqrt(np.mean(np.diff(valid_rr)**2)) if len(valid_rr) > 1 else 0
        sdsd = np.std(np.diff(valid_rr)) if len(valid_rr) > 1 else 0
        nn50 = np.sum(np.abs(np.diff(valid_rr)) > 50) if len(valid_rr) > 1 else 0
        pnn50 = (nn50 / len(valid_rr)) * 100 if len(valid_rr) > 0 else 0
        rr_range = np.max(valid_rr) - np.min(valid_rr)
        cv_rr = (sdnn / mean_rr) * 100 if mean_rr > 0 else 0
        median_rr = np.median(valid_rr)
        mad_rr = np.median(np.abs(valid_rr - median_rr))
        mean_hr = 60000 / mean_rr if mean_rr > 0 else 0
        min_hr = 60000 / np.max(valid_rr) if np.max(valid_rr) > 0 else 0
        max_hr = 60000 / np.min(valid_rr) if np.min(valid_rr) > 0 else 0

        metrics['Time Domain'] = {
            'Mean RR (ms)': mean_rr, 'SDNN (ms)': sdnn, 'RMSSD (ms)': rmssd,
            'SDSD (ms)': sdsd, 'NN50 (count)': nn50, 'pNN50 (%)': pnn50,
            'RR Range (ms)': rr_range, 'CV (%)': cv_rr, 'Median RR (ms)': median_rr,
            'MAD (ms)': mad_rr, 'Mean HR (bpm)': mean_hr, 'Min HR (bpm)': min_hr,
            'Max HR (bpm)': max_hr
        }
        features.extend([mean_rr, sdnn, rmssd, sdsd, pnn50, mean_hr])
        feature_mask.extend([True] * 6)

        # FREQUENCY DOMAIN — require at least 60s for reliable LF estimation
        freq_valid = False
        if len(valid_rr) > 10:
            time_rr = np.cumsum(valid_rr) / 1000
            if time_rr[-1] >= 60:  # 60s minimum (was 30s)
                time_uniform = np.arange(0, time_rr[-1], 0.25)
                if len(time_uniform) >= 8:
                    rr_uniform = np.interp(time_uniform, time_rr, valid_rr)
                    nperseg_val = min(256, len(rr_uniform) // 2)
                    if nperseg_val >= 4:
                        freqs, psd = signal.welch(rr_uniform, fs=4, nperseg=nperseg_val)
                        vlf_band = (freqs >= 0.003) & (freqs < 0.04)
                        lf_band = (freqs >= 0.04) & (freqs < 0.15)
                        hf_band = (freqs >= 0.15) & (freqs < 0.4)
                        vlf_power = np.trapz(psd[vlf_band], freqs[vlf_band]) if np.any(vlf_band) else 0
                        lf_power = np.trapz(psd[lf_band], freqs[lf_band]) if np.any(lf_band) else 0
                        hf_power = np.trapz(psd[hf_band], freqs[hf_band]) if np.any(hf_band) else 0
                        total_power = vlf_power + lf_power + hf_power

                        hf_eps = 1e-9
                        if (lf_power + hf_power) < 1e-6:
                            lf_hf_ratio = np.nan
                        else:
                            lf_hf_ratio = lf_power / (hf_power + hf_eps)

                        lf_norm = (lf_power / (lf_power + hf_power)) * 100 if (lf_power + hf_power) > 0 else 0
                        hf_norm = (hf_power / (lf_power + hf_power)) * 100 if (lf_power + hf_power) > 0 else 0

                        metrics['Frequency Domain'] = {
                            'VLF Power (ms²)': vlf_power, 'LF Power (ms²)': lf_power,
                            'HF Power (ms²)': hf_power, 'Total Power (ms²)': total_power,
                            'LF norm (%)': lf_norm, 'HF norm (%)': hf_norm,
                            'LF/HF Ratio': lf_hf_ratio
                        }
                        features.extend([lf_power, hf_power, lf_hf_ratio if not np.isnan(lf_hf_ratio) else np.nan])
                        feature_mask.extend([True, True, not np.isnan(lf_hf_ratio)])
                        freq_valid = True

        if not freq_valid:
            metrics['Frequency Domain'] = {'Error': 'Insufficient data for frequency analysis'}
            features.extend([np.nan, np.nan, np.nan])
            feature_mask.extend([False, False, False])

        # NONLINEAR
        sd1 = np.sqrt(0.5 * rmssd**2)
        sd2_sq = 2 * sdnn**2 - 0.5 * rmssd**2
        sd2 = np.sqrt(max(0, sd2_sq))
        sd_ratio = sd1 / sd2 if sd2 > 0 else 0
        metrics['Nonlinear'] = {'SD1 (ms)': sd1, 'SD2 (ms)': sd2, 'SD1/SD2 Ratio': sd_ratio}

        # SIGNAL QUALITY
        signal_std = np.std(filtered_ecg)
        signal_max = np.max(np.abs(filtered_ecg))
        signal_mad = np.mean(np.abs(np.diff(filtered_ecg)))
        # Displayed in mV; the model features below keep the original (volt) values
        metrics['Signal Quality'] = {
            'Signal Std (mV)': signal_std * V_TO_MV, 'Peak Amplitude (mV)': signal_max * V_TO_MV,
            'Mean Derivative': signal_mad, 'R-peaks Detected': len(peaks),
            'SQI': sqi_score, **{f'SQI_{k}': v for k, v in sqi_metrics.items()}
        }
        features.extend([signal_std, signal_max, signal_mad, len(peaks)])
        feature_mask.extend([True] * 4)
        features.extend([rr_range, median_rr])
        feature_mask.extend([True, True])
    else:
        features = [np.nan] * 15
        feature_mask = [False] * 15
        metrics = {
            'Time Domain': {'Error': 'Insufficient R-peaks detected'},
            'Frequency Domain': {'Error': 'Insufficient data'},
            'Nonlinear': {'Error': 'Insufficient data'},
            'Signal Quality': {'R-peaks Detected': len(peaks), 'SQI': sqi_score}
        }

    return np.array(features), metrics, filtered_ecg, peaks, feature_mask

# ============================================================================
# PATIENT BASELINE COMPUTATION (with LF/HF fix)
# ============================================================================

@st.cache_data(show_spinner=False)
def compute_patient_baseline(ecg_data, fs, baseline_minutes):
    """
    Compute patient-specific baseline from start of recording.
    v3.0: 2-minute windows with 50% overlap, SQI filtering, stricter minimums.

    The ECG array is part of the cache key on purpose: the cache is shared by every
    visitor, so keying on (fs, minutes) alone would hand one recording's baseline to another.
    """
    baseline_seconds = baseline_minutes * 60
    baseline_samples = min(int(baseline_seconds * fs), len(ecg_data))
    baseline_duration_actual = baseline_samples / fs / 60
    baseline_ecg = ecg_data[:baseline_samples]

    # 2-minute windows with 50% overlap for robust frequency-domain stats
    window_size = int(120 * fs)
    stride = window_size // 2
    num_windows = max(1, (baseline_samples - window_size) // stride + 1)

    sdnn_vals, rmssd_vals, mean_rr_vals, mean_hr_vals, lfhf_vals = [], [], [], [], []
    total_peaks = 0

    for i in range(num_windows):
        start_idx = i * stride
        end_idx = min(start_idx + window_size, baseline_samples)
        window_ecg_segment = baseline_ecg[start_idx:end_idx]

        if len(window_ecg_segment) < fs * 30:  # Need at least 30 sec
            continue

        _, metrics, _, peaks, _ = extract_comprehensive_hrv_features(window_ecg_segment, fs)

        # Skip low-quality segments
        seg_sqi = metrics.get('Signal Quality', {}).get('SQI', 1.0)
        if seg_sqi < SQI_BASELINE_THRESHOLD:
            continue

        if 'Error' not in metrics.get('Time Domain', {}) and metrics['Signal Quality'].get('R-peaks Detected', 0) > MIN_SEGMENT_PEAKS / 4:
            td = metrics['Time Domain']
            sdnn_vals.append(td.get('SDNN (ms)', np.nan))
            rmssd_vals.append(td.get('RMSSD (ms)', np.nan))
            mean_rr_vals.append(td.get('Mean RR (ms)', np.nan))
            mean_hr_vals.append(td.get('Mean HR (bpm)', np.nan))
            total_peaks += metrics['Signal Quality'].get('R-peaks Detected', 0)

            if 'Error' not in metrics.get('Frequency Domain', {}):
                fd = metrics['Frequency Domain']
                lfhf = fd.get('LF/HF Ratio', np.nan)
                if not np.isnan(lfhf):
                    lfhf_vals.append(lfhf)

    baseline_ok = (total_peaks >= MIN_BASELINE_PEAKS and len(mean_hr_vals) > 0)

    if not baseline_ok:
        return {}, False, baseline_duration_actual, total_peaks

    baseline_metrics = {
        'SDNN': {'mean': np.nanmean(sdnn_vals), 'std': np.nanstd(sdnn_vals), 'median': np.nanmedian(sdnn_vals)},
        'RMSSD': {'mean': np.nanmean(rmssd_vals), 'std': np.nanstd(rmssd_vals), 'median': np.nanmedian(rmssd_vals)},
        'Mean_RR': {'mean': np.nanmean(mean_rr_vals), 'std': np.nanstd(mean_rr_vals), 'median': np.nanmedian(mean_rr_vals)},
        'Mean_HR': {'mean': np.nanmean(mean_hr_vals), 'std': np.nanstd(mean_hr_vals), 'median': np.nanmedian(mean_hr_vals)},
        'LFHF': {
            'mean': np.nanmean(lfhf_vals) if len(lfhf_vals) > 0 else np.nan,
            'std': np.nanstd(lfhf_vals) if len(lfhf_vals) > 0 else np.nan,
            'median': np.nanmedian(lfhf_vals) if len(lfhf_vals) > 0 else np.nan,
            'n_valid': len(lfhf_vals)
        }
    }
    
    return baseline_metrics, baseline_ok, baseline_duration_actual, total_peaks

# ============================================================================
# ADAPTIVE THRESHOLD DERIVATION
# ============================================================================

def derive_adaptive_thresholds(baseline_metrics, multiplier):
    """Derive patient-specific adaptive thresholds from baseline."""
    adaptive_thresholds = {
        'SDNN': {
            'threshold': max(40.0, baseline_metrics['SDNN']['mean'] + multiplier * baseline_metrics['SDNN']['std']),
            'baseline_mean': baseline_metrics['SDNN']['mean'],
            'baseline_std': baseline_metrics['SDNN']['std']
        },
        'RMSSD': {
            'threshold': baseline_metrics['RMSSD']['mean'] + multiplier * baseline_metrics['RMSSD']['std'],
            'baseline_mean': baseline_metrics['RMSSD']['mean'],
            'baseline_std': baseline_metrics['RMSSD']['std']
        },
        'Mean_HR': {
            'baseline_mean': baseline_metrics['Mean_HR']['mean'],
            'baseline_std': baseline_metrics['Mean_HR']['std'],
            'jump_threshold': max(20.0, multiplier * baseline_metrics['Mean_HR']['std']) # 20bpm or k*std
        }
    }
    
    # Handle LFHF carefully - may be NaN
    lfhf_mean = baseline_metrics['LFHF']['mean']
    lfhf_std = baseline_metrics['LFHF']['std']
    if not np.isnan(lfhf_mean) and not np.isnan(lfhf_std):
        if lfhf_std > 0:
            adaptive_thresholds['LFHF'] = {
                'threshold': lfhf_mean + multiplier * lfhf_std,
                'baseline_mean': lfhf_mean,
                'baseline_std': lfhf_std,
                'valid': True
            }
        else:
            adaptive_thresholds['LFHF'] = {
                'threshold': lfhf_mean + 1.0,  # Fallback if std=0
                'baseline_mean': lfhf_mean,
                'baseline_std': 0,
                'valid': True
            }
    else:
        adaptive_thresholds['LFHF'] = {'valid': False, 'threshold': 3.5} # Fallback to population
    
    return adaptive_thresholds

# ============================================================================
# SIGMOID SCORING — smooth continuous scoring replacing binary thresholds
# ============================================================================

def sigmoid_score(value, threshold, baseline_mean, baseline_std, steepness=None):
    """
    Smooth 0-1 score using a sigmoid centered at the threshold.
    Steepness auto-calibrates from patient's baseline_std so the sigmoid
    adapts to natural variability.
    """
    safe_std = max(baseline_std, 1e-6)
    if steepness is None:
        steepness = 4.0 / safe_std
    z = steepness * (value - threshold)
    z = np.clip(z, -500, 500)
    return float(1.0 / (1.0 + np.exp(-z)))

def sigmoid_score_reverse(value, threshold, baseline_mean, baseline_std, steepness=None):
    """Reverse sigmoid — score increases as value drops BELOW threshold."""
    safe_std = max(baseline_std, 1e-6)
    if steepness is None:
        steepness = 4.0 / safe_std
    z = steepness * (threshold - value)
    z = np.clip(z, -500, 500)
    return float(1.0 / (1.0 + np.exp(-z)))

def compute_hybrid_score(ai_prob, heuristic_score, alpha):
    """
    Adaptive hybrid scoring — adjusts AI/heuristic balance based on AI confidence.
    When AI is confident (near 0 or 1), trust it more.
    When uncertain (near 0.5), lean on heuristics.
    Returns (hybrid_score, conflict_flag).
    """
    ai_confidence = abs(ai_prob - 0.5) * 2.0
    effective_alpha = alpha * (0.5 + 0.5 * ai_confidence)
    hybrid = effective_alpha * ai_prob + (1.0 - effective_alpha) * heuristic_score
    hybrid = float(np.clip(hybrid, 0.0, 1.0))
    agreement = 1.0 - abs(ai_prob - heuristic_score)
    conflict_flag = agreement < 0.3
    return hybrid, conflict_flag

# ============================================================================
# ADAPTIVE HEURISTIC EVALUATION (sigmoid-based continuous scoring)
# ============================================================================

def evaluate_with_adaptive_heuristics(hrv_metrics, adaptive_thresholds, prev_hrv_metrics):
    """
    Evaluate segment using adaptive patient-specific thresholds with smooth
    sigmoid scoring. Each rule produces a continuous 0-1 sub-score.
    """
    if not hrv_metrics or 'Time Domain' not in hrv_metrics or 'Error' in hrv_metrics['Time Domain']:
        return 0.0, "No data"

    td = hrv_metrics['Time Domain']
    fd = hrv_metrics.get('Frequency Domain', {})
    rules_triggered = []
    score = 0.0

    # Rule 1: SDNN elevation (weight: 0.35)
    curr_sdnn = td.get('SDNN (ms)', 0)
    thresh_sdnn = adaptive_thresholds['SDNN']['threshold']
    sdnn_sig = sigmoid_score(curr_sdnn, thresh_sdnn,
                             adaptive_thresholds['SDNN']['baseline_mean'],
                             adaptive_thresholds['SDNN']['baseline_std'])
    score += sdnn_sig * 0.35
    if sdnn_sig > 0.05:
        rules_triggered.append(f"SDNN: {sdnn_sig*100:.0f}% ({curr_sdnn:.1f}, thr {thresh_sdnn:.1f})")

    # Rule 2: RMSSD elevation (weight: 0.15)
    curr_rmssd = td.get('RMSSD (ms)', 0)
    thresh_rmssd = adaptive_thresholds['RMSSD']['threshold']
    rmssd_sig = sigmoid_score(curr_rmssd, thresh_rmssd,
                              adaptive_thresholds['RMSSD']['baseline_mean'],
                              adaptive_thresholds['RMSSD']['baseline_std'])
    score += rmssd_sig * 0.15
    if rmssd_sig > 0.05:
        rules_triggered.append(f"RMSSD: {rmssd_sig*100:.0f}% ({curr_rmssd:.1f}, thr {thresh_rmssd:.1f})")

    # Rule 3: LF/HF elevation (weight: 0.20)
    if 'Error' not in fd:
        curr_lfhf = fd.get('LF/HF Ratio', np.nan)
        if not np.isnan(curr_lfhf) and adaptive_thresholds['LFHF'].get('valid', False):
            thresh_lfhf = adaptive_thresholds['LFHF']['threshold']
            lfhf_sig = sigmoid_score(curr_lfhf, thresh_lfhf,
                                     adaptive_thresholds['LFHF'].get('baseline_mean', thresh_lfhf),
                                     adaptive_thresholds['LFHF'].get('baseline_std', 1.0))
            score += lfhf_sig * 0.20
            if lfhf_sig > 0.05:
                rules_triggered.append(f"LF/HF: {lfhf_sig*100:.0f}% ({curr_lfhf:.2f}, thr {thresh_lfhf:.2f})")

    # Rule 4: HR jump (weight: 0.30)
    curr_hr = td.get('Mean HR (bpm)', 0)
    thresh_jump = adaptive_thresholds['Mean_HR']['jump_threshold']
    hr_std = adaptive_thresholds['Mean_HR']['baseline_std']

    if prev_hrv_metrics and 'Time Domain' in prev_hrv_metrics and 'Error' not in prev_hrv_metrics['Time Domain']:
        prev_hr = prev_hrv_metrics['Time Domain'].get('Mean HR (bpm)', 0)
        hr_jump = curr_hr - prev_hr
        hr_sig = sigmoid_score(hr_jump, thresh_jump, 0, hr_std)
        score += hr_sig * 0.30
        if hr_sig > 0.05:
            rules_triggered.append(f"HR jump: {hr_sig*100:.0f}% (+{hr_jump:.1f}, thr {thresh_jump:.1f})")

    # Rule 5: Bradycardia — reverse sigmoid
    if curr_hr > 0:
        brady_sig = sigmoid_score_reverse(curr_hr, 50.0,
                                          adaptive_thresholds['Mean_HR']['baseline_mean'],
                                          max(hr_std, 3.0))
        score += brady_sig * 0.15
        if brady_sig > 0.05:
            rules_triggered.append(f"Brady: {brady_sig*100:.0f}% ({curr_hr:.1f} BPM)")

    heuristic_score = min(1.0, score)
    rules_string = ", ".join(rules_triggered) if rules_triggered else "Nominal (adaptive)"
    return heuristic_score, rules_string

# ============================================================================
# FALLBACK: Population-based heuristics
# ============================================================================

def check_biomarker_heuristics_population(hrv_metrics, prev_hrv_metrics):
    """FALLBACK: Population-based heuristics with sigmoid scoring when baseline unavailable."""
    if not hrv_metrics or 'Time Domain' not in hrv_metrics or 'Error' in hrv_metrics['Time Domain']:
        return 0.0, "No data"
    td = hrv_metrics['Time Domain']
    fd = hrv_metrics.get('Frequency Domain', {})
    rules_triggered = []
    score = 0.0

    # SDNN/RMSSD volatility (population thresholds)
    sdnn_val = td.get('SDNN (ms)', 0)
    rmssd_val = td.get('RMSSD (ms)', 0)
    sdnn_sig = sigmoid_score(sdnn_val, 100.0, 50.0, 25.0)
    rmssd_sig = sigmoid_score(rmssd_val, 80.0, 40.0, 20.0)
    vol_score = max(sdnn_sig, rmssd_sig) * 0.35
    score += vol_score
    if vol_score > 0.02:
        rules_triggered.append(f"Volatility [pop]: {max(sdnn_sig,rmssd_sig)*100:.0f}% (SDNN:{sdnn_val:.0f})")

    # LF/HF stress
    if 'Error' not in fd:
        lfhf = fd.get('LF/HF Ratio', 0)
        if not np.isnan(lfhf):
            lfhf_sig = sigmoid_score(lfhf, 3.5, 1.5, 1.0)
            score += lfhf_sig * 0.20
            if lfhf_sig > 0.05:
                rules_triggered.append(f"LF/HF [pop]: {lfhf_sig*100:.0f}% ({lfhf:.1f})")

    # Bradycardia
    curr_hr = td.get('Mean HR (bpm)', 0)
    if curr_hr > 0:
        brady_sig = sigmoid_score_reverse(curr_hr, 45.0, 70.0, 10.0)
        score += brady_sig * 0.15
        if brady_sig > 0.05:
            rules_triggered.append(f"Brady [pop]: {brady_sig*100:.0f}% ({curr_hr:.0f} BPM)")

    # HR jump
    if prev_hrv_metrics and 'Time Domain' in prev_hrv_metrics and 'Error' not in prev_hrv_metrics['Time Domain']:
        prev_hr = prev_hrv_metrics['Time Domain'].get('Mean HR (bpm)', 0)
        if curr_hr > 0 and prev_hr > 0:
            hr_jump = curr_hr - prev_hr
            jump_sig = sigmoid_score(hr_jump, 25.0, 0, 8.0)
            score += jump_sig * 0.30
            if jump_sig > 0.05:
                rules_triggered.append(f"HR Jump [pop]: {jump_sig*100:.0f}% (+{hr_jump:.0f})")

    heuristic_score = min(1.0, score)
    return heuristic_score, ", ".join(rules_triggered) if rules_triggered else "Nominal (population)"

# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================
# All charts use SVG traces (go.Scatter / go.Bar), never WebGL: browsers allow only
# ~16 WebGL contexts per page and silently drop the oldest, which once blanked the
# main ECG chart after an analysis.

def minmax_downsample(signal_data, fs, max_points=1500, time_scale=1.0):
    """
    Shrink a long trace for display while keeping its peaks: the signal is cut into
    buckets and each bucket keeps its lowest and highest sample, so R-peaks survive.
    Returns (time, values); time is in seconds multiplied by `time_scale`.
    """
    y = np.asarray(signal_data, dtype=np.float64)
    n = len(y)
    t = np.arange(n) / fs * time_scale
    if n <= max_points:
        return t, y
    size = int(np.ceil(n / (max_points // 2)))
    usable = (n // size) * size
    blocks = y[:usable].reshape(-1, size)
    offsets = np.arange(blocks.shape[0]) * size
    idx = np.sort(np.concatenate([blocks.argmin(axis=1) + offsets, blocks.argmax(axis=1) + offsets]))
    return t[idx], y[idx]


def ecg_strip_svg(ecg_mv, fs, start_s=0.0, seconds=8.0):
    """
    Draw an ECG rhythm strip on standard ECG paper as inline SVG:
    25 mm/s and 10 mm/mV, 1 mm minor squares and 5 mm major squares.
    """
    a = int(start_s * fs)
    seg = np.asarray(ecg_mv[a:a + int(seconds * fs)], dtype=np.float64)
    if len(seg) < fs:
        return None
    seg = seg - np.median(seg)
    lo = np.floor((np.percentile(seg, 0.5) - 0.25) * 2) / 2   # snap to 0.5 mV (5 mm)
    hi = np.ceil((np.percentile(seg, 99.5) + 0.25) * 2) / 2
    width_mm, height_mm = len(seg) / fs * 25.0, (hi - lo) * 10.0

    lines = []
    for i in range(int(width_mm) + 1):
        major = i % 5 == 0
        lines.append(f'<line x1="{i}" y1="0" x2="{i}" y2="{height_mm:.1f}" stroke="{GRID_MAJOR if major else GRID_MINOR}" stroke-width="{0.22 if major else 0.12}"/>')
    for j in range(int(round(height_mm)) + 1):
        major = j % 5 == 0
        lines.append(f'<line x1="0" y1="{j}" x2="{width_mm:.1f}" y2="{j}" stroke="{GRID_MAJOR if major else GRID_MINOR}" stroke-width="{0.22 if major else 0.12}"/>')

    xs = np.arange(len(seg)) / fs * 25.0
    ys = (hi - np.clip(seg, lo, hi)) * 10.0
    points = " ".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, ys))
    return (f'<svg viewBox="0 0 {width_mm:.1f} {height_mm:.1f}" preserveAspectRatio="xMidYMid meet" '
            f'role="img" aria-label="ECG rhythm strip, {seconds:.0f} seconds" xmlns="http://www.w3.org/2000/svg">'
            f'<rect width="{width_mm:.1f}" height="{height_mm:.1f}" fill="#FFFFFF"/>{"".join(lines)}'
            f'<polyline points="{points}" fill="none" stroke="{INK}" stroke-width="0.32" stroke-linejoin="round"/></svg>')


@st.cache_data(show_spinner=False)
def heart_rate_series(ecg_data, fs, chunk_s=120):
    """
    Beat-by-beat heart rate over a whole recording, for display.

    Beats come from the same Pan-Tompkins detector as the analysis, run in 2-minute
    chunks. Intervals outside 0.3-2.0 s, or more than 30% away from the median of
    their 9 neighbours, are dropped so electrode glitches don't show up as heart-rate
    spikes. The analysis itself does not use this series.
    Returns (beat time in minutes, heart rate in bpm).
    """
    n = len(ecg_data)
    step, pad = int(chunk_s * fs), int(5 * fs)
    beats = []
    for start in range(0, n, step):
        a, b = max(0, start - pad), min(n, start + step)
        if b - a < 4 * fs:
            continue
        peaks = pan_tompkins_detector(remove_powerline(ecg_data[a:b], fs), fs)
        beats.extend((np.asarray(peaks) + a).tolist())
    if len(beats) < 3:
        return np.array([]), np.array([])
    beats = np.unique(np.asarray(beats))
    kept = [beats[0]]
    for b in beats[1:]:
        if b - kept[-1] > 0.25 * fs:
            kept.append(b)
    t = np.asarray(kept) / fs
    rr = np.diff(t)
    local = pd.Series(rr).rolling(9, center=True, min_periods=3).median().to_numpy()
    ok = (rr > 0.3) & (rr < 2.0) & (np.abs(rr - local) <= 0.3 * local)
    return t[1:][ok] / 60.0, 60.0 / rr[ok]


def _style_axes(fig, height, margin=None, legend=False):
    fig.update_layout(
        height=height,
        margin=margin or dict(l=64, r=16, t=30, b=44),
        paper_bgcolor=PANEL, plot_bgcolor=PANEL,
        font=dict(family=FONT_FAMILY, size=13, color=INK),
        hoverlabel=dict(font=dict(family=FONT_FAMILY, size=13, color=INK), bgcolor='#FFFFFF', bordercolor=INK_MUTED,
                        align='left'),
        showlegend=legend,
    )
    axis = dict(showline=True, linecolor=RULE, ticks='outside', tickcolor=RULE, zeroline=False,
                gridcolor='#EDF0F4', title_font=dict(size=13, color=INK_MUTED), tickfont=dict(size=12, color=INK_MUTED))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def _mark_seizures(fig, seizure_intervals, x0, x1, label=True, **kwargs):
    for i, (s, e) in enumerate(seizure_intervals or []):
        s_min, e_min = s / 60, e / 60
        if s_min < x1 and e_min > x0:
            fig.add_vrect(x0=max(s_min, x0), x1=min(e_min, x1), fillcolor=EVENT_FILL,
                          line=dict(color=EVENT, width=1), layer='below', **kwargs)
            if label and i == 0:
                fig.add_annotation(x=max(s_min, x0), y=1.0, yref='paper', xanchor='left', yanchor='bottom',
                                   text='Recorded seizure', showarrow=False, font=dict(color=EVENT, size=12))


def create_overview_figure(hr_t, hr_bpm, total_min, window_start, window_end, seizure_intervals):
    """Heart rate across the whole recording, with the selected window and recorded seizures."""
    fig = go.Figure()
    if len(hr_t):
        edges = np.arange(0, total_min + 1 / 6, 1 / 6)  # 10-second bins
        idx = np.digitize(hr_t, edges)
        xs, ys = [], []
        for k in range(1, len(edges)):
            m = idx == k
            if m.sum() >= 3:
                xs.append((edges[k - 1] + edges[k]) / 2)
                ys.append(float(np.median(hr_bpm[m])))
        fig.add_trace(go.Scatter(x=xs, y=ys, mode='lines', line=dict(color=INK, width=1.6),
                                 hovertemplate='%{x:.1f} min: %{y:.0f} bpm<extra></extra>'))
    # The selected window is the teal box; it is named in the text above the chart rather
    # than with an in-chart label, which collided with the seizure label on a phone.
    fig.add_vrect(x0=window_start, x1=window_end, fillcolor=CLEAR_TINT,
                  line=dict(color=CLEAR, width=1.5), layer='below')
    _mark_seizures(fig, seizure_intervals, 0, total_min)
    _style_axes(fig, 210, margin=dict(l=64, r=16, t=30, b=44))
    fig.update_xaxes(title_text='Time in recording (min)', range=[0, total_min])
    fig.update_yaxes(title_text='Heart rate (bpm)')
    fig.update_layout(hovermode='x')
    return fig


def create_window_figure(filtered_ecg, fs, window_start, window_end, seizure_intervals, hr_t, hr_bpm):
    """The selected 10 minutes: ECG on paper-style grid, with beat-by-beat heart rate below."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.66, 0.34], vertical_spacing=0.07)
    a, b = int(window_start * 60 * fs), int(window_end * 60 * fs)
    t, y = minmax_downsample(np.asarray(filtered_ecg[a:b]) * V_TO_MV, fs, max_points=6000, time_scale=1 / 60)
    fig.add_trace(go.Scatter(x=t + window_start, y=y, mode='lines', line=dict(color=INK, width=0.8),
                             hovertemplate='%{x:.2f} min: %{y:.2f} mV<extra></extra>'), row=1, col=1)
    if len(hr_t):
        m = (hr_t >= window_start) & (hr_t <= window_end)
        fig.add_trace(go.Scatter(x=hr_t[m], y=hr_bpm[m], mode='lines', line=dict(color=INK, width=1.3),
                                 hovertemplate='%{x:.2f} min: %{y:.0f} bpm<extra></extra>'), row=2, col=1)
    for s, e in seizure_intervals or []:
        s_min, e_min = s / 60, e / 60
        if s_min < window_end and e_min > window_start:
            fig.add_vrect(x0=max(s_min, window_start), x1=min(e_min, window_end), fillcolor=EVENT_FILL,
                          line=dict(color=EVENT, width=1), layer='below', row='all', col=1)
            fig.add_annotation(x=max(s_min, window_start), y=1.0, yref='paper', xanchor='left', yanchor='bottom',
                               text='Recorded seizure', showarrow=False, font=dict(color=EVENT, size=12))
            break
    _style_axes(fig, 440, margin=dict(l=64, r=16, t=30, b=44))
    # ECG paper: major lines every minute and 0.5 mV, minor every 12 s and 0.1 mV
    fig.update_xaxes(gridcolor=CHART_GRID_MAJOR, dtick=1, minor=dict(dtick=0.2, showgrid=True, gridcolor=CHART_GRID_MINOR),
                     range=[window_start, window_end], row=1, col=1)
    fig.update_yaxes(title_text='ECG (mV)', gridcolor=CHART_GRID_MAJOR, dtick=0.5,
                     minor=dict(dtick=0.1, showgrid=True, gridcolor=CHART_GRID_MINOR), row=1, col=1)
    fig.update_xaxes(title_text='Time in recording (min)', dtick=1, range=[window_start, window_end], row=2, col=1)
    fig.update_yaxes(title_text='Heart rate (bpm)', row=2, col=1)
    fig.update_layout(hovermode='x')
    return fig


AI_PART = '#CDD4DE'    # slate: the AI model's share of a bar
RULES_PART = CLEAR     # teal: the patient rules' share of a bar


def score_parts(seg, alpha):
    """
    Split a segment's final score into what came from the AI model and what came
    from the patient-specific rules, using the same weighting as compute_hybrid_score:
    the AI weight alpha shrinks when the model is unsure (probability near 0.5).
    """
    ai, rules = float(seg['ai_prob']), float(seg['heuristic_score'])
    weight = alpha * (0.5 + 0.5 * abs(ai - 0.5) * 2.0)
    return weight * ai, (1.0 - weight) * rules, weight


def segment_overlaps(seg, intervals):
    return any(seg['start_min'] * 60 < e and seg['end_min'] * 60 > s for s, e in intervals or [])


def create_segment_score_figure(valid_segments, confidence_threshold, seizure_intervals, alpha):
    """
    One row per 2-minute segment, earliest at the top. Each bar is the final score,
    split into the AI model's part (grey) and the patient rules' part (teal), so it
    shows both how high a segment scored and why. The dashed line is the flag threshold.
    """
    n = len(valid_segments)
    ys = list(range(n))
    labels = [f"{s['start_min']:.0f}–{s['end_min']:.0f} min" for s in valid_segments]
    parts = [score_parts(s, alpha) for s in valid_segments]
    ai_part = [p[0] for p in parts]
    rule_part = [p[1] for p in parts]
    hover = [
        (f"<b>{lab}</b>: final score {s['final_score']:.2f}, {'flagged' if s['final_risk'] else 'not flagged'}<br>"
         f"AI part {a:.2f} = weight {w:.2f} × AI probability {s['ai_prob']:.2f}<br>"
         f"Rules part {r:.2f} = weight {1 - w:.2f} × rule score {s['heuristic_score']:.2f}<br>"
         f"{readable_reason(s['rules_triggered'])}")
        for lab, s, (a, r, w) in zip(labels, valid_segments, parts)
    ]
    end_text = [f"{s['final_score']:.2f}  flagged" if s['final_risk'] else f"{s['final_score']:.2f}"
                for s in valid_segments]
    end_color = [FLAGGED_TEXT if s['final_risk'] else INK_MUTED for s in valid_segments]

    fig = go.Figure()
    # Rows that overlap the recorded seizure get a purple band behind the bars
    seizure_rows = [i for i, s in enumerate(valid_segments) if segment_overlaps(s, seizure_intervals)]
    for i in seizure_rows:
        fig.add_hrect(y0=i - 0.5, y1=i + 0.5, fillcolor=EVENT_FILL, line_width=0, layer='below')

    fig.add_trace(go.Bar(
        y=ys, x=ai_part, orientation='h', name='From the AI model', marker=dict(color=AI_PART),
        hovertext=hover, hoverinfo='text', width=0.62))
    fig.add_trace(go.Bar(
        y=ys, x=rule_part, orientation='h', name="From this patient's rules", marker=dict(color=RULES_PART),
        hovertext=hover, hoverinfo='text', width=0.62,
        text=end_text, textposition='outside', cliponaxis=False,
        textfont=dict(color=end_color, size=13, family=FONT_FAMILY)))
    # Drawn behind the bars so the value labels at the bar ends stay readable on narrow screens
    fig.add_vline(x=confidence_threshold, line=dict(color=FLAGGED, width=1.5, dash='dash'), layer='below')
    fig.add_annotation(x=confidence_threshold, y=-0.5, yref='y', xanchor='left', yanchor='bottom',
                       text=f' Flag above {confidence_threshold:.2f}', showarrow=False,
                       font=dict(color=FLAGGED_TEXT, size=12))

    _style_axes(fig, 120 + 38 * n, margin=dict(l=96, r=24, t=56, b=48), legend=True)
    fig.update_layout(barmode='stack', bargap=0.3, hovermode='closest',
                      legend=dict(orientation='h', x=0, xanchor='left', y=1.0, yanchor='bottom',
                                  font=dict(size=13, color=INK), traceorder='normal'))
    fig.update_xaxes(title_text='Final score (0 to 1)', range=[0, 1.13],
                     tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1.0], tickformat='.1f')
    fig.update_yaxes(tickvals=ys, ticktext=labels, autorange='reversed', showgrid=False, ticks='',
                     tickfont=dict(size=13, color=INK))
    return fig


RULE_MEANINGS = [
    ('SDNN', "overall heart-rate variability (SDNN) above this patient's limit"),
    ('RMSSD', "beat-to-beat variability (RMSSD) above this patient's limit"),
    ('LF/HF', 'a shift in the LF/HF balance of the nervous system'),
    ('HR jump', 'a sudden rise in heart rate'),
    ('HR Jump', 'a sudden rise in heart rate'),
    ('Brady', 'a slow heart rate'),
    ('Volatility', 'high variability for a typical adult'),
]


def explain_scores(valid_segments, confidence_threshold, seizure_intervals, alpha):
    """A few plain sentences, written from the numbers, on what drove this window's scores."""
    parts = [score_parts(s, alpha) for s in valid_segments]
    flagged = [s for s in valid_segments if s['final_risk']]
    sentences = []

    if alpha > 0:
        ai_lo, ai_hi = min(p[0] for p in parts), max(p[0] for p in parts)
        if ai_hi - ai_lo < 0.1:
            sentences.append(
                f"The AI model adds {ai_lo:.2f}–{ai_hi:.2f} to every segment, almost the same whatever the ECG shows "
                f"(it was trained on synthetic data), so the patient's rules decide which segments cross {confidence_threshold:.2f}.")
        else:
            sentences.append(f"The AI model adds between {ai_lo:.2f} and {ai_hi:.2f}, depending on the segment.")
    else:
        sentences.append("The AI model is switched off (weight 0), so the scores come from the patient's rules alone.")

    if flagged:
        counts = {}
        for s in flagged:
            seen = set()
            for key, meaning in RULE_MEANINGS:
                if key in (s['rules_triggered'] or '') and meaning not in seen:
                    seen.add(meaning)
                    counts[meaning] = counts.get(meaning, 0) + 1
        sentence = f"{len(flagged)} of {len(valid_segments)} segments crossed {confidence_threshold:.2f}."
        if counts:
            ranked = sorted(counts.items(), key=lambda kv: -kv[1])
            listed = [f"{meaning} (in {c} of them)" for meaning, c in ranked[:3]]
            sentence += " The rules that fired: " + "; ".join(listed) + "."
        sentences.append(sentence)
        during = sum(segment_overlaps(s, seizure_intervals) for s in flagged)
        if seizure_intervals:
            if len(flagged) == 1:
                sentences.append("The flagged segment " + ("overlaps" if during else "does not overlap")
                                 + " the recorded seizure.")
            elif during == 0:
                sentences.append("None of the flagged segments overlap the recorded seizure.")
            elif during == len(flagged):
                sentences.append("All of the flagged segments overlap the recorded seizure.")
            else:
                sentences.append(f"{during} of the {len(flagged)} flagged segments overlap the recorded seizure.")
    else:
        best = max(valid_segments, key=lambda s: s['final_score'])
        sentences.append(f"No segment crossed {confidence_threshold:.2f}; the highest was {best['final_score']:.2f} "
                         f"at {best['start_min']:.0f}–{best['end_min']:.0f} min.")
    return " ".join(sentences)


def create_biomarker_trends(valid_segments):
    """
    Heart rate, SDNN and LF/HF across the window's segments, as three separate small charts.
    They are shown in Streamlit columns: side by side on a wide screen, stacked on a phone.
    Each chart's title names the measure, so the axes stay short.
    """
    if not valid_segments:
        return []
    mids = [(s['start_min'] + s['end_min']) / 2 for s in valid_segments]

    def metric(seg, domain, key):
        values = seg['hrv_metrics'].get(domain, {})
        v = values.get(key, np.nan) if 'Error' not in values else np.nan
        return np.nan if v is None else v

    series = [
        ('Heart rate (bpm)', [metric(s, 'Time Domain', 'Mean HR (bpm)') for s in valid_segments]),
        ('SDNN (ms)', [metric(s, 'Time Domain', 'SDNN (ms)') for s in valid_segments]),
        ('LF/HF ratio', [metric(s, 'Frequency Domain', 'LF/HF Ratio') for s in valid_segments]),
    ]
    figures = []
    for name, values in series:
        fig = go.Figure(go.Scatter(x=mids, y=values, mode='lines+markers', line=dict(color=INK, width=1.8),
                                   marker=dict(size=6), hovertemplate=f'%{{x:.0f}} min: %{{y:.1f}}<extra></extra>'))
        _style_axes(fig, 230, margin=dict(l=48, r=12, t=36, b=40))
        fig.update_layout(title=dict(text=name, x=0, xanchor='left', y=0.97, font=dict(size=14, color=INK)))
        fig.update_xaxes(title_text='Minute in recording', dtick=2)
        figures.append(fig)
    return figures


def readable_reason(rules_triggered):
    """Turn the rule engine's terse trigger string into plain language."""
    text = rules_triggered or ''
    replacements = [
        ('Nominal (adaptive)', "Within this patient's normal range"),
        ('Nominal (population)', 'Within typical ranges'),
        ('CONFLICTING SIGNALS', 'AI and rules disagree'),
        ('HR jump', 'Heart-rate jump'), ('HR Jump', 'Heart-rate jump'),
        ('Brady', 'Slow heart rate'), ('Volatility', 'Variability'),
        (' [pop]', ''), (', thr ', ', limit '), (' | ', '; '),
    ]
    for old, new in replacements:
        text = text.replace(old, new)
    # "SDNN: 100% (194.6, limit 123.7)" -> "SDNN 194.6 vs limit 123.7"; "Slow heart rate: 40% (48 BPM)" -> "Slow heart rate 48 BPM"
    text = re.sub(r'([A-Za-z][\w /\-]*): \d+% \(([^,()]+), limit ([^)]+)\)', r'\1 \2 vs limit \3', text)
    text = re.sub(r'([A-Za-z][\w /\-]*): \d+% \(([^)]+)\)', r'\1 \2', text)
    return text


def segment_table(valid_segments):
    """One row per segment: result, the three scores, signal quality, a mini ECG and the reasons."""
    rows = []
    for s in valid_segments:
        td = s['hrv_metrics'].get('Time Domain', {})
        _, spark = minmax_downsample(np.asarray(s['filtered_ecg']) * V_TO_MV, s['fs'], max_points=180)
        rows.append({
            'Segment': f"{s['start_min']:.0f}–{s['end_min']:.0f} min",
            'Result': 'Flagged' if s['final_risk'] else 'Clear',
            'Final': float(s['final_score']),
            'Rules': float(s['heuristic_score']),
            'AI': float(s['ai_prob']),
            'Quality': float(s.get('sqi', np.nan)),
            'HR': td.get('Mean HR (bpm)', np.nan) if 'Error' not in td else np.nan,
            'ECG': np.round(spark, 3).tolist(),
            'Why': readable_reason(s['rules_triggered']),
        })
    return pd.DataFrame(rows)


SEGMENT_TABLE_CONFIG = {
    'Segment': st.column_config.TextColumn(width='small', pinned=True),  # stays visible when the table scrolls sideways
    'Result': st.column_config.TextColumn(width='small'),
    'Final': st.column_config.ProgressColumn('Final', min_value=0.0, max_value=1.0, format='%.2f', width='small',
                                             help='Final score; above the threshold the segment is flagged'),
    'Rules': st.column_config.ProgressColumn('Rules', min_value=0.0, max_value=1.0, format='%.2f', width='small',
                                             help='Patient-specific rule score'),
    'AI': st.column_config.ProgressColumn('AI', min_value=0.0, max_value=1.0, format='%.2f', width='small',
                                          help='AI model probability (the model is trained on synthetic data)'),
    'Quality': st.column_config.NumberColumn('Quality', format='%.2f', width='small',
                                             help='Signal quality from 0 to 1. Below 0.3 a segment is skipped; below 0.5 it is marked low quality.'),
    'HR': st.column_config.NumberColumn('HR', format='%.0f', width='small', help='Mean heart rate in the segment (bpm)'),
    'ECG': st.column_config.LineChartColumn('ECG', width='medium'),
    'Why': st.column_config.TextColumn('Why', width='large'),
}


# ============================================================================
# PDF EXPORT FUNCTION
# ============================================================================
def generate_pdf_report(segment_results, baseline_metrics, window_start, window_end, filename, baseline_duration):
    """Generates a PDF report in memory using ReportLab."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, leftMargin=0.5*inch, rightMargin=0.5*inch, topMargin=0.5*inch, bottomMargin=0.5*inch)
    story = []
    styles = getSampleStyleSheet()
    
    # Title
    story.append(Paragraph("🧠 NeuroAlert Analysis Report", styles['h1']))
    story.append(Spacer(1, 12))
    
    # Summary
    story.append(Paragraph(f"<b>File:</b> {filename}", styles['Normal']))
    story.append(Paragraph(f"<b>Analyzed Window:</b> {window_start:.1f} - {window_end:.1f} minutes", styles['Normal']))
    story.append(Spacer(1, 12))
    
    # Baseline
    story.append(Paragraph("Patient Baseline", styles['h2']))
    if baseline_metrics:
        bm = baseline_metrics
        lfhf_mean = bm['LFHF']['mean']
        lfhf_std = bm['LFHF']['std']
        lfhf_valid = bm['LFHF']['n_valid']
        lfhf_str = f"{lfhf_mean:.2f} ± {lfhf_std:.2f} (n={lfhf_valid})" if not np.isnan(lfhf_mean) else "N/A"
        
        baseline_data = [
            ["Baseline Duration", f"{baseline_duration:.1f} minutes"],
            ["Mean SDNN", f"{bm['SDNN']['mean']:.1f} ± {bm['SDNN']['std']:.1f} ms"],
            ["Mean HR", f"{bm['Mean_HR']['mean']:.1f} ± {bm['Mean_HR']['std']:.1f} bpm"],
            ["Mean LF/HF", lfhf_str],
        ]
        tbl = Table(baseline_data, colWidths=[2*inch, 3*inch])
        tbl.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor(SECONDARY_COLOR)),
            ('GRID', (0, 0), (-1, -1), 1, colors.HexColor(PRIMARY_COLOR)),
            ('BOX', (0, 0), (-1, -1), 1, colors.HexColor(PRIMARY_COLOR)),
        ]))
        story.append(tbl)
    else:
        story.append(Paragraph("Baseline not computed or invalid.", styles['Normal']))
    
    story.append(Spacer(1, 12))
    
    # Segment Results
    story.append(Paragraph("Segment-by-Segment Analysis", styles['h2']))
    
    for seg in segment_results:
        if seg is None:
            continue
        
        story.append(Paragraph(f"Segment {seg['segment_idx']} ({seg['start_min']:.1f} - {seg['end_min']:.1f} min)", styles['h3']))
        
        # Risk Summary
        final_risk_str = "HIGH" if seg['final_risk'] == 1 else "LOW"
        risk_data = [
            ["Final Risk", final_risk_str],
            ["Final Score", f"{seg['final_score']*100:.1f}%"],
            ["AI Probability", f"{seg['ai_prob']*100:.1f}%"],
            ["Heuristic Score", f"{seg['heuristic_score']*100:.1f}%"],
            ["Rules Triggered", Paragraph(seg['rules_triggered'], styles['BodyText'])],
        ]
        tbl = Table(risk_data, colWidths=[2*inch, 5*inch])
        tbl.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor(LIGHT_BORDER)),
            ('GRID', (0, 0), (-1, -1), 1, colors.HexColor(SECONDARY_COLOR)),
            ('BOX', (0, 0), (-1, -1), 1, colors.HexColor(PRIMARY_COLOR)),
            ('VALIGN', (0, 4), (-1, -1), 'TOP'),
        ]))
        story.append(tbl)
        story.append(Spacer(1, 6))

        # Biomarkers
        hrv = seg['hrv_metrics']
        
        def make_metric_table(domain_name, metrics):
            data = []
            keys = list(metrics.keys())
            for i in range(0, len(keys), 2):
                key1 = keys[i]
                val1 = f"{metrics[key1]:.2f}" if isinstance(metrics[key1], float) else str(metrics[key1])
                key2 = keys[i+1] if i+1 < len(keys) else ""
                val2 = f"{metrics[keys[i+1]]:.2f}" if i+1 < len(keys) and isinstance(metrics[keys[i+1]], float) else (str(metrics[keys[i+1]]) if i+1 < len(keys) else "")
                data.append([key1, val1, key2, val2])
            
            t = Table(data, colWidths=[1.75*inch, 1*inch, 1.75*inch, 1*inch])
            t.setStyle(TableStyle([
                ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                ('BACKGROUND', (0, 0), (0, -1), colors.HexColor(LIGHT_BORDER)),
                ('BACKGROUND', (2, 0), (2, -1), colors.HexColor(LIGHT_BORDER)),
                ('ALIGN', (1, 0), (1, -1), 'RIGHT'),
                ('ALIGN', (3, 0), (3, -1), 'RIGHT'),
            ]))
            return t
        
        if 'Error' not in hrv['Time Domain']:
            story.append(Paragraph("Time Domain", styles['h4']))
            story.append(make_metric_table("Time Domain", hrv['Time Domain']))
        if 'Error' not in hrv['Frequency Domain']:
            story.append(Paragraph("Frequency Domain", styles['h4']))
            story.append(make_metric_table("Frequency Domain", hrv['Frequency Domain']))
        if 'Error' not in hrv['Nonlinear']:
            story.append(Paragraph("Nonlinear", styles['h4']))
            story.append(make_metric_table("Nonlinear", hrv['Nonlinear']))
        
        story.append(Spacer(1, 12))

    doc.build(story)
    buffer.seek(0)
    return buffer

# ============================================================================
# FILE I/O
# ============================================================================

@st.cache_data(show_spinner=False)
def read_edf_file(file_bytes, filename):
    """Read an EDF file (raw bytes) and extract its ECG channel."""
    if not EDF_SUPPORT:
        st.error("⚠️ MNE library not installed")
        return None, None, None, None
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.edf') as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        raw = mne.io.read_raw_edf(tmp_path, preload=True, verbose=False)
        fs = raw.info['sfreq']
        channels = raw.ch_names

        # Find ECG channel
        ecg_channel = None
        ecg_keywords = ['ECG', 'EKG', 'CARDIO', 'HEART']
        for ch in channels:
            if any(keyword in ch.upper() for keyword in ecg_keywords):
                ecg_channel = ch
                break
        if ecg_channel is None:
            ecg_channel = channels[0]
            st.warning(f"⚠️ No ECG channel detected. Using first channel: {ecg_channel}")
        
        ecg_data = raw.get_data(picks=[ecg_channel])[0]
        
        # Auto-resample 512Hz to 256Hz
        if fs > 256:
            ecg_data, fs = resample_signal(ecg_data, fs, target_fs=256)
        
        return ecg_data, fs, channels, filename
    except Exception as e:
        st.error(f"⚠️ Error: {str(e)}")
        return None, None, None, None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except:
                pass

@st.cache_resource
def load_model_and_scaler():
    """Load ML model and scaler with XGBoost error handling."""
    model = None
    scaler = None
    model_error = None
    
    model_path = os.path.join(APP_DIR, 'neuroalert_hybrid_ecg_only.pkl')
    scaler_path = os.path.join(APP_DIR, 'scaler.pkl')

    # Try to load model
    try:
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
    except FileNotFoundError:
        model_error = "Model file not found. Running in Heuristic-Only Mode."
    except ImportError as e:
        if 'xgboost' in str(e).lower() or 'xgb' in str(e).lower():
            model_error = "XGBoost library missing. Running in Heuristic-Only Mode."
        else:
            model_error = f"Error loading model: {str(e)}. Running in Heuristic-Only Mode."
    except Exception as e:
        model_error = f"Error loading model: {str(e)}. Running in Heuristic-Only Mode."
    
    # Try to load scaler
    try:
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
    except Exception:
        try:
            scaler = joblib.load(scaler_path)
        except Exception:
            if not model_error:
                st.sidebar.warning("⚠️ Scaler 'scaler.pkl' not found. AI predictions may be inaccurate.")
    
    return model, scaler, model_error

model, scaler, model_error = load_model_and_scaler()

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================
if 'window_start_minutes' not in st.session_state:
    st.session_state.window_start_minutes = 0.0
if 'demo_mode_active' not in st.session_state:
    st.session_state.demo_mode_active = False
if 'analyzed_windows' not in st.session_state:
    st.session_state.analyzed_windows = []

# ============================================================================
# SIDEBAR CONTROLS
# ============================================================================
with st.sidebar:
    st.markdown("### Settings")
    if model_error:
        st.warning(model_error)
    else:
        st.caption("AI model and feature scaler loaded." if scaler else "AI model loaded; feature scaler missing.")

    st.markdown("### Scoring")
    confidence_threshold = st.slider(
        "Flag a segment above this score",
        min_value=0.3, max_value=0.9, value=CONFIDENCE_THRESHOLD_DEFAULT, step=0.05,
        help="Each 2-minute segment gets a final score from 0 to 1. Segments above this value are flagged."
    )
    alpha_ai_weight = st.slider(
        "AI weight (α)",
        min_value=0.0, max_value=1.0, value=ALPHA_AI_WEIGHT_DEFAULT, step=0.1,
        help="1.0 uses only the AI model, 0.0 only the patient-specific rules. The AI's weight shrinks further when it is unsure."
    )
    st.caption(f"Final score = {alpha_ai_weight:.1f} × AI probability + {1 - alpha_ai_weight:.1f} × rule score, before the confidence adjustment.")

    st.markdown("### Alerting")
    enable_smoothing = st.checkbox("Require several flagged segments", value=True,
                                   help="Cuts one-off false alarms: a window is high risk only when enough segments are flagged.")
    required_positive = 1
    if enable_smoothing:
        required_positive = st.select_slider("Flagged segments needed per window", options=[1, 2, 3, 4, 5], value=2)

    st.markdown("### Patient baseline")
    use_adaptive = st.checkbox("Use this patient's own baseline", value=True,
                               help="Learns normal heart-rate variability from the start of the recording. Without it, population thresholds are used.")
    baseline_duration = BASELINE_DURATION_MIN_DEFAULT
    threshold_multiplier = ADAPTIVE_THRESHOLD_MULTIPLIER_DEFAULT
    if use_adaptive:
        baseline_duration = st.slider("Baseline length (min)", min_value=5.0, max_value=30.0, value=BASELINE_DURATION_MIN_DEFAULT, step=0.5)
        threshold_multiplier = st.slider("Limit = baseline mean + k × SD, with k =", min_value=1.0, max_value=3.0, value=ADAPTIVE_THRESHOLD_MULTIPLIER_DEFAULT, step=0.1)

    st.markdown("### Segments")
    segment_duration_setting = st.slider("Segment length (s)", min_value=60, max_value=300, value=ANALYSIS_SEGMENT_DURATION_SEC, step=10)
    segment_overlap_setting = st.slider("Segment overlap (s)", min_value=0, max_value=120, value=ANALYSIS_SEGMENT_OVERLAP_SEC, step=10)

    st.markdown("### View")
    display_mode = st.radio("Results view", ["Research", "Clinical"], horizontal=True,
                            help="Research shows every score and biomarker. Clinical shows the verdict and suggested steps only.")
    demo_mode = st.checkbox("Auto-advance the window", value=st.session_state.demo_mode_active,
                            help="Analyzes a window, waits 3 seconds, moves on by 1 minute, and repeats.")

    st.caption("For research and education only. Not a medical device.")


# ============================================================================
# WINDOW ANALYSIS (UI-independent, also used by evaluate_recording.py)
# ============================================================================
def analyze_window(window_ecg, fs, window_start_minutes, *, model=None, scaler=None,
                   adaptive_thresholds=None, baseline_metrics=None,
                   alpha=ALPHA_AI_WEIGHT_DEFAULT, confidence_threshold=CONFIDENCE_THRESHOLD_DEFAULT,
                   seg_dur=ANALYSIS_SEGMENT_DURATION_SEC, seg_overlap=ANALYSIS_SEGMENT_OVERLAP_SEC,
                   window_len_sec=600, on_progress=None):
    """
    Score one analysis window segment by segment.

    Each segment is filtered, R-peaks are detected, low-quality segments are skipped,
    then the AI probability and the heuristic score are fused into one risk score.
    Patient-adaptive rules are used when `adaptive_thresholds` is given, population
    rules otherwise. Returns (segment_results, skipped_messages); skipped segments
    appear as None in segment_results.
    """
    seg_stride = max(10, seg_dur - seg_overlap)
    num_segments = max(1, int((window_len_sec - seg_dur) / seg_stride) + 1)
    current_alpha = alpha if model is not None else 0.0  # heuristic-only mode without a model

    segment_results, skipped_messages = [], []
    prev_metrics = None

    for seg_idx in range(num_segments):
        seg_start_sec = seg_idx * seg_stride
        seg_end_sec = seg_start_sec + seg_dur
        seg_start_sample = int(seg_start_sec * fs)
        seg_end_sample = min(int(seg_end_sec * fs), len(window_ecg))
        if seg_start_sample >= len(window_ecg):
            break

        if on_progress is not None:
            on_progress(seg_idx, num_segments)

        segment_ecg = window_ecg[seg_start_sample:seg_end_sample]
        features, hrv_metrics, filtered_seg_ecg, peaks, feature_mask = extract_comprehensive_hrv_features(segment_ecg, fs)

        # SQI gating: reject low-quality segments instead of guessing
        seg_sqi = hrv_metrics.get('Signal Quality', {}).get('SQI', 1.0)
        if seg_sqi < SQI_REJECT_THRESHOLD:
            skipped_messages.append(f"Segment {seg_idx + 1}: Poor signal quality (SQI={seg_sqi:.2f}). Skipping.")
            segment_results.append(None)
            continue
        if hrv_metrics['Signal Quality'].get('R-peaks Detected', 0) < MIN_SEGMENT_PEAKS:
            skipped_messages.append(f"Segment {seg_idx + 1}: Too few R-peaks ({len(peaks)}). Skipping.")
            segment_results.append(None)
            continue

        # Feature imputation before model prediction
        imputed_features, confidence_modifier = impute_missing_features(features, feature_mask, baseline_metrics)

        # AI model probability
        ai_prob = 0.0
        if model is not None and scaler is not None:
            try:
                features_scaled = scaler.transform(imputed_features.reshape(1, -1))
                ai_prob = model.predict_proba(features_scaled)[0][1] * confidence_modifier
            except Exception:
                ai_prob = 0.0

        # Heuristic score
        if adaptive_thresholds is not None:
            heuristic_score, rules_triggered = evaluate_with_adaptive_heuristics(hrv_metrics, adaptive_thresholds, prev_metrics)
        else:
            heuristic_score, rules_triggered = check_biomarker_heuristics_population(hrv_metrics, prev_metrics)

        # Confidence-weighted fusion
        final_score, conflict_flag = compute_hybrid_score(ai_prob, heuristic_score, current_alpha)
        final_risk = 1 if final_score >= confidence_threshold else 0

        extra_flags = []
        if seg_sqi < SQI_LOW_CONFIDENCE_THRESHOLD:
            extra_flags.append(f"Low SQI ({seg_sqi:.2f})")
        if conflict_flag:
            extra_flags.append("CONFLICTING SIGNALS")
        if confidence_modifier < 1.0:
            extra_flags.append(f"Imputed ({confidence_modifier:.0%} conf)")
        if extra_flags:
            if rules_triggered in ("Nominal (adaptive)", "Nominal (population)"):
                rules_triggered = ", ".join(extra_flags)
            else:
                rules_triggered = rules_triggered + " | " + ", ".join(extra_flags)

        segment_results.append({
            'segment_idx': seg_idx + 1,
            'start_min': window_start_minutes + seg_start_sec / 60,
            'end_min': window_start_minutes + seg_end_sec / 60,
            'ai_prob': ai_prob,
            'heuristic_score': heuristic_score,
            'final_score': final_score,
            'rules_triggered': rules_triggered,
            'final_risk': final_risk,
            'hrv_metrics': hrv_metrics,
            'filtered_ecg': filtered_seg_ecg,
            'fs': fs,
            'sqi': seg_sqi,
            'feature_completeness': sum(feature_mask) / len(feature_mask) * 100 if feature_mask else 0
        })
        prev_metrics = hrv_metrics

    return segment_results, skipped_messages


def window_verdict(valid_segments, enable_smoothing=True, required_positive=2):
    """Temporal smoothing: a window is high risk only if enough segments are flagged."""
    positive_segments = sum(1 for s in valid_segments if s['final_risk'] > 0)
    if enable_smoothing:
        return (1 if positive_segments >= required_positive else 0), positive_segments
    return (1 if positive_segments > 0 else 0), positive_segments


# ============================================================================
# PAGE SECTIONS
# ============================================================================
@st.cache_resource(show_spinner=False)
def hero_strip_svg():
    """An 8-second strip of real ECG from the sample recording, drawn on ECG paper."""
    if not os.path.exists(SAMPLE_EDF_PATH):
        return None
    try:
        with open(SAMPLE_EDF_PATH, 'rb') as f:
            ecg, fs, _, _ = read_edf_file(f.read(), os.path.basename(SAMPLE_EDF_PATH))
        if ecg is None:
            return None
        start = int(120 * fs)  # a calm stretch two minutes in
        strip = bandpass_filter(ecg[start:start + int(12 * fs)], 0.5, 40, fs, order=3) * V_TO_MV
        return ecg_strip_svg(strip, fs, start_s=2.0, seconds=8.0)
    except Exception:
        return None


HOW_IT_WORKS = """
**Pipeline, per 10-minute window**
1. Read the ECG channel from the EDF file (resampled to 256 Hz).
2. Remove 50/60 Hz mains noise and the DC offset, then band-pass filter (0.5–40 Hz).
3. Detect heartbeats (R-peaks) with the Pan–Tompkins algorithm.
4. Score each 2-minute segment with a signal-quality index; noisy segments are skipped instead of guessed.
5. Compute 15 heart-rate-variability features (SDNN, RMSSD, pNN50, LF/HF power, and more).
6. Combine an XGBoost probability with patient-specific rules learned from the first 10 minutes. The rules carry more weight whenever the model is unsure.
7. Raise an alert only when several segments in the window are flagged.

**Status, honestly**
- The signal processing and patient-baseline rules run on real ECG. On the sample recording, the rule score stays near 0 for the calm first 16 minutes and rises to about 0.36 during and after the seizure.
- The bundled XGBoost model is trained on synthetic HRV features, so it shows the training and serving pipeline. On the sample recording it scores 0.93–0.96 in every window, so it does not yet tell seizure from calm. Training it on real, patient-split ECG is the next step.
- On the sample recording the app flags the seizure but gives no early warning. One recording is a walkthrough, not an accuracy estimate.
- This is not a medical device and has not been clinically validated.
"""


LOGO_BLEND = '#5E6FA8'  # soft slate-blue between teal and coral (a straight blend turns brown)


def logo_svg():
    """
    The NeuroAlert mark, drawn from the owner's sketch: one ECG complex that spells NA.
    The baseline runs in from the left and rises straight into the N's left leg, falls
    below the baseline (the N's diagonal), then one long stroke climbs to the second peak:
    it is both the N's right leg and the A's left leg. The A's right leg falls past the
    baseline and ends low. The baseline restarts where it crosses the shared stroke and
    runs to the right edge, forming the A's crossbar.

    Colour, not weight, makes the letters stand out (every stroke is the same width):
    the N and the baseline before it are in the site's teal ("Neuro"); the A, its crossbar
    and the baseline after it are in the site's coral flag colour ("Alert"); the shared
    stroke runs as a gradient from teal through soft slate-blue to coral.
    """
    # Letters are about 0.6 of their first width (normal letter proportions), with a short
    # baseline lead-in (x 12 to 20) and lead-out (to x 48.5, about 8 past the A's right leg).
    # The view box is trimmed to that span. Crossbar starts where y = 15 meets the shared
    # stroke: 29.66 + 6.54 * 10/22 = 32.63.
    common = "fill='none' stroke-width='2.3' stroke-linejoin='round' stroke-linecap='round'"
    return (
        "<svg viewBox='10.5 0 39.5 28' role='img' aria-label='NeuroAlert logo'>"
        "<defs><linearGradient id='na-n-to-a' gradientUnits='userSpaceOnUse' x1='29.66' y1='25' x2='36.2' y2='3'>"
        f"<stop offset='0' stop-color='{CLEAR}'/><stop offset='0.5' stop-color='{LOGO_BLEND}'/>"
        f"<stop offset='1' stop-color='{FLAGGED}'/></linearGradient></defs>"
        f"<path d='M12 15 L20 15 L24.74 3 L29.66 25' stroke='{CLEAR}' {common}/>"           # baseline in, then the N
        f"<path d='M29.66 25 L36.2 3' stroke='url(#na-n-to-a)' {common}/>"                  # shared stroke, N into A
        f"<path d='M36.2 3 L43.7 25 M32.63 15 L48.5 15' stroke='{FLAGGED}' {common}/>"      # A, crossbar, baseline out
        "</svg>"
    )


def render_hero():
    svg = hero_strip_svg()
    strip = (f"<figure class='na-strip'><div class='na-paper'>{svg}</div><figcaption>Real ECG from the sample "
             f"recording, drawn on standard ECG paper at 25 mm/s and 10 mm/mV.</figcaption></figure>") if svg else ""
    st.markdown(f"""
<div class='na-hero'>
  <div class='na-top'><span class='na-brand'>{logo_svg()}NeuroAlert</span><a href='{GITHUB_URL}' target='_blank' rel='noopener'><span class='na-long'>Source code on </span>GitHub</a></div>
  <h1>Seizure-risk screening from a single ECG lead</h1>
  <p class='na-lede'>A research prototype. It follows heart-rate variability against the patient's own baseline,
  combines patient-specific rules with a machine-learning model, and explains every flag it raises.</p>
  {strip}
</div>
""", unsafe_allow_html=True)
    with st.expander("How it works, and what is (and isn't) validated"):
        st.markdown(HOW_IT_WORKS)


def step_header(number, title, help_text=None):
    help_html = f"<p class='na-help'>{help_text}</p>" if help_text else ""
    st.markdown(f"<div class='na-step'><span class='n'>{number}</span><h2>{title}</h2></div>{help_html}",
                unsafe_allow_html=True)


def stat_block(value, unit, label):
    return f"<div class='na-stat'><div class='v'>{value} <small>{unit}</small></div><div class='k'>{label}</div></div>"


def render_footer():
    st.markdown("<div class='na-foot'>For research and education only. Not a medical device, and not for diagnosis "
                "or treatment decisions.</div>", unsafe_allow_html=True)


def settings_key(window_start):
    return (round(window_start, 2), confidence_threshold, alpha_ai_weight, enable_smoothing, required_positive,
            use_adaptive, segment_duration_setting, segment_overlap_setting)


# ============================================================================
# MAIN APPLICATION LOGIC
# ============================================================================
def main():
    render_hero()

    # ---------------- Step 1: choose a recording ----------------
    step_header(1, "Choose a recording",
                "Use the sample, or upload your own EDF file with an ECG or EKG channel (up to 500 MB).")

    # Keys that survive switching to a new recording
    persistent_keys = ['window_start_minutes', 'demo_mode_active', 'analyzed_windows', 'use_sample', 'autoload']
    sample_available = os.path.exists(SAMPLE_EDF_PATH)

    col_sample, col_upload = st.columns(2, gap="large")
    with col_upload:
        uploaded_file = st.file_uploader("Upload an EDF file", type=['edf'])
    with col_sample:
        if sample_available:
            st.markdown("**Sample recording**")
            st.markdown("Patient PN00 from the Siena Scalp EEG Database (PhysioNet, CC BY 4.0): 35 minutes of "
                        "hospital ECG with one recorded seizure at 16.8–18.0 min.")
            sample_active = st.session_state.get('use_sample') and uploaded_file is None
            if st.button("Sample recording loaded" if sample_active else "Load the sample recording",
                         type="primary", disabled=bool(sample_active), width="stretch"):
                st.session_state.use_sample = True
                st.session_state.autoload = True
                st.session_state.window_start_minutes = SAMPLE_DEFAULT_WINDOW_START_MIN
                st.session_state.analyzed_windows = []
                st.rerun()

    if uploaded_file is not None:
        st.session_state.use_sample = False

    # Resolve the active recording: an uploaded file, or the bundled sample
    source_name, source_bytes = None, None
    if uploaded_file is not None:
        source_name, source_bytes = uploaded_file.name, uploaded_file.getvalue()
    elif st.session_state.get('use_sample') and sample_available:
        source_name = os.path.basename(SAMPLE_EDF_PATH)
        with open(SAMPLE_EDF_PATH, 'rb') as f:
            source_bytes = f.read()

    if source_name is None:
        render_footer()
        return

    if 'file_name' not in st.session_state or st.session_state.file_name != source_name:
        for key in list(st.session_state.keys()):
            if key not in persistent_keys:
                del st.session_state[key]
        st.session_state.file_name = source_name

    if 'full_ecg_data' not in st.session_state:
        load_recording = False
        if uploaded_file is not None:
            load_recording = st.button(f"Load {source_name}", type="primary")
        load_recording = load_recording or st.session_state.pop('autoload', False)

        if load_recording:
            progress_bar = st.progress(0, text="Reading the EDF file…")
            try:
                ecg_data, fs, channels, filename = read_edf_file(source_bytes, source_name)
                if ecg_data is not None:
                    seizure_intervals = get_seizure_intervals_for_file(filename)
                    if seizure_intervals:
                        st.session_state['seizure_intervals'] = seizure_intervals

                    st.session_state['baseline_ok'] = False
                    if use_adaptive:
                        progress_bar.progress(30, text=f"Learning this patient's baseline from the first {baseline_duration:.0f} minutes…")
                        baseline_metrics, baseline_ok, baseline_duration_actual, baseline_peaks = compute_patient_baseline(ecg_data, fs, baseline_duration)
                        st.session_state['baseline_duration'] = baseline_duration_actual
                        st.session_state['baseline_peaks'] = baseline_peaks
                        if baseline_ok:
                            st.session_state['adaptive_thresholds'] = derive_adaptive_thresholds(baseline_metrics, threshold_multiplier)
                            st.session_state['baseline_metrics'] = baseline_metrics
                            st.session_state['baseline_ok'] = True

                    progress_bar.progress(55, text="Filtering the signal…")
                    st.session_state['filtered_ecg_data'] = bandpass_filter(ecg_data, 0.5, 40, fs, order=5)
                    progress_bar.progress(75, text="Finding every heartbeat…")
                    hr_t, hr_bpm = heart_rate_series(ecg_data, fs)
                    st.session_state['hr_t'], st.session_state['hr_bpm'] = hr_t, hr_bpm
                    st.session_state['full_ecg_data'] = ecg_data
                    st.session_state['ecg_fs'] = fs
                    st.session_state['recording_duration_minutes'] = len(ecg_data) / fs / 60
                    progress_bar.progress(100, text="Recording loaded")
                    st.rerun()
            except Exception as e:
                st.error(f"Could not load this recording: {str(e)}")
                import traceback
                with st.expander("Technical details"):
                    st.code(traceback.format_exc())
                progress_bar.empty()

    if 'full_ecg_data' not in st.session_state:
        render_footer()
        return

    full_ecg = st.session_state['full_ecg_data']
    filtered_ecg = st.session_state['filtered_ecg_data']
    fs = st.session_state['ecg_fs']
    total_duration_min = st.session_state['recording_duration_minutes']
    seizure_intervals = st.session_state.get('seizure_intervals', [])
    hr_t = st.session_state.get('hr_t', np.array([]))
    hr_bpm = st.session_state.get('hr_bpm', np.array([]))

    # ---------------- Step 2: pick a window ----------------
    step_header(2, "Pick a 10-minute window",
                "Each window is cut into 2-minute segments, one minute apart. The chart shows heart rate across "
                f"the whole recording; the <span class='na-swatch' style='background:{CLEAR_TINT}; outline: 1px solid "
                f"{CLEAR}'></span>teal box is the selected window. Drag the slider to move it.")

    if st.session_state.get('baseline_ok', False):
        bm = st.session_state['baseline_metrics']
        lfhf = bm['LFHF']['mean']
        st.markdown(
            "<div class='na-stats'>"
            + stat_block(f"{st.session_state['baseline_duration']:.0f}", "min", "Baseline length")
            + stat_block(f"{int(st.session_state.get('baseline_peaks', 0)):,}", "beats", "Heartbeats in baseline")
            + stat_block(f"{bm['Mean_HR']['mean']:.1f}", f"± {bm['Mean_HR']['std']:.1f} bpm", "Baseline heart rate")
            + stat_block(f"{bm['SDNN']['mean']:.0f}", f"± {bm['SDNN']['std']:.0f} ms", "Baseline SDNN")
            + stat_block("n/a" if np.isnan(lfhf) else f"{lfhf:.2f}", "", "Baseline LF/HF")
            + "</div>", unsafe_allow_html=True)
    elif use_adaptive:
        st.markdown(f"<div class='na-note warn'>The first {st.session_state.get('baseline_duration', 0):.0f} minutes had too few "
                    f"clean heartbeats ({int(st.session_state.get('baseline_peaks', 0))}) to learn a baseline, so population "
                    "thresholds are used instead.</div>", unsafe_allow_html=True)

    if st.session_state.get('use_sample'):
        st.markdown(f"<div class='na-note event'>The window starts at {SAMPLE_DEFAULT_WINDOW_START_MIN:.0f} min, so it contains "
                    "the recorded seizure (purple). Heart rate jumps from about 60 to 119 bpm during it. Move the window "
                    "to 0 to compare with the calm stretch the baseline was learned from.</div>", unsafe_allow_html=True)

    max_window_start = max(0.0, float(np.floor((total_duration_min - 10.0) * 2) / 2))
    st.session_state.window_start_minutes = min(st.session_state.window_start_minutes, max_window_start)
    overview_slot = st.container()
    window_start_minutes = st.slider(
        "Window start (min)", min_value=0.0, max_value=max_window_start,
        value=float(st.session_state.window_start_minutes), step=0.5, key="window_slider",
        format="%.1f min")
    st.session_state.window_start_minutes = window_start_minutes
    window_end_minutes = window_start_minutes + 10.0
    with overview_slot:
        st.plotly_chart(create_overview_figure(hr_t, hr_bpm, total_duration_min, window_start_minutes,
                                               window_end_minutes, seizure_intervals),
                        theme=None, config={'displayModeBar': False}, key="overview_chart")

    st.plotly_chart(create_window_figure(filtered_ecg, fs, window_start_minutes, window_end_minutes,
                                         seizure_intervals, hr_t, hr_bpm),
                    theme=None, config={'displayModeBar': False}, key="window_chart")

    col_go, col_demo = st.columns([1, 1])
    with col_go:
        analyze_button = st.button(f"Analyze {window_start_minutes:.1f}–{window_end_minutes:.1f} min",
                                   type="primary", width="stretch")
    if demo_mode:
        st.session_state.demo_mode_active = True
        with col_demo:
            if st.button("Stop auto-advance", width="stretch"):
                st.session_state.demo_mode_active = False
                st.rerun()

    if analyze_button or (demo_mode and st.session_state.get('demo_mode_active', False)):
        progress_bar = st.progress(0, text="Analyzing…")
        try:
            window_ecg = full_ecg[int(window_start_minutes * 60 * fs):int(window_end_minutes * 60 * fs)]
            use_patient_rules = use_adaptive and st.session_state.get('baseline_ok', False)
            segment_results, skipped_messages = analyze_window(
                window_ecg, fs, window_start_minutes,
                model=model, scaler=scaler,
                adaptive_thresholds=st.session_state['adaptive_thresholds'] if use_patient_rules else None,
                baseline_metrics=st.session_state.get('baseline_metrics', None),
                alpha=alpha_ai_weight,
                confidence_threshold=confidence_threshold,
                seg_dur=segment_duration_setting,
                seg_overlap=segment_overlap_setting,
                on_progress=lambda i, n: progress_bar.progress(int(i / n * 90), text=f"Analyzing segment {i + 1} of {n}…"),
            )
            valid_segments = [s for s in segment_results if s is not None]
            progress_bar.empty()
            if valid_segments:
                final_verdict, positive_segments = window_verdict(
                    valid_segments, enable_smoothing, required_positive if enable_smoothing else 1)
                st.session_state.analyzed_windows.append({
                    'start_min': window_start_minutes, 'end_min': window_end_minutes,
                    'final_verdict': final_verdict, 'avg_score': float(np.mean([s['final_score'] for s in valid_segments])),
                    'positive_segments': positive_segments, 'num_valid_segments': len(valid_segments),
                })
            st.session_state['result'] = {
                'key': settings_key(window_start_minutes),
                'segments': valid_segments,
                'skipped': skipped_messages,
                'n_total': len(segment_results),
                'alpha': alpha_ai_weight if model is not None else 0.0,
            }
        except Exception as e:
            progress_bar.empty()
            st.error(f"Analysis error: {str(e)}")
            import traceback
            with st.expander("Technical details"):
                st.code(traceback.format_exc())

    # ---------------- Step 3: results ----------------
    result = st.session_state.get('result')
    if result and result['key'] == settings_key(window_start_minutes):
        render_results(result, window_start_minutes, window_end_minutes, seizure_intervals, source_name)
    elif result:
        st.markdown("<div class='na-note'>The window or settings changed since the last analysis. "
                    "Analyze again to see results for this window.</div>", unsafe_allow_html=True)

    # Auto-advance
    if demo_mode and st.session_state.get('demo_mode_active', False):
        with st.spinner(f"Moving to the next window in {DEMO_MODE_DELAY_SEC} s…"):
            time.sleep(DEMO_MODE_DELAY_SEC)
        new_start = st.session_state.window_start_minutes + DEMO_MODE_STEP_SIZE_MIN
        if new_start > max_window_start:
            st.session_state.demo_mode_active = False
        else:
            st.session_state.window_start_minutes = new_start
            st.session_state.pop('window_slider', None)
        st.rerun()

    render_footer()


def render_results(result, window_start_minutes, window_end_minutes, seizure_intervals, source_name):
    valid_segments = result['segments']
    step_header(3, "Results", None)
    for message in result['skipped']:
        st.markdown(f"<div class='na-note warn'>{message}</div>", unsafe_allow_html=True)
    if not valid_segments:
        st.markdown("<div class='na-note warn'>No segment in this window had a clean enough signal to analyze. "
                    "Try another window.</div>", unsafe_allow_html=True)
        return

    final_verdict, positive_segments = window_verdict(
        valid_segments, enable_smoothing, required_positive if enable_smoothing else 1)
    needed = required_positive if enable_smoothing else 1
    cells = "".join(f"<span class='{'on' if s['final_risk'] else ''}' title='{s['start_min']:.0f}–{s['end_min']:.0f} min'></span>"
                    for s in valid_segments)
    cells += "".join("<span class='off' title='skipped'></span>" for _ in range(result['n_total'] - len(valid_segments)))
    seizure_here = [(s, e) for s, e in seizure_intervals if s / 60 < window_end_minutes and e / 60 > window_start_minutes]
    gt_text = ""
    if seizure_here:
        s, e = seizure_here[0]
        gt_text = f" This window contains the recorded seizure ({s / 60:.1f}–{e / 60:.1f} min)."
    title = "High risk in this window" if final_verdict else "No risk pattern in this window"
    st.markdown(f"""
<div class='na-verdict {'flagged' if final_verdict else 'clear'}'>
  <h3>{title}</h3>
  <p>{positive_segments} of {len(valid_segments)} two-minute segments flagged; an alert needs {needed}.{gt_text}</p>
  <div class='na-cells' aria-hidden='true'>{cells}</div>
</div>
""", unsafe_allow_html=True)

    if display_mode == "Clinical":
        if final_verdict:
            st.markdown("**What a patient-facing alert would suggest** (illustrative only: this prototype is not clinically validated)")
            st.markdown("- Stop risky activities such as driving, swimming or climbing\n"
                        "- Sit or lie down somewhere safe\n"
                        "- Tell someone nearby\n"
                        "- Have prescribed rescue medication ready")
        else:
            st.markdown("**No risk pattern found.** A low score is not an all-clear: this prototype is not clinically validated. "
                        "Keep to the usual medication schedule and keep monitoring as the care team advises.")
        return

    alpha_used = result.get('alpha', alpha_ai_weight)
    st.markdown("#### How each segment scored")
    st.markdown(
        "<p class='na-help'>Each row is one 2-minute segment, earliest at the top. The bar's length is the segment's "
        f"final score: the <span class='na-swatch' style='background:{AI_PART}'></span>grey part came from the AI model "
        f"and the <span class='na-swatch' style='background:{RULES_PART}'></span>teal part from this patient's rules. "
        f"A segment past the dashed line at {confidence_threshold:.2f} is flagged"
        + (f"; <span class='na-swatch' style='background:{EVENT_FILL}; outline: 1px solid {EVENT}'></span>purple rows "
           "overlap the recorded seizure" if any(segment_overlaps(s, seizure_intervals) for s in valid_segments) else "")
        + ". Point at a bar to see the numbers behind it.</p>", unsafe_allow_html=True)
    st.plotly_chart(create_segment_score_figure(valid_segments, confidence_threshold, seizure_intervals, alpha_used),
                    theme=None, config={'displayModeBar': False}, key="score_chart")
    st.markdown(f"<div class='na-note'><strong>What this shows.</strong> "
                f"{explain_scores(valid_segments, confidence_threshold, seizure_intervals, alpha_used)}</div>",
                unsafe_allow_html=True)

    st.markdown("#### The numbers behind each segment")
    st.markdown(
        "<p class='na-help'><strong>Final</strong> decides the flag. <strong>Rules</strong> and <strong>AI</strong> are "
        "the two inputs before weighting, each from 0 to 1. <strong>Quality</strong> is how clean the ECG is (below 0.3 "
        "a segment is skipped). <strong>HR</strong> is the mean heart rate in beats per minute. <strong>ECG</strong> is "
        "the segment's trace, and <strong>Why</strong> lists the rules that fired with this patient's limits.</p>",
        unsafe_allow_html=True)
    st.dataframe(segment_table(valid_segments), hide_index=True, column_config=SEGMENT_TABLE_CONFIG,
                 width="stretch", row_height=44, height=len(valid_segments) * 44 + 40)

    st.markdown("#### One segment up close")
    labels = [f"{s['start_min']:.0f}–{s['end_min']:.0f} min" for s in valid_segments]
    default_idx = int(np.argmax([s['final_score'] for s in valid_segments]))
    choice = st.selectbox("Segment", labels, index=default_idx, key=f"seg_pick_{window_start_minutes}")
    seg = valid_segments[labels.index(choice)]
    seg_ecg = np.asarray(seg['filtered_ecg']) * V_TO_MV
    mid_s = max(0.0, len(seg_ecg) / seg['fs'] / 2 - 4.0)
    svg = ecg_strip_svg(seg_ecg, seg['fs'], start_s=mid_s, seconds=8.0)
    if svg:
        st.markdown(f"<figure class='na-strip'><div class='na-paper'>{svg}</div><figcaption>From the middle of this "
                    "segment, at 25 mm/s and 10 mm/mV.</figcaption></figure>", unsafe_allow_html=True)
    st.markdown(f"**Why:** {readable_reason(seg['rules_triggered'])}")
    tabs = st.tabs(["Time domain", "Frequency domain", "Nonlinear", "Signal quality"])
    for tab, domain in zip(tabs, ["Time Domain", "Frequency Domain", "Nonlinear", "Signal Quality"]):
        with tab:
            metrics = seg['hrv_metrics'].get(domain, {})
            if not metrics or 'Error' in metrics:
                st.caption("Not enough clean data in this segment for these measures.")
            else:
                st.dataframe(pd.DataFrame({'Measure': list(metrics.keys()),
                                           'Value': [f"{int(v)}" if "R-peaks" in k else f"{v:.3f}" if abs(v) < 10 else f"{v:,.1f}"
                                                     for k, v in metrics.items()]}),
                             hide_index=True, width="stretch", height=(len(metrics) + 1) * 35 + 3)

    st.markdown("#### Trends across the window")
    trend_figures = create_biomarker_trends(valid_segments)
    if trend_figures:
        for i, (col, fig) in enumerate(zip(st.columns(len(trend_figures)), trend_figures)):
            with col:
                st.plotly_chart(fig, theme=None, config={'displayModeBar': False}, key=f"trend_chart_{i}")

    with st.expander("Session summary and downloads"):
        windows = st.session_state.analyzed_windows
        high = sum(1 for w in windows if w['final_verdict'] == 1)
        st.markdown(f"Windows analyzed this session: **{len(windows)}**, of which **{high}** flagged high risk.")
        seizure_segments = hits = 0
        for s in valid_segments:
            if any(not (s['end_min'] * 60 <= a or s['start_min'] * 60 >= b) for a, b in seizure_intervals):
                seizure_segments += 1
                hits += int(s['final_risk'] == 1)
        if seizure_segments:
            st.markdown(f"Segments overlapping the recorded seizure: **{hits} of {seizure_segments}** flagged.")

        rows = []
        for s in valid_segments:
            row = {k: s[k] for k in ('segment_idx', 'start_min', 'end_min', 'ai_prob', 'heuristic_score',
                                     'final_score', 'final_risk', 'rules_triggered')}
            for domain, metrics in s['hrv_metrics'].items():
                if 'Error' not in metrics:
                    for key, val in metrics.items():
                        row[f"{domain}_{key}"] = val
            rows.append(row)
        stem = f"NeuroAlert_Report_{os.path.splitext(source_name)[0]}_{window_start_minutes:.0f}min"
        col_csv, col_pdf = st.columns(2)
        with col_csv:
            st.download_button("Download segment table (CSV)", pd.DataFrame(rows).to_csv(index=False).encode('utf-8'),
                               file_name=f"{stem}.csv", mime='text/csv', width="stretch")
        with col_pdf:
            if PDF_SUPPORT:
                pdf_buffer = generate_pdf_report(valid_segments, st.session_state.get('baseline_metrics', {}),
                                                 window_start_minutes, window_end_minutes, source_name,
                                                 st.session_state.get('baseline_duration', 0))
                st.download_button("Download full report (PDF)", pdf_buffer, file_name=f"{stem}.pdf",
                                   mime='application/pdf', width="stretch")
            else:
                st.caption("Install reportlab to enable PDF reports.")


if __name__ == "__main__":
    if not EDF_SUPPORT:
        st.error("Fatal Error: MNE Python library not found. Please install it: `pip install mne`")
    else:
        main()