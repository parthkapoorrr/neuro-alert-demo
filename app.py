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

# Color palette (Pastel Pink Theme)
PRIMARY_COLOR = '#db7093'    # Darker pink
SECONDARY_COLOR = '#ffd1dc'  # Pastel pink
BACKGROUND_COLOR = '#fffafc' # Pinkish white
ACCENT_COLOR = '#FF69B4'     # Hot pink
DARK_TEXT = '#2d1a23'        # Dark rose for text
LIGHT_BORDER = '#ffebf0'     # Lightest pink

# Risk status colors
COLOR_HIGH_RISK = '#ff6b6b'
COLOR_BORDERLINE = '#ffd166'
COLOR_LOW_RISK = '#98e37e'

# ============================================================================
# STREAMLIT CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="NeuroAlert - AI Seizure Prediction",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"  # Reverted to always expanded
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
# CSS STYLING (Pastel Pink Theme)
# ============================================================================
st.markdown(f"""
<style>
:root {{
    --primary-color: {PRIMARY_COLOR};
    --secondary-color: {SECONDARY_COLOR};
    --background-color: {BACKGROUND_COLOR};
    --accent-color: {ACCENT_COLOR};
    --dark-text: {DARK_TEXT};
    --light-border: {LIGHT_BORDER};
    --risk-high-color: {COLOR_HIGH_RISK};
    --risk-low-color: {COLOR_LOW_RISK};
    --risk-borderline-color: {COLOR_BORDERLINE};
}}

.stApp {{ background: linear-gradient(135deg, var(--background-color) 0%, var(--light-border) 100%); }}
#MainMenu, footer, header {{visibility: hidden;}}

.main-title {{
    text-align: center; padding: 2rem 0; margin-bottom: 2rem;
    background: linear-gradient(135deg, var(--primary-color) 0%, var(--accent-color) 100%);
    border-radius: 20px; box-shadow: 0 10px 40px rgba(219, 112, 147, 0.3);
    animation: glow 2s ease-in-out infinite alternate;
}}
.main-title h1 {{ color: #FFFFFF !important; font-size: 4rem !important; font-weight: 900 !important; margin: 0 !important; text-shadow: 0 0 20px rgba(255, 255, 255, 0.5); letter-spacing: 2px; }}
.main-title p {{ color: var(--light-border) !important; font-size: 1.3rem !important; margin: 10px 0 0 0 !important; font-weight: 300; opacity: 0.95; }}

@keyframes glow {{
    from {{ box-shadow: 0 10px 40px rgba(219, 112, 147, 0.3), 0 0 20px rgba(255, 209, 220, 0.2); }}
    to {{ box-shadow: 0 15px 60px rgba(219, 112, 147, 0.5), 0 0 40px rgba(255, 209, 220, 0.4); }}
}}

@keyframes pulse-high-risk {{
    0%, 100% {{ box-shadow: 0 10px 40px rgba(255, 107, 107, 0.4); }}
    50% {{ box-shadow: 0 15px 60px rgba(255, 107, 107, 0.7); }}
}}

@keyframes pulse-low-risk {{
    0%, 100% {{ box-shadow: 0 10px 40px rgba(152, 227, 126, 0.4); }}
    50% {{ box-shadow: 0 15px 60px rgba(152, 227, 126, 0.6); }}
}}

[data-testid="stSidebar"] {{ background: linear-gradient(180deg, var(--primary-color) 0%, var(--accent-color) 100%); padding: 2rem 1rem; }}
[data-testid="stSidebar"] * {{ color: #FFFFFF !important; }}

[data-testid="stFileUploader"] {{ background: rgba(255, 255, 255, 0.15); border: 2px dashed var(--secondary-color); border-radius: 15px; padding: 2rem; }}
[data-testid="stFileUploader"] section {{ color: {DARK_TEXT} !important; font-weight: 800 !important; background: rgba(255, 255, 255, 0.95) !important; padding: 10px 15px !important; border-radius: 10px !important; }}
[data-testid="stFileUploader"] label, [data-testid="stFileUploader"] p, [data-testid="stFileUploader"] span {{ color: var(--dark-text) !important; font-weight: 600 !important; }}
[data-testid="stFileUploader"] button {{
    background: linear-gradient(135deg, var(--primary-color) 0%, var(--accent-color) 100%) !important;
    color: #FFFFFF !important; border: 2px solid var(--accent-color) !important; font-weight: 700 !important;
}}

.stButton > button {{ background: linear-gradient(135deg, var(--secondary-color) 0%, #ffe0e9 100%); color: var(--dark-text); border: none; padding: 0.8rem 2rem; font-size: 1.1rem; font-weight: 700; border-radius: 12px; }}
.stButton > button:hover {{ background: linear-gradient(135deg, #ffe0e9 0%, var(--secondary-color) 100%); transform: translateY(-2px); box-shadow: 0 6px 25px rgba(255, 209, 220, 0.5); }}

.stSlider > div > div > div {{ background: linear-gradient(90deg, var(--primary-color) 0%, var(--secondary-color) 100%) !important; }}
.stSlider > div > div > div > div {{ background: var(--primary-color) !important; border: 3px solid #FFFFFF !important; }}

.glow-card {{ background: rgba(255, 255, 255, 0.95); border: 2px solid var(--secondary-color); border-radius: 20px; padding: 2rem; margin: 1rem 0; box-shadow: 0 8px 32px rgba(219, 112, 147, 0.15); }}
.glow-card, .glow-card p, .glow-card li {{ color: {DARK_TEXT} !important; }}

.metric-card {{ background: linear-gradient(135deg, rgba(255, 255, 255, 0.95) 0%, var(--background-color) 100%); border: 2px solid var(--secondary-color); border-radius: 15px; padding: 1rem; text-align: center; box-shadow: 0 4px 20px rgba(219, 112, 147, 0.1); height: 100%; }}
.metric-card p, .metric-card h4 {{ color: {DARK_TEXT} !important; }}

.stMetric {{ background: rgba(255, 250, 252, 0.5); padding: 10px; border-radius: 8px; }}
.stMetric label, .stMetric [data-testid="stMetricLabel"] {{ color: {DARK_TEXT} !important; font-weight: 700 !important; opacity: 0.8; }}
.stMetric [data-testid="stMetricValue"] {{ color: {DARK_TEXT} !important; font-weight: 800 !important; }}

/* Color fix for expander text */
.stExpander {{ border-color: var(--secondary-color) !important; }}
.stExpander p, .stExpander li, .stExpander .stMarkdown p, .stExpander .stMetric label, .stExpander [data-testid="stMetricValue"], .stExpander .stInfo p {{
    color: var(--dark-text) !important;
}}
.stExpander [data-testid="stMetricLabel"] {{ color: var(--dark-text) !important; opacity: 0.7; }}


.risk-high {{ background: linear-gradient(135deg, var(--primary-color) 0%, var(--accent-color) 100%); border: 3px solid var(--secondary-color); border-radius: 20px; padding: 3rem 2rem; text-align: center; animation: pulse-high-risk 2s ease-in-out infinite; }}
.risk-high h1, .risk-high p {{ color: #FFFFFF !important; text-shadow: 0 0 20px rgba(255, 71, 87, 0.6); }}

.risk-low {{ background: linear-gradient(135deg, #A0E7A0 0%, #50C878 100%); border: 3px solid #C8E6C8; border-radius: 20px; padding: 3rem 2rem; text-align: center; animation: pulse-low-risk 2s ease-in-out infinite; }}
.risk-low h1, .risk-low p {{ color: #FFFFFF !important; text-shadow: 0 0 20px rgba(40, 167, 69, 0.6); }}

.baseline-info {{ background: linear-gradient(135deg, #E8F5E9 0%, #C8E6C9 100%); border: 2px solid #81C784; border-radius: 12px; padding: 1rem; margin: 1rem 0; }}
.baseline-info h4 {{ color: #2E7D32 !important; margin: 0 0 8px 0 !important; }}
.baseline-info p {{ color: #1B5E20 !important; margin: 3px 0 !important; font-size: 0.95rem; }}

h1, h2, h3 {{ color: var(--primary-color) !important; font-weight: 700; }}
p, li, span, div {{ color: {DARK_TEXT}; }}

/* Fix for tab labels */
[data-testid="stTabs"] button {{ color: var(--dark-text); }}
[data-testid="stTabs"] button[aria-selected="true"] {{ color: var(--primary-color); }}
</style>
""", unsafe_allow_html=True)

# ============================================================================
# TITLE
# ============================================================================
# Reverted to original title block
st.markdown("""
<div class='main-title'>
    <h1>🧠 NeuroAlert</h1>
    <p>AI + Adaptive Heuristic Seizure Risk Prediction</p>
</div>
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


# The small charts use SVG traces (go.Scatter). Browsers allow only ~16 WebGL contexts
# per page, and after an analysis the page holds a dozen charts: with WebGL everywhere
# the browser silently dropped the oldest one, which was the main ECG chart.
def create_mini_segment_plot(segment_ecg, fs):
    """Create small ECG plot for segment card (120px height)."""
    t, y = minmax_downsample(np.asarray(segment_ecg) * V_TO_MV, fs, max_points=1200)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=t, y=y,
        mode='lines',
        line=dict(width=1.5, color=PRIMARY_COLOR),
        hovertemplate='Time: %{x:.2f}s<br>Amplitude: %{y:.3f} mV<extra></extra>'
    ))
    fig.update_layout(
        height=120,
        margin=dict(t=5, b=5, l=5, r=5),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        plot_bgcolor='#fff4f7',
        paper_bgcolor='rgba(0,0,0,0)',
        showlegend=False
    )
    return fig

def create_dual_panel_ecg(full_ecg, fs, window_start_min, window_end_min, total_duration_min, seizure_intervals=None):
    """
    Create dual-panel ECG visualization:
    - Top: Full recording overview with window highlight
    - Bottom: Zoomed 10-minute window detail
    """
    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.3, 0.7],
        vertical_spacing=0.05,
        subplot_titles=("Full Recording Overview", "10-Minute Analysis Window (Zoomed)")
    )
    
    full_ecg = np.asarray(full_ecg) * V_TO_MV  # display in millivolts

    # TOP PANEL: Overview (downsampled for performance)
    display_fs = 10  # 10 Hz display
    step = max(1, int(fs / display_fs))
    display_signal = full_ecg[::step]
    time_display = np.arange(len(display_signal)) * step / fs / 60

    fig.add_trace(go.Scattergl(
        x=time_display, y=display_signal,
        mode='lines',
        name='Full ECG',
        line=dict(color='rgba(224, 109, 145, 0.4)', width=1.0),
        hovertemplate='Time: %{x:.2f} min<br>Amplitude: %{y:.3f} mV<extra></extra>'
    ), row=1, col=1)
    
    # Highlight current window
    fig.add_vrect(
        x0=window_start_min, x1=window_end_min,
        fillcolor=SECONDARY_COLOR, opacity=0.3,
        layer="below", line_width=2, line_color=PRIMARY_COLOR,
        row=1, col=1
    )
    
    # Add seizure overlays if present
    if seizure_intervals:
        for i, (s, e) in enumerate(seizure_intervals):
            s_min, e_min = s / 60, e / 60
            if s_min < total_duration_min:
                # BUG FIX: Removed 'hovertemplate' from add_vrect
                fig.add_vrect(x0=s_min, x1=e_min, fillcolor="rgba(255, 0, 0, 0.3)", layer="above", 
                            line_width=2, line_color="red", row=1, col=1,
                            name=f"Seizure {i+1}")
    
    # BOTTOM PANEL: Zoomed window
    window_start_sample = int(window_start_min * 60 * fs)
    window_end_sample = int(window_end_min * 60 * fs)
    zoom_step = max(1, int(fs / 50))  # 50 Hz display
    ecg_window = full_ecg[window_start_sample:window_end_sample:zoom_step]
    time_window = np.arange(len(ecg_window)) * zoom_step / fs / 60 + window_start_min
    
    fig.add_trace(go.Scattergl(
        x=time_window, y=ecg_window,
        mode='lines',
        name='ECG Waveform (Zoomed)',
        line=dict(color=PRIMARY_COLOR, width=1.5),
        hovertemplate='Time: %{x:.2f} min<br>Amplitude: %{y:.3f} mV<extra></extra>'
    ), row=2, col=1)
    
    # Add seizure overlays on zoom
    if seizure_intervals:
        for i, (s, e) in enumerate(seizure_intervals):
            s_min, e_min = s / 60, e / 60
            if s_min < window_end_min and e_min > window_start_min:
                # BUG FIX: Removed 'hovertemplate' from add_vrect
                fig.add_vrect(x0=max(s_min, window_start_min), x1=min(e_min, window_end_min), 
                            fillcolor="rgba(255, 0, 0, 0.25)", layer="above", line_width=2, line_color="red", row=2, col=1,
                            name=f"Seizure {i+1}")
    
    # Styling
    axis_font = dict(color=DARK_TEXT, family='Arial', size=11)
    
    fig.update_xaxes(
        title_text="Time (minutes)", gridcolor='rgba(45, 26, 35, 0.15)', showgrid=True,
        title_font=axis_font, tickfont=axis_font,
        row=1, col=1
    )
    fig.update_xaxes(
        title_text="Time (minutes)", gridcolor='rgba(45, 26, 35, 0.2)', showgrid=True, dtick=1,
        title_font=axis_font, tickfont=axis_font,
        row=2, col=1
    )
    
    # BUG FIX: Corrected y-axis grid styling
    fig.update_yaxes(
        title_text="Amplitude (mV)", gridcolor='rgba(45, 26, 35, 0.15)', showgrid=True,
        title_font=axis_font, tickfont=axis_font,
        row=1, col=1
    )
    fig.update_yaxes(
        title_text="Amplitude (mV)", gridcolor='rgba(45, 26, 35, 0.2)', showgrid=True, 
        zerolinecolor='rgba(45, 26, 35, 0.4)', zerolinewidth=2,
        dtick=0.5,
        minor=dict(
            dtick=0.1,
            gridcolor='rgba(45, 26, 35, 0.1)',
            showgrid=True
        ),
        title_font=axis_font, tickfont=axis_font,
        row=2, col=1
    )
    
    fig.update_layout(
        height=700,
        hovermode='x unified',
        plot_bgcolor='rgba(255, 255, 255, 0.9)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color=DARK_TEXT, family='Arial', size=11),
        legend=dict(
            orientation='h', y=1.02, x=1, xanchor='right', 
            bgcolor='rgba(255, 255, 255, 0.95)', 
            bordercolor=PRIMARY_COLOR, borderwidth=1,
            font=dict(color=DARK_TEXT)
        ),
        margin=dict(l=60, r=40, t=80, b=60)
    )
    
    for annotation in fig['layout']['annotations']:
        annotation['font'] = dict(size=14, color=DARK_TEXT, family='Arial Black')
    
    return fig

def create_mini_navigator(full_ecg, fs, window_start_min, window_end_min, total_duration_min):
    """Create mini signal navigator strip (80px height)."""
    time_display, display_signal = minmax_downsample(np.asarray(full_ecg) * V_TO_MV, fs, max_points=3000, time_scale=1 / 60)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=time_display, y=display_signal,
        mode='lines',
        line=dict(color='rgba(224, 109, 145, 0.5)', width=0.5),
        hoverinfo='skip'
    ))
    
    fig.add_vrect(x0=window_start_min, x1=window_end_min, fillcolor=PRIMARY_COLOR, opacity=0.4, line_width=1, line_color=PRIMARY_COLOR)
    
    fig.update_layout(
        height=80,
        margin=dict(t=5, b=25, l=40, r=40),
        xaxis=dict(
            title="Minutes", 
            tickfont=dict(size=9, color=DARK_TEXT), 
            title_font=dict(size=10, color=DARK_TEXT)
        ),
        yaxis=dict(visible=False),
        plot_bgcolor='rgba(255, 250, 252, 0.5)',
        paper_bgcolor='rgba(0,0,0,0)',
        showlegend=False
    )
    return fig

def create_segment_status_timeline(segment_results):
    """Create color-coded segment status bar."""
    fig = go.Figure()
    
    for seg in segment_results:
        if seg is None:
            continue
        seg_idx = seg['segment_idx']
        final_risk = seg['final_risk']
        
        if final_risk == 1:
            color = COLOR_HIGH_RISK
            status = "High Risk"
        elif seg['final_score'] > 0.5:
            color = COLOR_BORDERLINE
            status = "Borderline"
        else:
            color = COLOR_LOW_RISK
            status = "Low Risk"
        
        hover_text = (
            f"<b>Segment {seg_idx}</b> ({seg['start_min']:.1f}-{seg['end_min']:.1f} min)<br>"
            f"<b>Status: {status}</b><br>"
            f"Final Score: {seg['final_score']*100:.1f}%<br>"
            f"AI Prob: {seg['ai_prob']*100:.1f}%<br>"
            f"Heuristic Score: {seg['heuristic_score']*100:.1f}%<br>"
            f"Rules: {seg['rules_triggered']}"
        )
        
        fig.add_trace(go.Bar(
            y=[1], x=[1], # Each segment has a width of 1
            orientation='h',
            marker=dict(color=color),
            hovertemplate=hover_text + '<extra></extra>',
            name=f"Seg {seg_idx}"
        ))
    
    fig.update_layout(
        height=80,
        margin=dict(t=20, b=40, l=20, r=20),
        xaxis=dict(visible=False, range=[0, 5]),
        yaxis=dict(visible=False),
        plot_bgcolor='rgba(255, 255, 255, 0.9)',
        paper_bgcolor='rgba(0,0,0,0)',
        barmode='stack',
        showlegend=False
    )
    return fig

def create_biomarker_trends(segment_results):
    """Create line chart showing biomarker trends across segments."""
    valid_segments = [s for s in segment_results if s is not None]
    if not valid_segments:
        return None
    
    seg_indices = [s['segment_idx'] for s in valid_segments]
    sdnn_vals = [s['hrv_metrics']['Time Domain'].get('SDNN (ms)', 0) for s in valid_segments]
    hr_vals = [s['hrv_metrics']['Time Domain'].get('Mean HR (bpm)', 0) for s in valid_segments]
    lfhf_vals = []
    for s in valid_segments:
        fd = s['hrv_metrics'].get('Frequency Domain', {})
        if 'Error' not in fd:
            lfhf = fd.get('LF/HF Ratio', np.nan)
            lfhf_vals.append(lfhf if not np.isnan(lfhf) else 0)
        else:
            lfhf_vals.append(0)
    
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05, 
                        subplot_titles=("SDNN (ms)", "Mean HR (bpm)", "LF/HF Ratio"))
    
    fig.add_trace(go.Scatter(x=seg_indices, y=sdnn_vals, mode='lines+markers', name='SDNN', line=dict(color=PRIMARY_COLOR, width=2), marker=dict(size=8)), row=1, col=1)
    fig.add_trace(go.Scatter(x=seg_indices, y=hr_vals, mode='lines+markers', name='Mean HR', line=dict(color=ACCENT_COLOR, width=2), marker=dict(size=8)), row=2, col=1)
    fig.add_trace(go.Scatter(x=seg_indices, y=lfhf_vals, mode='lines+markers', name='LF/HF', line=dict(color='rgba(219, 112, 147, 0.6)', width=2), marker=dict(size=8)), row=3, col=1)
    
    axis_font = dict(color=DARK_TEXT)
    fig.update_xaxes(title_text="Segment", row=3, col=1, dtick=1, title_font=axis_font, tickfont=axis_font)
    fig.update_yaxes(title_font=axis_font, tickfont=axis_font)
    
    fig.update_layout(height=500, showlegend=False, margin=dict(t=60, b=40, l=60, r=40), 
                      plot_bgcolor='rgba(255, 255, 255, 0.9)', paper_bgcolor='rgba(0,0,0,0)',
                      font_color=DARK_TEXT)
    
    for annotation in fig['layout']['annotations']:
        annotation['font'] = dict(size=14, color=DARK_TEXT, family='Arial Black')

    return fig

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
            st.info(f"📊 High sample rate detected ({fs} Hz) → Auto-resampling to 256 Hz")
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
    st.markdown("### ⚙️ Analysis Settings")
    st.markdown("---")
    
    if model_error:
        st.error(f"⚠️ {model_error}")
    else:
        st.success("✅ AI Model loaded")
    
    if scaler:
        st.success("✅ Scaler loaded")
    
    st.markdown("### 🎯 Prediction Settings")
    
    confidence_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.3, max_value=0.9, value=CONFIDENCE_THRESHOLD_DEFAULT, step=0.05,
        help="The hybrid score must be above this value to flag a segment as 'High Risk'."
    )
    
    alpha_ai_weight = st.slider(
        "AI Weight (α)",
        min_value=0.0, max_value=1.0, value=ALPHA_AI_WEIGHT_DEFAULT, step=0.1,
        help="Balance: 1.0 = 100% AI, 0.0 = 100% Heuristic"
    )
    
    st.info(f"Final Score = ({alpha_ai_weight*100:.0f}% AI) + ({(1-alpha_ai_weight)*100:.0f}% Heuristic)")
    
    st.markdown("### 🔄 Temporal Smoothing")
    enable_smoothing = st.checkbox("Enable Temporal Smoothing", value=True)
    if enable_smoothing:
        required_positive = st.select_slider("Required Positive Segments (out of 5)", options=[1, 2, 3, 4, 5], value=2)
    
    st.markdown("### 🧬 Adaptive Thresholds")
    use_adaptive = st.checkbox("Use Adaptive Thresholds", value=True, help="Patient-specific baselines (recommended)")
    if use_adaptive:
        baseline_duration = st.slider("Baseline Duration (min)", min_value=5.0, max_value=30.0, value=BASELINE_DURATION_MIN_DEFAULT, step=0.5)
        threshold_multiplier = st.slider("Threshold Multiplier (k-value)", min_value=1.0, max_value=3.0, value=ADAPTIVE_THRESHOLD_MULTIPLIER_DEFAULT, step=0.1)

    st.markdown("### 📐 Segment Settings")
    segment_duration_setting = st.slider("Segment Duration (sec)", min_value=60, max_value=300, value=ANALYSIS_SEGMENT_DURATION_SEC, step=10)
    segment_overlap_setting = st.slider("Segment Overlap (sec)", min_value=0, max_value=120, value=ANALYSIS_SEGMENT_OVERLAP_SEC, step=10)
    
    st.markdown("### 🎨 Display Mode")
    display_mode = st.radio("Mode", ["Research", "Clinical"], help="Research: Full details | Clinical: Summary only", horizontal=True)
    
    st.markdown("### 🎬 Demo Mode")
    demo_mode = st.checkbox("Auto-Advance Demo", value=st.session_state.demo_mode_active)
    
    st.markdown("---")
    st.warning("⚠️ **Medical Disclaimer:** For research/educational use only")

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
# MAIN APPLICATION LOGIC
# ============================================================================
def main():
    st.markdown(f"""
    <div class='glow-card' style='text-align: center;'>
        <h2 style='margin: 0 0 10px 0;'>📂 1. Upload ECG Data</h2>
        <p style='font-size: 1.1rem; margin: 0 0 20px 0;'>
            Upload an EDF file (max 500MB) for seizure risk analysis
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Choose EDF file", type=['edf'], label_visibility="collapsed")

    # Keys that survive switching to a new recording
    persistent_keys = ['window_start_minutes', 'demo_mode_active', 'analyzed_windows', 'use_sample', 'autoload']

    sample_available = os.path.exists(SAMPLE_EDF_PATH)
    if uploaded_file is not None:
        st.session_state.use_sample = False
    elif sample_available and not st.session_state.get('use_sample'):
        col_s1, col_s2, col_s3 = st.columns([1, 2, 1])
        with col_s2:
            if st.button("🧪 No EDF file? Try a sample recording", use_container_width=True):
                st.session_state.use_sample = True
                st.session_state.autoload = True
                st.session_state.window_start_minutes = SAMPLE_DEFAULT_WINDOW_START_MIN
                st.session_state.analyzed_windows = []
                st.rerun()
            st.caption("Real hospital ECG: patient PN00, Siena Scalp EEG Database (PhysioNet, CC BY 4.0). One recorded seizure at ~16.8 min.")

    # Resolve the active recording: an uploaded file, or the bundled sample
    source_name, source_bytes = None, None
    if uploaded_file is not None:
        source_name, source_bytes = uploaded_file.name, uploaded_file.getvalue()
    elif st.session_state.get('use_sample') and sample_available:
        source_name = os.path.basename(SAMPLE_EDF_PATH)
        with open(SAMPLE_EDF_PATH, 'rb') as f:
            source_bytes = f.read()

    if source_name is not None:
        if 'file_name' not in st.session_state or st.session_state.file_name != source_name:
            # New recording, clear old state
            for key in list(st.session_state.keys()):
                if key not in persistent_keys:
                    del st.session_state[key]
            st.session_state.file_name = source_name

        if uploaded_file is not None:
            st.success(f"✅ **File uploaded!** - {source_name}")
        else:
            st.success(f"✅ **Sample recording selected** - {source_name}")

    st.markdown("<br>", unsafe_allow_html=True)

    if source_name is None:
        st.markdown("""
        <div class='glow-card'>
            <h2 style='text-align: center; margin-top: 0;'>👋 Welcome to NeuroAlert</h2>
            <p style='text-align: center; font-size: 1.2rem;'>Upload an EDF recording with an ECG channel, or try the sample recording above</p>
            <br>
            <h3>✨ Features:</h3>
            <ul style='font-size: 1.1rem; line-height: 2;'>
                <li><strong>Dual-Panel ECG Display:</strong> Overview + Zoomed window</li>
                <li><strong>Mini Signal Navigator:</strong> Real-time window positioning</li>
                <li><strong>Patient-Specific Thresholds:</strong> Adaptive to individual physiology</li>
                <li><strong>Ground Truth Validation:</strong> Automatic seizure overlay from database</li>
                <li><strong>Export Reports:</strong> CSV & PDF download of all analysis data</li>
                <li><strong>Demo Mode:</strong> Auto-advance through recording</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

        with st.expander("🔬 How it works, and what is (and isn't) validated"):
            st.markdown(f"""
**Pipeline, per 10-minute window**
1. Read the ECG channel from the EDF file (resampled to 256 Hz).
2. Remove 50/60 Hz powerline noise and band-pass filter (0.5–40 Hz).
3. Detect heartbeats (R-peaks) with the **Pan–Tompkins** algorithm.
4. Score each 2-minute segment with a **signal-quality index**; noisy segments are skipped instead of guessed.
5. Compute **15 heart-rate-variability features** (SDNN, RMSSD, pNN50, LF/HF power, …).
6. Combine an **XGBoost probability** with **patient-specific rules** learned from the first 10 minutes of the recording. The rules carry more weight whenever the model is unsure.
7. Require several flagged segments in a row before raising an alert (temporal smoothing).

**Status, honestly**
- The signal processing and patient-baseline rules run on real ECG. On the sample recording, the rule score stays near 0 for the calm first 16 minutes and rises to about 0.36 during and after the seizure.
- The bundled XGBoost model is trained on **synthetic** HRV features, so it shows the training and serving pipeline. On the sample recording it scores 0.93–0.96 in every window, so it does not yet tell seizure from calm. Training it on real, patient-split ECG is the next step.
- On the sample recording the app flags the seizure but gives no early warning. One recording is a walkthrough, not an accuracy estimate.
- This is not a medical device and has not been clinically validated.

Code, training scripts and roadmap: [GitHub]({GITHUB_URL})
""")
    else:
        if 'full_ecg_data' not in st.session_state:
            st.markdown("""
            <div class='glow-card' style='text-align: center;'>
                <h2 style='margin: 0;'>✅ EDF File Ready</h2>
                <p style='font-size: 1.1rem; margin: 15px 0;'>Click below to load and compute patient baseline</p>
            </div>
            """, unsafe_allow_html=True)
            
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                load_recording = st.button("🚀 LOAD FULL ECG RECORDING", use_container_width=True, type="primary")
            load_recording = load_recording or st.session_state.pop('autoload', False)

            if load_recording:
                progress_bar = st.progress(0, text="Loading recording...")
                try:
                    with st.spinner("📂 Reading EDF file..."):
                        ecg_data, fs, channels, filename = read_edf_file(source_bytes, source_name)
                    
                    if ecg_data is not None:
                        seizure_intervals = get_seizure_intervals_for_file(filename)
                        if seizure_intervals:
                            st.session_state['seizure_intervals'] = seizure_intervals
                        
                        st.session_state['baseline_ok'] = False
                        if use_adaptive:
                            with st.spinner(f"🧬 Computing patient baseline (first {baseline_duration:.1f} min)..."):
                                progress_bar.progress(30, text="Computing baseline...")
                                baseline_metrics, baseline_ok, baseline_duration_actual, baseline_peaks = compute_patient_baseline(ecg_data, fs, baseline_duration)
                                if baseline_ok:
                                    adaptive_thresholds = derive_adaptive_thresholds(baseline_metrics, threshold_multiplier)
                                    st.session_state['adaptive_thresholds'] = adaptive_thresholds
                                    st.session_state['baseline_metrics'] = baseline_metrics
                                    st.session_state['baseline_ok'] = True
                                    st.session_state['baseline_duration'] = baseline_duration_actual
                                    st.session_state['baseline_peaks'] = baseline_peaks
                                else:
                                    st.session_state['baseline_duration'] = baseline_duration_actual
                                    st.session_state['baseline_peaks'] = baseline_peaks
                        
                        with st.spinner("🔬 Filtering full signal for plotting..."):
                            progress_bar.progress(60, text="Filtering signal...")
                            filtered_ecg_data = bandpass_filter(ecg_data, 0.5, 40, fs, order=5)
                        
                        st.session_state['full_ecg_data'] = ecg_data
                        st.session_state['filtered_ecg_data'] = filtered_ecg_data
                        st.session_state['ecg_fs'] = fs
                        st.session_state['recording_duration_minutes'] = len(ecg_data) / fs / 60
                        
                        progress_bar.progress(100, text="✅ Recording loaded!")
                        time.sleep(0.5)
                        progress_bar.empty()
                        
                        st.success(f"✅ **Loaded!** Duration: {st.session_state['recording_duration_minutes']:.1f} min")
                        st.rerun()
                except Exception as e:
                    st.error(f"⚠️ Could not load this recording: {str(e)}")
                    import traceback
                    with st.expander("Technical details"):
                        st.code(traceback.format_exc())
                    progress_bar.empty()
        
        if 'full_ecg_data' in st.session_state:
            st.markdown("---")
            
            # DISPLAY BASELINE INFO
            if st.session_state.get('baseline_ok', False):
                bm = st.session_state['baseline_metrics']
                bd = st.session_state['baseline_duration']
                bp = st.session_state.get('baseline_peaks', 0)
                lfhf_mean = bm['LFHF']['mean']
                lfhf_std = bm['LFHF']['std']
                lfhf_valid = bm['LFHF']['n_valid']
                
                if np.isnan(lfhf_mean):
                    lfhf_str = "N/A (low spectral energy)"
                else:
                    lfhf_str = f"{lfhf_mean:.2f} ± {lfhf_std:.2f} (n={lfhf_valid})"
                
                st.markdown(f"""
                <div class='baseline-info'>
                    <h4>✅ Patient Baseline Computed (first {bd:.1f} min, {int(bp)} R-peaks)</h4>
                    <p><strong>SDNN:</strong> {bm['SDNN']['mean']:.1f} ± {bm['SDNN']['std']:.1f} ms | 
                    <strong>Mean HR:</strong> {bm['Mean_HR']['mean']:.1f} ± {bm['Mean_HR']['std']:.1f} bpm | 
                    <strong>LF/HF:</strong> {lfhf_str}</p>
                    <p style='font-size: 0.9rem; opacity: 0.8;'>Using adaptive patient-specific thresholds</p>
                </div>
                """, unsafe_allow_html=True)
            elif use_adaptive:
                bd = st.session_state.get('baseline_duration', 0)
                bp = st.session_state.get('baseline_peaks', 0)
                st.markdown(f"""
                <div class='glow-card' style='background: rgba(255, 235, 230, 0.7); border-color: #ff9800;'>
                    <h4 style='color: #e65100; margin-top: 0;'>⚠️ Baseline Insufficient (duration: {bd:.1f} min, {int(bp)} R-peaks)</h4>
                    <p style='color: #bf360c;'>Falling back to population-based thresholds for heuristics.</p>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("## 🎚️ 2. Select 10-Minute Analysis Window")

            if st.session_state.get('use_sample'):
                st.info(
                    f"🧪 **Sample recording.** The window is preset to {SAMPLE_DEFAULT_WINDOW_START_MIN:.0f}–"
                    f"{SAMPLE_DEFAULT_WINDOW_START_MIN + 10:.0f} min, which contains the recorded seizure (16.8–18.0 min, "
                    "marked in red). Click **Analyze**, then move the slider to 0 to compare with the calm stretch "
                    "this patient's baseline was learned from."
                )

            full_ecg = st.session_state['full_ecg_data']
            filtered_ecg = st.session_state['filtered_ecg_data']
            fs = st.session_state['ecg_fs']
            total_duration_min = st.session_state['recording_duration_minutes']
            seizure_intervals = st.session_state.get('seizure_intervals', [])
            
            max_window_start = max(0.0, total_duration_min - 10.0)
            
            window_start_minutes = st.slider(
                "Window Start Position (minutes)",
                min_value=0.0,
                max_value=max_window_start,
                value=st.session_state.window_start_minutes,
                step=0.5,
                key="window_slider"
            )
            st.session_state.window_start_minutes = window_start_minutes
            window_end_minutes = window_start_minutes + 10.0
            
            st.info(f"🔍 **Current Window:** {window_start_minutes:.1f} - {window_end_minutes:.1f} minutes")
            
            # Check for seizures in window
            window_seizures = []
            for (s, e) in seizure_intervals:
                if not (e/60 <= window_start_minutes or s/60 >= window_end_minutes):
                    window_seizures.append((s, e))
            
            if window_seizures:
                st.markdown(f"""
                <div class='glow-card' style='background: linear-gradient(135deg, #ff4757 0%, #ff6348 100%); border: 3px solid #ffa502;'>
                    <h3 style='color: white; margin: 0;'>⚠️ GROUND TRUTH SEIZURE IN WINDOW</h3>
                    <p style='color: white; margin: 5px 0 0 0;'>{len(window_seizures)} known seizure interval(s) detected (marked in red)</p>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("### 📈 Dual-Panel ECG Visualization")
            fig_dual = create_dual_panel_ecg(filtered_ecg, fs, window_start_minutes, window_end_minutes, total_duration_min, seizure_intervals)
            st.plotly_chart(fig_dual, use_container_width=True)
            
            st.markdown("### 🔍 Mini Signal Navigator")
            fig_nav = create_mini_navigator(filtered_ecg, fs, window_start_minutes, window_end_minutes, total_duration_min)
            st.plotly_chart(fig_nav, use_container_width=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
            with col_btn2:
                analyze_button = st.button("🔬 ANALYZE THIS 10-MINUTE WINDOW", use_container_width=True, type="primary")
            
            if demo_mode:
                st.session_state.demo_mode_active = True
                if st.button("STOP DEMO"):
                    st.session_state.demo_mode_active = False
                    st.rerun()

            if analyze_button or (demo_mode and st.session_state.get('demo_mode_active', False)):
                progress_bar = st.progress(0, text="Initializing analysis...")

                try:
                    # Extract 10-min window from *raw* data
                    window_start_sample = int(window_start_minutes * 60 * fs)
                    window_end_sample = int(window_end_minutes * 60 * fs)
                    window_ecg = full_ecg[window_start_sample:window_end_sample]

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
                        on_progress=lambda i, n: progress_bar.progress(
                            10 + int(i / n * 60), text=f"Analyzing segment {i + 1}/{n}..."),
                    )
                    for message in skipped_messages:
                        st.warning(message)

                    valid_segments = [s for s in segment_results if s is not None]

                    if len(valid_segments) == 0:
                        st.error("No valid segments found. Please try a different window position.")
                        progress_bar.empty()
                    else:
                        progress_bar.progress(80, text="Aggregating results...")
                        
                        final_scores = [s['final_score'] for s in valid_segments]
                        avg_final_score = np.mean(final_scores)
                        max_final_score = np.max(final_scores)
                        
                        final_verdict, positive_segments = window_verdict(
                            valid_segments, enable_smoothing, required_positive if enable_smoothing else 1)
                        
                        # Store for session summary
                        st.session_state.analyzed_windows.append({
                            'start_min': window_start_minutes,
                            'end_min': window_end_minutes,
                            'final_verdict': final_verdict,
                            'avg_score': avg_final_score,
                            'positive_segments': positive_segments,
                            'num_valid_segments': len(valid_segments)
                        })

                        # Check ground truth accuracy
                        ground_truth_hits = 0
                        seizure_segments = 0
                        if seizure_intervals:
                            for seg in valid_segments:
                                seg_start_sec, seg_end_sec = seg['start_min']*60, seg['end_min']*60
                                is_seizure_segment = False
                                for (s, e) in seizure_intervals:
                                    if not (seg_end_sec <= s or seg_start_sec >= e):
                                        is_seizure_segment = True
                                        break
                                if is_seizure_segment:
                                    seizure_segments += 1
                                    if seg['final_risk'] == 1:
                                        ground_truth_hits += 1

                        progress_bar.progress(100, text="✅ Analysis complete!")
                        time.sleep(0.5)
                        progress_bar.empty()
                        
                        # ==================== RESULTS SECTION ====================
                        st.markdown("---")
                        st.markdown("# 📊 10-MINUTE WINDOW ANALYSIS RESULTS")
                        
                        if final_verdict == 1:
                            st.markdown(f"""
                            <div class='risk-high'>
                                <h1>🚨 HIGH SEIZURE RISK DETECTED</h1>
                                <p style='font-size: 1.5rem;'>
                                    {positive_segments} out of {len(valid_segments)} segments flagged as high risk
                                </p>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown(f"""
                            <div class='risk-low'>
                                <h1>🟢 LOW SEIZURE RISK</h1>
                                <p style='font-size: 1.5rem;'>
                                    No significant risk patterns detected in this window.
                                </p>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        if display_mode == "Clinical":
                            if final_verdict == 1:
                                st.markdown("""
                                <div class='glow-card'>
                                    <h2 style='color: var(--risk-high-color); margin-top: 0;'>🏥 What a patient-facing alert would suggest</h2>
                                    <p style='font-size: 0.95rem; opacity: 0.8;'>Illustrative only: this prototype is not clinically validated.</p>
                                    <ul style='font-size: 1.1rem; line-height: 2;'>
                                        <li><strong>🚫 Stop dangerous activities immediately</strong> (driving, swimming, heights)</li>
                                        <li><strong>🛡️ Move to safe location</strong> (sit or lie down away from hazards)</li>
                                        <li><strong>📞 Alert someone nearby</strong> (caregiver, family, or friend)</li>
                                        <li><strong>💊 Prepare rescue medication</strong> (if prescribed)</li>
                                    </ul>
                                </div>
                                """, unsafe_allow_html=True)
                            else:
                                st.markdown("""
                                <div class='glow-card'>
                                    <h2 style='color: var(--risk-low-color); margin-top: 0;'>✅ No risk pattern found in this window</h2>
                                    <p style='font-size: 0.95rem; opacity: 0.8;'>Illustrative only: this prototype is not clinically validated, so a low score is not an all-clear.</p>
                                    <ul style='font-size: 1.1rem; line-height: 2;'>
                                        <li><strong>💊 Keep to the usual medication schedule</strong></li>
                                        <li><strong>👁️ Keep monitoring</strong> as the care team advises</li>
                                    </ul>
                                </div>
                                """, unsafe_allow_html=True)
                        
                        # --- RESEARCH MODE ---
                        if display_mode == "Research":
                            st.markdown("### 🚦 Segment Status Timeline")
                            fig_timeline = create_segment_status_timeline(valid_segments)
                            st.plotly_chart(fig_timeline, use_container_width=True)

                            st.markdown("### 🔬 Segment-by-Segment Results (with mini-ECG)")
                            num_cols = len(valid_segments)
                            if num_cols > 0:
                                # Three cards per row: nine side by side are too narrow to read
                                cards_per_row = 3
                                cols = []
                                for _ in range(0, num_cols, cards_per_row):
                                    cols.extend(st.columns(cards_per_row))
                                for i, seg in enumerate(valid_segments):
                                    with cols[i]:
                                        seg_idx = seg['segment_idx']
                                        ai_prob_pct = seg['ai_prob'] * 100
                                        heuristic_score_pct = seg['heuristic_score'] * 100
                                        final_score_pct = seg['final_score'] * 100
                                        rules = seg['rules_triggered']
                                        
                                        if seg['final_risk'] == 1:
                                            if seg['heuristic_score'] > seg['ai_prob']:
                                                status = "🚨 HIGH (Rule)"
                                                color = COLOR_HIGH_RISK
                                            else:
                                                status = "⚠️ HIGH (AI)"
                                                color = COLOR_BORDERLINE
                                        else:
                                            status = "✅ LOW"
                                            color = COLOR_LOW_RISK
                                        
                                        st.markdown(f"""
                                        <div class='metric-card' style='border-color: {color};'>
                                            <h4 style='color: {color}; margin: 0;'>Seg {seg_idx} ({seg['start_min']:.0f}-{seg['end_min']:.0f} min)</h4>
                                            <p style='font-size: 1.3rem; font-weight: 800; margin: 5px 0; color: {color};'>{status}</p>
                                            <p style='font-size: 1rem; font-weight: 700; color: var(--dark-text); margin: 0 0 5px 0;'>Score: {final_score_pct:.1f}%</p>
                                            <hr style='border: 1px solid var(--secondary-color); margin: 5px 0;'>
                                            <p style='font-size: 0.85rem; color: var(--dark-text); margin: 0; text-align: left;'>AI Prob: {ai_prob_pct:.1f}%</p>
                                            <p style='font-size: 0.85rem; color: var(--dark-text); margin: 0; text-align: left;'>Heuristic: {heuristic_score_pct:.1f}%</p>
                                            <p style='font-size: 0.75rem; color: var(--dark-text); margin: 5px 0 0 0; text-align: left; opacity: 0.7;'><i>Rules: {rules}</i></p>
                                        </div>
                                        """, unsafe_allow_html=True)
                                        
                                        # Add the mini-plot
                                        mini_fig = create_mini_segment_plot(seg['filtered_ecg'], seg['fs'])
                                        st.plotly_chart(mini_fig, use_container_width=True)

                                        # --- NEW: BIOMARKER EXPANDER ---
                                        with st.expander(f"Biomarkers for Segment {seg_idx}"):
                                            hrv_metrics = seg['hrv_metrics']
                                            sub_tab1, sub_tab2, sub_tab3, sub_tab4 = st.tabs(["⏱️ Time", "📊 Freq", "🔄 Nonlin", "🔬 Signal"])
                                            
                                            with sub_tab1:
                                                if 'Error' not in hrv_metrics['Time Domain']:
                                                    metric_cols = st.columns(2)
                                                    metrics_list = list(hrv_metrics['Time Domain'].items())
                                                    for j, (key, value) in enumerate(metrics_list):
                                                        metric_cols[j % 2].metric(label=key, value=f"{value:.2f}")
                                                else:
                                                    st.warning("Insufficient data for Time Domain analysis.")
                                            
                                            with sub_tab2:
                                                if 'Error' not in hrv_metrics['Frequency Domain']:
                                                    metric_cols = st.columns(2)
                                                    metrics_list = list(hrv_metrics['Frequency Domain'].items())
                                                    for j, (key, value) in enumerate(metrics_list):
                                                        metric_cols[j % 2].metric(label=key, value=f"{value:.2f}")
                                                else:
                                                    st.warning("Insufficient data for Frequency Domain analysis.")

                                            with sub_tab3:
                                                if 'Error' not in hrv_metrics['Nonlinear']:
                                                    metric_cols = st.columns(2)
                                                    metrics_list = list(hrv_metrics['Nonlinear'].items())
                                                    for j, (key, value) in enumerate(metrics_list):
                                                        metric_cols[j % 2].metric(label=key, value=f"{value:.2f}")
                                                else:
                                                    st.warning("Insufficient data for Nonlinear analysis.")

                                            with sub_tab4:
                                                if 'Error' not in hrv_metrics['Signal Quality']:
                                                    metric_cols = st.columns(2)
                                                    metrics_list = list(hrv_metrics['Signal Quality'].items())
                                                    for j, (key, value) in enumerate(metrics_list):
                                                        metric_cols[j % 2].metric(label=key, value=f"{int(value)}" if "R-peaks" in key else f"{value:.3f}")
                                                else:
                                                    st.warning("Insufficient data for Signal Quality analysis.")

                            
                            st.markdown("<br>", unsafe_allow_html=True)

                            st.markdown("### 📈 Biomarker Trends (across segments)")
                            fig_trends = create_biomarker_trends(valid_segments)
                            if fig_trends:
                                st.plotly_chart(fig_trends, use_container_width=True)

                            with st.expander("🔬 Session & Export"):
                                # Session Summary
                                st.markdown("#### 📋 Session Summary")
                                total_windows = len(st.session_state.analyzed_windows)
                                high_risk_windows = sum(1 for w in st.session_state.analyzed_windows if w['final_verdict'] == 1)
                                if total_windows > 0:
                                    avg_score_all = np.mean([w['avg_score'] for w in st.session_state.analyzed_windows]) * 100
                                    high_risk_perc = high_risk_windows / total_windows * 100
                                else:
                                    avg_score_all = 0
                                    high_risk_perc = 0
                                    
                                st.metric(label="Total 10-min Windows Analyzed", value=total_windows)
                                st.metric(label="Windows Flagged as HIGH RISK", value=f"{high_risk_windows} ({high_risk_perc:.0f}% of total)")
                                st.metric(label="Average Final Score Across All Windows", value=f"{avg_score_all:.1f}%")

                                if seizure_segments > 0:
                                    st.metric(label="Ground Truth Validation", value=f"Detected {ground_truth_hits} of {seizure_segments} seizure segments")

                                # Export Button
                                st.markdown("#### 📥 Export Segment Data")
                                df_rows = []
                                for seg in valid_segments:
                                    row = {
                                        'segment_idx': seg['segment_idx'],
                                        'start_min': seg['start_min'],
                                        'end_min': seg['end_min'],
                                        'ai_prob': seg['ai_prob'],
                                        'heuristic_score': seg['heuristic_score'],
                                        'final_score': seg['final_score'],
                                        'final_risk': seg['final_risk'],
                                        'rules_triggered': seg['rules_triggered'],
                                    }
                                    # Add HRV metrics
                                    for domain, metrics in seg['hrv_metrics'].items():
                                        if 'Error' not in metrics:
                                            for key, val in metrics.items():
                                                row[f"{domain}_{key}"] = val
                                    df_rows.append(row)
                                
                                df_export = pd.DataFrame(df_rows)
                                csv = df_export.to_csv(index=False).encode('utf-8')
                                
                                st.download_button(
                                    label="Download Segment Report (CSV)",
                                    data=csv,
                                    file_name=f"NeuroAlert_Report_{os.path.splitext(source_name)[0]}_{window_start_minutes:.0f}min.csv",
                                    mime='text/csv',
                                )
                                
                                # PDF Export
                                if PDF_SUPPORT:
                                    pdf_buffer = generate_pdf_report(
                                        valid_segments, 
                                        st.session_state.get('baseline_metrics', {}),
                                        window_start_minutes,
                                        window_end_minutes,
                                        source_name,
                                        st.session_state.get('baseline_duration', 0)
                                    )
                                    st.download_button(
                                        label="Download Full Report (PDF)",
                                        data=pdf_buffer,
                                        file_name=f"NeuroAlert_Report_{os.path.splitext(source_name)[0]}_{window_start_minutes:.0f}min.pdf",
                                        mime='application/pdf',
                                    )
                                else:
                                    st.info("Install 'reportlab' (`pip install reportlab`) to enable PDF exports.")
                        
                except Exception as e:
                    st.error(f"⚠️ Analysis error: {str(e)}")
                    import traceback
                    with st.expander("Technical details"):
                        st.code(traceback.format_exc())
                    progress_bar.empty()
        
        # Auto-advance logic
        if demo_mode and st.session_state.get('demo_mode_active', False):
            st.warning("Demo Mode Active: Advancing window...")
            with st.spinner(f"Waiting {DEMO_MODE_DELAY_SEC}s..."):
                time.sleep(DEMO_MODE_DELAY_SEC)
            
            new_start = st.session_state.window_start_minutes + DEMO_MODE_STEP_SIZE_MIN
            if new_start > max_window_start:
                st.success("✅ Demo complete!")
                st.session_state.demo_mode_active = False
            else:
                st.session_state.window_start_minutes = new_start
            
            st.rerun()

    st.markdown("---")
    st.markdown(f"""
    <div class='glow-card' style='text-align: center;'>
        <h3 style='margin: 0 0 15px 0;'>🧠 NeuroAlert</h3>
        <p style='margin: 5px 0;'><strong>AI + Adaptive Heuristic Seizure Prediction</strong></p>
        <p style='margin: 5px 0;'>Built by Parth Kapoor · <a href='{GITHUB_URL}' target='_blank' style='color: var(--primary-color);'>Source code on GitHub</a></p>
        <p style='font-size: 0.9rem; opacity: 0.8;'>Research/educational use only. Not for clinical diagnosis.</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    if not EDF_SUPPORT:
        st.error("Fatal Error: MNE Python library not found. Please install it: `pip install mne`")
    else:
        main()