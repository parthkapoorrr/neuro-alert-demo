# 🧠 NeuroAlert

**Seizure-risk screening from ECG heart-rate variability: a research prototype.**

[**Live demo**](https://parthkapoorrr-neuro-alert-demo.hf.space/) · [How it works](#how-it-works) · [Results on a real recording](#results-on-a-real-recording) · [Run it locally](#run-it-locally)

> **Try it in one click:** open the [live demo](https://parthkapoorrr-neuro-alert-demo.hf.space/), press **Load the sample recording**, then **Analyze**. The sample is real hospital ECG with one recorded seizure. (The demo runs on a free server that sleeps when unused, so the first load can take about a minute.)

![NeuroAlert start page: real ECG from the sample recording drawn on ECG paper](docs/start.jpg)

---

## Why ECG

Seizures often change heart rhythm through the autonomic nervous system: heart rate, beat-to-beat variability and the balance between sympathetic and parasympathetic activity can shift around a seizure. Most seizure research uses scalp EEG (19–32 electrodes and a clinical setup), while a single ECG lead is comfortable, cheap, and already in many wearables.

NeuroAlert explores whether **patient-specific changes in heart-rate variability (HRV)** can flag seizure risk, and explains every alert in plain terms (for example *"SDNN 212 ms vs this patient's limit of 124 ms"*).

## How it works

```mermaid
flowchart LR
    A[EDF recording] --> B[ECG channel<br/>auto-detected, 256 Hz]
    B --> C[50/60 Hz notch +<br/>0.5–40 Hz zero-phase band-pass]
    C --> D[Pan–Tompkins<br/>R-peak detection]
    D --> E{Signal-quality<br/>index}
    E -- noisy --> X[segment skipped]
    E -- clean --> F[15 HRV features<br/>per 2-min segment]
    F --> G[XGBoost<br/>probability]
    F --> H[Patient-adaptive rules<br/>vs first 10 min]
    G --> I[Confidence-weighted<br/>fusion]
    H --> I
    I --> J[Temporal smoothing<br/>≥ 2 flagged segments]
    J --> K[Risk + reasons]
```

| Stage | What it does |
|---|---|
| **Pre-processing** | Finds the ECG/EKG channel, resamples to 256 Hz, removes 50/60 Hz mains noise and the DC offset, band-passes 0.5–40 Hz without phase shift. |
| **Beat detection** | Full Pan–Tompkins (band-pass, derivative, squaring, moving-window integration, adaptive dual thresholds, search-back), then physiological RR checks (30–200 bpm). |
| **Signal quality** | Five sub-scores (kurtosis, skewness, QRS-band power, baseline wander, RR consistency). Segments below 0.3 are skipped rather than guessed. |
| **Features** | 15 per 2-minute segment (1-minute hop): mean RR, SDNN, RMSSD, SDSD, pNN50, mean HR, LF and HF power, LF/HF, signal amplitude statistics, beat count, RR range, median RR. Missing spectral features are imputed and the segment's confidence is lowered. |
| **Patient-adaptive rules** | A baseline is learned from the first 10 minutes. Smooth (sigmoid) scores for rises in SDNN and RMSSD, LF/HF shifts, sudden heart-rate jumps and bradycardia, with limits of baseline mean + *k*·SD. |
| **Fusion** | `score = α·AI + (1 − α)·rules`, where α (default 0.6) shrinks when the model is unsure; disagreements are flagged as *conflicting signals*. |
| **Smoothing** | A 10-minute window is high risk only if at least 2 of its 9 segments are flagged, which cuts one-off false alarms. |

The app shows heart rate across the whole recording with known seizures marked, then the selected window's ECG on paper-style grid with its beat-by-beat heart rate. After **Analyze** it shows one bar per segment, split into the part of the score that came from the AI model and the part from the patient's rules, followed by a short summary written from the numbers. Below that come a table with mini-ECGs and plain-language reasons, a close-up rhythm strip, biomarker trends, and CSV/PDF reports. Settings (threshold, AI weight, baseline length and more) are in the sidebar.

![Heart rate across the recording, and the selected window's ECG and heart rate, with the recorded seizure in purple](docs/ecg-window.jpg)

## Results on a real recording

[`evaluate_recording.py`](evaluate_recording.py) slides the 10-minute window across a whole recording using the app's own functions and default settings. On the bundled sample (patient PN00, recording 4, 35 minutes, seizure at 16.8–18.0 min):

```text
python evaluate_recording.py sample_data/PN00-4_ECG.edf
```

| Window (min) | Relation to seizure | Flagged segments | Mean AI prob. | Mean rule score | Verdict |
|---|---|---|---|---|---|
| 0–10 | before (baseline period) | 0 / 9 | 0.93 | 0.03 | low |
| 4–14 | before, ends 2.8 min ahead | 0 / 9 | 0.93 | 0.00 | low |
| 6–16 | before, ends 0.8 min ahead | 2 / 9 | 0.94 | 0.08 | **high** |
| 10–20 | contains the seizure | 5 / 9 | 0.96 | 0.26 | **high** |
| 13–23 | contains the seizure | 7 / 9 | 0.95 | 0.36 | **high** |
| 25–35 | after the seizure | 1 / 9 | 0.94 | 0.09 | low |

Across all 26 one-minute steps, 11 of 11 windows containing the seizure and 7 of 8 windows after it were flagged, against 1 of 7 windows before it.

**What this shows, honestly:**

- **The signal-processing and rule layer works on real ECG.** Heart rate (62 bpm) and HRV are tracked cleanly; the rule score sits near 0 in the calm stretch and rises to about 0.36 during and after the seizure, with explanations such as SDNN and LF/HF far above this patient's own limits. It stays raised for several minutes afterwards, as expected after a seizure.
- **The bundled ML model does not yet discriminate on real data.** It was trained on *synthetic* HRV feature vectors ([`generate_synthetic_training_data.py`](generate_synthetic_training_data.py)) and gives 0.93–0.96 in every window. Some of its synthetic feature scales do not match real ECG (for example, beats per segment and signal amplitude units). The AUC of 0.9995 in [`model_metadata.json`](model_metadata.json) is measured on that synthetic test split and says nothing about real-world performance.
- **The seizure shows in the heart rate, not as a spike in the trace.** Heart rate goes from about 60 to 119 bpm inside the marked seizure (17.5–18.25 min) and is back to normal by 19 min. The tall spike in the ECG at 13.96 min is not the seizure: it lasts 27 ms (a heartbeat lasts about 100), the brain channels show nothing at that moment, and it is most likely an electrode or movement glitch.
- **No early warning on this recording.** The seizure is flagged while it happens. The only window ending before onset that is flagged (6–16 min) is flagged because of that glitch: the beat detector counted its blips as extra beats, which inflated SDNN in the 13–15 and 14–16 min segments. Removing such glitch beats before computing HRV is on the roadmap.
- **One recording with one seizure** is a walkthrough, not an accuracy estimate, and its baseline comes from the same recording. NeuroAlert is not clinically validated and is not a medical device.

![Verdict, and each segment's score split into the AI model's part (grey) and the patient rules' part (teal)](docs/result.jpg)

![Plain-language summary and the segment table with mini-ECGs and reasons](docs/segments.jpg)

## Roadmap

1. **Train and test on real ECG.** The Siena Scalp EEG Database has EKG channels for most of its 14 patients and 47 seizures; train with leave-one-patient-out splits so the model is always tested on unseen patients.
2. **Remove glitch beats before computing HRV:** drop intervals far from their neighbours, as standard HRV tools do. The heart-rate chart already does this for display.
3. **Evaluate like seizure-prediction studies do:** sensitivity, false alarms per hour and warning time, with post-seizure periods excluded.
4. **Temporal models** (for example LSTM or temporal convolution) over sequences of HRV features.
5. **Wearable input:** stream single-lead ECG (or PPG) from a wearable and compute features on-device.
6. **Clinical validation** with hospital partners, then regulatory review (CDSCO / FDA).

## Run it locally

The pinned versions in `requirements.txt` are tested with Python 3.10.

```bash
git clone https://github.com/parthkapoorrr/neuro-alert-demo.git
cd neuro-alert-demo
git lfs pull                      # model files and the sample recording are stored with Git LFS
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Or with Docker:

```bash
docker build -t neuroalert .
docker run -p 8501:8501 neuroalert
```

## Repository

| Path | What it is |
|---|---|
| [`app.py`](app.py) | Streamlit app: signal processing, features, rules, fusion, charts, reports |
| [`evaluate_recording.py`](evaluate_recording.py) | Runs the app's analysis over a whole EDF file and compares it with the known seizure times |
| [`train_model.py`](train_model.py) | Trains the XGBoost model (randomized search for recall, isotonic calibration) |
| [`generate_synthetic_training_data.py`](generate_synthetic_training_data.py) | Synthetic HRV feature vectors used to train the current model |
| `neuroalert_hybrid_ecg_only.pkl`, `scaler.pkl` | The deployed model and its feature scaler |
| [`model_metadata.json`](model_metadata.json) | Feature list and metrics on the synthetic test split |
| `sample_data/PN00-4_ECG.edf` | Sample recording (ECG channel only, see below) |
| `.streamlit/config.toml` | Upload limit (500 MB) and theme |

## Data and credits

The sample recording is the EKG channel of recording **PN00-4** from the **Siena Scalp EEG Database** on PhysioNet, used under the [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) licence. Only the EKG channel was kept; the signal values are unchanged apart from EDF re-encoding.

- Detti, P. (2020). *Siena Scalp EEG Database* (version 1.0.0). PhysioNet. https://doi.org/10.13026/5d4a-j060
- Detti, P., Vatti, G., Zabalo Manrique de Lara, G. (2020). EEG Synchronization Analysis for Seizure Prediction: A Study on Data of Noninvasive Recordings. *Processes*, 8(7), 846.
- Goldberger, A. et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 101(23), e215–e220.

The seizure times built into the app come from the database's published seizure lists.

## Author

**Parth Kapoor**: technical lead (AI architecture, signal processing, Streamlit app, integration).

---

*For research and education only. Not a medical device and not for diagnosis or treatment decisions.*
