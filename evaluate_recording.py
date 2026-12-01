"""
NeuroAlert: run the app's analysis over a whole EDF recording, outside the web UI.

Slides the 10-minute analysis window across the recording and prints each window's
verdict next to the known seizure times (Siena Scalp EEG Database files). It calls
exactly the same functions as the Streamlit app, with the app's default settings.

Usage:
    python evaluate_recording.py sample_data/PN00-4_ECG.edf
    python evaluate_recording.py path/to/PN05-2.edf --step 0.5 --csv results.csv
"""

import argparse
import logging
import os
import sys
import warnings

import numpy as np
import pandas as pd


def label_window(start_min, end_min, seizure_intervals, horizon_min):
    """Relation of a window to the recorded seizures."""
    for onset_s, offset_s in seizure_intervals:
        onset, offset = onset_s / 60, offset_s / 60
        if start_min < offset and end_min > onset:
            return "seizure in window"
        if 0 <= onset - end_min <= horizon_min:
            return f"before seizure (ends {onset - end_min:.1f} min before onset)"
    if any(start_min >= offset_s / 60 for _, offset_s in seizure_intervals):
        return "after seizure"
    return "no seizure nearby"


def main():
    parser = argparse.ArgumentParser(description="Evaluate NeuroAlert on one EDF recording")
    parser.add_argument("edf", help="EDF file with an ECG/EKG channel")
    parser.add_argument("--step", type=float, default=1.0, help="Window step in minutes (default 1)")
    parser.add_argument("--baseline-min", type=float, default=10.0, help="Baseline length in minutes (default 10)")
    parser.add_argument("--horizon-min", type=float, default=10.0, help="Pre-ictal horizon in minutes (default 10)")
    parser.add_argument("--csv", help="Optional path to save the per-window table")
    args = parser.parse_args()

    # Importing the app runs its Streamlit page setup in "bare mode"; keep the console quiet.
    warnings.filterwarnings("ignore")
    logging.getLogger("streamlit").setLevel(logging.ERROR)
    logging.disable(logging.WARNING)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import app

    with open(args.edf, "rb") as f:
        ecg, fs, _, name = app.read_edf_file(f.read(), os.path.basename(args.edf))
    if ecg is None:
        sys.exit("Could not read an ECG channel from this file.")

    total_min = len(ecg) / fs / 60
    seizures = app.get_seizure_intervals_for_file(name)
    print(f"Recording: {name}  |  {total_min:.1f} min at {fs:.0f} Hz  |  "
          f"model: {'loaded' if app.model is not None else 'missing (heuristics only)'}")
    for onset_s, offset_s in seizures:
        print(f"Known seizure: {onset_s / 60:.2f}-{offset_s / 60:.2f} min")
    if not seizures:
        print("No seizure times known for this file (not in the Siena list).")

    baseline, baseline_ok, _, baseline_peaks = app.compute_patient_baseline(ecg, fs, args.baseline_min)
    thresholds = app.derive_adaptive_thresholds(baseline, app.ADAPTIVE_THRESHOLD_MULTIPLIER_DEFAULT) if baseline_ok else None
    if baseline_ok:
        print(f"Patient baseline (first {args.baseline_min:.0f} min, {baseline_peaks} beats): "
              f"HR {baseline['Mean_HR']['mean']:.1f} ± {baseline['Mean_HR']['std']:.1f} bpm, "
              f"SDNN {baseline['SDNN']['mean']:.1f} ± {baseline['SDNN']['std']:.1f} ms")
    else:
        print("Baseline insufficient: using population thresholds.")

    rows = []
    starts = np.arange(0.0, max(0.0, total_min - 10.0) + 1e-9, args.step)
    for start in starts:
        window = ecg[int(start * 60 * fs): int((start + 10) * 60 * fs)]
        results, skipped = app.analyze_window(
            window, fs, start, model=app.model, scaler=app.scaler,
            adaptive_thresholds=thresholds, baseline_metrics=baseline if baseline_ok else None)
        valid = [r for r in results if r is not None]
        verdict, flagged = app.window_verdict(valid, True, 2) if valid else (0, 0)
        rows.append({
            "window_min": f"{start:.1f}-{start + 10:.1f}",
            "relation": label_window(start, start + 10, seizures, args.horizon_min),
            "valid_segments": len(valid),
            "flagged_segments": flagged,
            "mean_ai_prob": np.mean([r["ai_prob"] for r in valid]) if valid else np.nan,
            "mean_rule_score": np.mean([r["heuristic_score"] for r in valid]) if valid else np.nan,
            "mean_final_score": np.mean([r["final_score"] for r in valid]) if valid else np.nan,
            "verdict": "HIGH RISK" if verdict else "low",
        })

    table = pd.DataFrame(rows)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.2f}".format):
        print()
        print(table.to_string(index=False))

    print("\nWindows flagged HIGH RISK, by relation to the seizure:")
    groups = table["relation"].str.split(" \\(").str[0]
    for relation, part in table.groupby(groups):
        print(f"  {relation:18s} {int((part['verdict'] == 'HIGH RISK').sum())} of {len(part)}")
    print("\nOne recording is a walkthrough, not an accuracy estimate.")

    if args.csv:
        table.to_csv(args.csv, index=False)
        print(f"Saved {args.csv}")


if __name__ == "__main__":
    main()
