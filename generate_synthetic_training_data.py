"""
NeuroAlert — Synthetic ECG Training Data Generator

Generates realistic ECG-like HRV feature vectors for model training
without requiring actual EDF patient files.

Segments:
  - Normal: regular RR intervals, stable HRV
  - Pre-ictal: increasing HR, elevated SDNN, LF/HF shift (5 min before seizure)
  - Ictal: tachycardia, very high SDNN, extreme LF/HF

Usage:
  python generate_synthetic_training_data.py --output-dir ./data --n-normal 1500 --n-preictal 300 --n-ictal 150
"""

import numpy as np
import argparse
import os


def generate_normal_features(n=1500, seed=42):
    """Generate feature vectors for normal (interictal) ECG segments."""
    rng = np.random.RandomState(seed)
    features = []
    for _ in range(n):
        mean_rr = rng.normal(800, 80)          # ~75 BPM
        sdnn = rng.normal(40, 15)
        sdnn = max(5, sdnn)
        rmssd = rng.normal(30, 12)
        rmssd = max(3, rmssd)
        sdsd = rmssd * rng.uniform(0.8, 1.2)
        pnn50 = rng.normal(15, 8)
        pnn50 = np.clip(pnn50, 0, 60)
        mean_hr = 60000 / max(mean_rr, 300)

        lf_power = rng.normal(400, 150)
        lf_power = max(10, lf_power)
        hf_power = rng.normal(250, 100)
        hf_power = max(10, hf_power)
        lf_hf = lf_power / hf_power

        signal_std = rng.normal(0.3, 0.1)
        signal_max = rng.normal(1.2, 0.3)
        signal_mad = rng.normal(0.05, 0.02)
        n_peaks = int(rng.normal(mean_hr * 2 / 60, 5))  # ~2 min segment
        rr_range = rng.normal(150, 60)
        rr_range = max(20, rr_range)
        median_rr = mean_rr + rng.normal(0, 10)

        features.append([mean_rr, sdnn, rmssd, sdsd, pnn50, mean_hr,
                         lf_power, hf_power, lf_hf,
                         signal_std, signal_max, signal_mad, n_peaks,
                         rr_range, median_rr])
    return np.array(features)


def generate_preictal_features(n=300, seed=43):
    """Generate feature vectors for pre-ictal segments (5 min before seizure)."""
    rng = np.random.RandomState(seed)
    features = []
    for _ in range(n):
        mean_rr = rng.normal(650, 90)          # elevated HR
        sdnn = rng.normal(80, 30)              # elevated variability
        sdnn = max(10, sdnn)
        rmssd = rng.normal(55, 20)
        rmssd = max(5, rmssd)
        sdsd = rmssd * rng.uniform(0.9, 1.3)
        pnn50 = rng.normal(25, 12)
        pnn50 = np.clip(pnn50, 0, 70)
        mean_hr = 60000 / max(mean_rr, 300)

        lf_power = rng.normal(700, 250)
        lf_power = max(20, lf_power)
        hf_power = rng.normal(150, 80)
        hf_power = max(5, hf_power)
        lf_hf = lf_power / hf_power            # elevated ratio

        signal_std = rng.normal(0.4, 0.15)
        signal_max = rng.normal(1.5, 0.4)
        signal_mad = rng.normal(0.07, 0.03)
        n_peaks = int(rng.normal(mean_hr * 2 / 60, 8))
        rr_range = rng.normal(300, 100)
        rr_range = max(50, rr_range)
        median_rr = mean_rr + rng.normal(0, 20)

        features.append([mean_rr, sdnn, rmssd, sdsd, pnn50, mean_hr,
                         lf_power, hf_power, lf_hf,
                         signal_std, signal_max, signal_mad, n_peaks,
                         rr_range, median_rr])
    return np.array(features)


def generate_ictal_features(n=150, seed=44):
    """Generate feature vectors for ictal (seizure) segments."""
    rng = np.random.RandomState(seed)
    features = []
    for _ in range(n):
        mean_rr = rng.normal(500, 100)         # tachycardia
        sdnn = rng.normal(120, 40)             # very high variability
        sdnn = max(15, sdnn)
        rmssd = rng.normal(80, 30)
        rmssd = max(8, rmssd)
        sdsd = rmssd * rng.uniform(1.0, 1.5)
        pnn50 = rng.normal(35, 15)
        pnn50 = np.clip(pnn50, 0, 80)
        mean_hr = 60000 / max(mean_rr, 250)

        lf_power = rng.normal(1000, 350)
        lf_power = max(30, lf_power)
        hf_power = rng.normal(100, 60)
        hf_power = max(3, hf_power)
        lf_hf = lf_power / hf_power

        signal_std = rng.normal(0.6, 0.2)
        signal_max = rng.normal(2.0, 0.5)
        signal_mad = rng.normal(0.1, 0.04)
        n_peaks = int(rng.normal(mean_hr * 2 / 60, 10))
        rr_range = rng.normal(500, 150)
        rr_range = max(80, rr_range)
        median_rr = mean_rr + rng.normal(0, 30)

        features.append([mean_rr, sdnn, rmssd, sdsd, pnn50, mean_hr,
                         lf_power, hf_power, lf_hf,
                         signal_std, signal_max, signal_mad, n_peaks,
                         rr_range, median_rr])
    return np.array(features)


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic ECG training data")
    parser.add_argument("--output-dir", default=".", help="Output directory")
    parser.add_argument("--n-normal", type=int, default=1500)
    parser.add_argument("--n-preictal", type=int, default=300)
    parser.add_argument("--n-ictal", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Generating {args.n_normal} normal, {args.n_preictal} pre-ictal, {args.n_ictal} ictal segments...")

    X_normal = generate_normal_features(args.n_normal, args.seed)
    X_preictal = generate_preictal_features(args.n_preictal, args.seed + 1)
    X_ictal = generate_ictal_features(args.n_ictal, args.seed + 2)

    y_normal = np.zeros(len(X_normal))
    y_preictal = np.ones(len(X_preictal))
    y_ictal = np.ones(len(X_ictal))

    X_all = np.vstack([X_normal, X_preictal, X_ictal])
    y_all = np.concatenate([y_normal, y_preictal, y_ictal])

    # Shuffle
    rng = np.random.RandomState(args.seed)
    idx = rng.permutation(len(X_all))
    X_all = X_all[idx]
    y_all = y_all[idx]

    # 80/20 split
    split = int(0.8 * len(X_all))
    X_train, X_test = X_all[:split], X_all[split:]
    y_train, y_test = y_all[:split], y_all[split:]

    np.save(os.path.join(args.output_dir, "X_train.npy"), X_train)
    np.save(os.path.join(args.output_dir, "y_train.npy"), y_train)
    np.save(os.path.join(args.output_dir, "X_test.npy"), X_test)
    np.save(os.path.join(args.output_dir, "y_test.npy"), y_test)

    print(f"Saved to {args.output_dir}/")
    print(f"  Train: {X_train.shape[0]} samples ({int(y_train.sum())} positive)")
    print(f"  Test:  {X_test.shape[0]} samples ({int(y_test.sum())} positive)")


if __name__ == "__main__":
    main()
