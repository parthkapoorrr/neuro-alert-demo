"""
NeuroAlert — Model Training Pipeline

Trains an XGBoost seizure prediction model optimized for HIGH RECALL.
Uses CalibratedClassifierCV for well-calibrated probabilities.

Usage:
  # With synthetic data:
  python generate_synthetic_training_data.py --output-dir ./data
  python train_model.py --synthetic --data-dir ./data --output-dir .

  # With real EDF files:
  python train_model.py --edf-dir /path/to/edfs --output-dir .
"""

import numpy as np
import json
import os
import argparse
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import (classification_report, roc_auc_score,
                             precision_recall_fscore_support, confusion_matrix)
from sklearn.calibration import CalibratedClassifierCV
from scipy.stats import uniform, randint
import joblib
import pickle


FEATURE_NAMES = [
    'mean_rr', 'sdnn', 'rmssd', 'sdsd', 'pnn50', 'mean_hr',
    'lf_power', 'hf_power', 'lf_hf_ratio',
    'signal_std', 'signal_max', 'signal_mad', 'n_peaks',
    'rr_range', 'median_rr'
]


def load_synthetic_data(data_dir):
    """Load pre-generated synthetic training data."""
    X_train = np.load(os.path.join(data_dir, "X_train.npy"))
    y_train = np.load(os.path.join(data_dir, "y_train.npy"))
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    return X_train, y_train, X_test, y_test


def train_model(X_train, y_train, cv_folds=5, n_iter=50, seed=42):
    """
    Train XGBoost with RandomizedSearchCV optimized for recall.
    Returns (best_model, calibrated_model, scaler, cv_results).
    """
    try:
        from xgboost import XGBClassifier
    except ImportError:
        print("XGBoost not installed. Install with: pip install xgboost")
        raise

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    # Class weight for imbalance
    n_pos = int(y_train.sum())
    n_neg = len(y_train) - n_pos
    scale_pos = n_neg / max(n_pos, 1)

    # Hyperparameter search space
    param_dist = {
        'n_estimators': randint(100, 500),
        'max_depth': randint(3, 10),
        'learning_rate': uniform(0.01, 0.3),
        'subsample': uniform(0.6, 0.4),
        'colsample_bytree': uniform(0.6, 0.4),
        'min_child_weight': randint(1, 10),
        'gamma': uniform(0, 0.5),
        'reg_alpha': uniform(0, 1),
        'reg_lambda': uniform(0.5, 2),
    }

    base_model = XGBClassifier(
        scale_pos_weight=scale_pos,
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=seed,
        n_jobs=-1
    )

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    # Optimize for recall — we'd rather have false positives than miss a seizure
    search = RandomizedSearchCV(
        base_model, param_dist,
        n_iter=n_iter,
        scoring='recall',
        cv=cv,
        random_state=seed,
        n_jobs=-1,
        verbose=1
    )

    print(f"Running RandomizedSearchCV ({n_iter} iterations, {cv_folds}-fold CV)...")
    search.fit(X_scaled, y_train)

    best_model = search.best_estimator_
    print(f"Best params: {search.best_params_}")
    print(f"Best CV recall: {search.best_score_:.4f}")

    # Calibrate probabilities
    print("Calibrating probabilities with CalibratedClassifierCV...")
    calibrated = CalibratedClassifierCV(best_model, cv=cv, method='isotonic')
    calibrated.fit(X_scaled, y_train)

    return best_model, calibrated, scaler, search.cv_results_


def evaluate_model(model, scaler, X_test, y_test):
    """Evaluate and print comprehensive metrics."""
    X_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_scaled)
    y_prob = model.predict_proba(X_scaled)[:, 1]

    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Seizure Risk']))

    auc = roc_auc_score(y_test, y_prob)
    print(f"AUC-ROC: {auc:.4f}")

    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
    print(f"Precision: {precision:.4f}")
    print(f"Recall (Sensitivity): {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    print(f"Specificity: {specificity:.4f}")
    print(f"Confusion Matrix: TP={tp}, FP={fp}, FN={fn}, TN={tn}")

    return {
        'auc_roc': float(auc),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'specificity': float(specificity),
        'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'tn': int(tn)
    }


def export_model(model, scaler, metrics, output_dir, feature_names=FEATURE_NAMES):
    """Save model, scaler, and metadata."""
    os.makedirs(output_dir, exist_ok=True)

    model_path = os.path.join(output_dir, 'neuroalert_hybrid_ecg_only.pkl')
    scaler_path = os.path.join(output_dir, 'scaler.pkl')
    meta_path = os.path.join(output_dir, 'model_metadata.json')

    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved: {model_path}")

    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"Scaler saved: {scaler_path}")

    metadata = {
        'version': '3.0',
        'n_features': len(feature_names),
        'feature_names': feature_names,
        'metrics': metrics,
        'training_config': {
            'optimizer': 'RandomizedSearchCV',
            'scoring': 'recall',
            'calibration': 'isotonic'
        }
    }
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved: {meta_path}")


def main():
    parser = argparse.ArgumentParser(description="Train NeuroAlert seizure prediction model")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic data")
    parser.add_argument("--data-dir", default="./data", help="Directory with .npy files")
    parser.add_argument("--edf-dir", default=None, help="Directory with EDF files")
    parser.add_argument("--output-dir", default=".", help="Where to save model files")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--n-iter", type=int, default=50, help="RandomizedSearchCV iterations")
    parser.add_argument("--pre-ictal-minutes", type=int, default=5)
    args = parser.parse_args()

    if args.synthetic or args.edf_dir is None:
        print("Loading synthetic training data...")
        X_train, y_train, X_test, y_test = load_synthetic_data(args.data_dir)
    else:
        print(f"EDF-based training from {args.edf_dir} not yet implemented.")
        print("Use --synthetic flag with pre-generated data for now.")
        return

    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Train positive rate: {y_train.mean():.2%}")

    best_model, calibrated_model, scaler, cv_results = train_model(
        X_train, y_train, cv_folds=args.cv_folds, n_iter=args.n_iter
    )

    # Evaluate calibrated model
    metrics = evaluate_model(calibrated_model, scaler, X_test, y_test)

    # Export
    export_model(calibrated_model, scaler, metrics, args.output_dir)
    print("\nDone! Model ready for deployment.")


if __name__ == "__main__":
    main()
