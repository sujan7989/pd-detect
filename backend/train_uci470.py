"""
PD Detect Pro — Real Multi-Subject Clinical Speech Benchmark (UCI ID 470)
Dataset: Sakar et al. (2019), UCI Parkinson's Disease Classification
         756 recordings · 252 UNIQUE subjects (188 PD, 64 Healthy) · 752 speech features
Protocol: STRICT Subject-Wise StratifiedGroupKFold (5 folds, ZERO patient overlap).
          NO pre-split augmentation. All scaling & feature selection inside each fold.
"""

import json
import os
import warnings
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_CSV = os.path.join(BASE_DIR, "data", "uci470", "pd_speech_features.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")


def load_uci470():
    # UCI 470 CSV has a 2-row header (category row 0, column names row 1)
    df = pd.read_csv(DATA_CSV, header=1)
    subjects = df["id"].values
    y = df["class"].values.astype(int)
    feature_cols = [c for c in df.columns if c not in ("id", "class")]
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)
    return df, X, y, subjects, feature_cols


def eval_oof(pipe, X, y, splits):
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in splits:
        m = clone(pipe)
        m.fit(X[tr], y[tr])
        oof[va] = m.predict_proba(X[va])[:, 1]
    return oof


def summarize(y_true, y_prob, thr=0.5):
    y_pred = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "sensitivity": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(spec, 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main():
    print("=" * 72)
    print("  PD Detect Pro — UCI ID 470 Real Benchmark (252 Unique Subjects!)")
    print("=" * 72)

    df, X, y, subjects, feature_cols = load_uci470()
    uniq = np.unique(subjects)
    subj_y = np.array([int(y[subjects == s][0]) for s in uniq])
    print(f"Samples: {len(df)} | Features: {len(feature_cols)} | Unique Subjects: {len(uniq)} (PD: {int(subj_y.sum())}, Healthy: {int((subj_y==0).sum())})")

    sgkf = StratifiedGroupKFold(n_splits=5)
    group_splits = list(sgkf.split(X, y, groups=subjects))
    for i, (tr, va) in enumerate(group_splits):
        assert not set(subjects[tr]).intersection(set(subjects[va])), f"Leakage in fold {i}"
    print("[PASS] Zero subject overlap verified across all 5 StratifiedGroupKFold splits.\n")

    prep = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("select", SelectKBest(f_classif, k=120)),
    ]

    candidates = {
        "LogisticRegression": Pipeline(prep + [("clf", LogisticRegression(C=0.2, class_weight="balanced", max_iter=2000, random_state=42))]),
        "SVM_RBF": Pipeline(prep + [("clf", SVC(kernel="rbf", C=2.0, gamma="scale", class_weight="balanced", probability=True, random_state=42))]),
        "RandomForest": Pipeline(prep + [("clf", RandomForestClassifier(n_estimators=400, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=-1))]),
        "ExtraTrees": Pipeline(prep + [("clf", ExtraTreesClassifier(n_estimators=400, max_depth=12, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1))]),
        "HistGradientBoosting": Pipeline(prep + [("clf", HistGradientBoostingClassifier(max_iter=220, max_depth=4, learning_rate=0.05, l2_regularization=1.5, class_weight="balanced", random_state=42))]),
    }

    leaderboard = {}
    oof_map = {}
    print(f"{'Model':<22} {'ROC-AUC':>8} {'PR-AUC':>8} {'BalAcc':>8} {'Sens':>8} {'Spec':>8} {'Brier':>8}")
    print("-" * 74)
    for name, pipe in candidates.items():
        oof = eval_oof(pipe, X, y, group_splits)
        oof_map[name] = oof
        m = summarize(y, oof)
        leaderboard[name] = m
        print(f"{name:<22} {m['roc_auc']:>8.4f} {m['pr_auc']:>8.4f} {m['balanced_accuracy']:>8.4f} {m['sensitivity']:>8.4f} {m['specificity']:>8.4f} {m['brier_score']:>8.4f}")

    # Soft-voting ensemble (strictly inside each fold)
    ens = Pipeline(prep + [(
        "clf",
        VotingClassifier(
            estimators=[
                ("lr", LogisticRegression(C=0.2, class_weight="balanced", max_iter=2000, random_state=42)),
                ("svm", SVC(kernel="rbf", C=2.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)),
                ("rf", RandomForestClassifier(n_estimators=400, max_depth=10, min_samples_leaf=3, class_weight="balanced", random_state=42, n_jobs=-1)),
                ("et", ExtraTreesClassifier(n_estimators=400, max_depth=12, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)),
                ("hgb", HistGradientBoostingClassifier(max_iter=220, max_depth=4, learning_rate=0.05, l2_regularization=1.5, class_weight="balanced", random_state=42)),
            ],
            voting="soft",
            weights=[2, 2, 2, 2, 2],
        ),
    )])

    ens_oof = eval_oof(ens, X, y, group_splits)
    ens_rec = summarize(y, ens_oof)

    # Patient-level aggregated (mean across each patient's 3 recordings!)
    subj_prob = np.array([float(np.mean(ens_oof[subjects == s])) for s in uniq])
    ens_subj = summarize(subj_y, subj_prob)

    # Naive random split for leakage comparison
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    ens_naive_oof = eval_oof(ens, X, y, list(skf.split(X, y)))
    ens_naive = summarize(y, ens_naive_oof)

    print("\n--- Ensemble Results (UCI ID 470 · 252 Real Unique Subjects) ---")
    print(f"Naive Random 5-Fold (LEAKED!)   | ROC-AUC: {ens_naive['roc_auc']:.4f} | Acc: {ens_naive['accuracy']:.4f} | Brier: {ens_naive['brier_score']:.4f}")
    print(f"Subject-Wise Recording-Level    | ROC-AUC: {ens_rec['roc_auc']:.4f} | PR-AUC: {ens_rec['pr_auc']:.4f} | BalAcc: {ens_rec['balanced_accuracy']:.4f} | Brier: {ens_rec['brier_score']:.4f}")
    print(f"Subject-Wise Patient-Level(252) | ROC-AUC: {ens_subj['roc_auc']:.4f} | PR-AUC: {ens_subj['pr_auc']:.4f} | BalAcc: {ens_subj['balanced_accuracy']:.4f} | Sens: {ens_subj['sensitivity']:.4f} | Spec: {ens_subj['specificity']:.4f}")

    # Save trained UCI-470 model + card
    os.makedirs(MODELS_DIR, exist_ok=True)
    ens.fit(X, y)
    joblib.dump(ens, os.path.join(MODELS_DIR, "uci470_ensemble.pkl"))

    card = {
        "dataset": "UCI Parkinson's Disease Classification (ID 470 · Sakar et al., 2019)",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "total_recordings": int(len(df)),
        "unique_subjects": int(len(uniq)),
        "pd_subjects": int(subj_y.sum()),
        "healthy_subjects": int((subj_y == 0).sum()),
        "raw_feature_count": len(feature_cols),
        "selected_features_per_fold": 120,
        "validation_protocol": "Strict Subject-Wise StratifiedGroupKFold (5 folds, ZERO patient overlap)",
        "metrics": {
            "naive_random_leaked": ens_naive,
            "subject_wise_recording_level": ens_rec,
            "subject_wise_patient_level_252": ens_subj,
        },
        "candidate_leaderboard": leaderboard,
    }
    with open(os.path.join(MODELS_DIR, "uci470_model_card.json"), "w") as f:
        json.dump(card, f, indent=2)
    print(f"\nSaved uci470_ensemble.pkl & uci470_model_card.json to {MODELS_DIR}")


if __name__ == "__main__":
    main()
