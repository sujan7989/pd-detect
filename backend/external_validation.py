"""
PD Detect Pro — Cross-Cohort External Validation Harness
Evaluates the saved anti-leakage ensemble against external Parkinson's voice
cohorts (e.g., Italian Parkinson's Voice & Speech, MDVR-KCL) when placed locally.
Strictly honest: reports `awaiting_dataset` if licensed external files are absent.
"""

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    recall_score,
    roc_auc_score,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
EXTERNAL_DIR = os.path.join(BASE_DIR, "data", "external")

if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from model_trainer import UCI_FEATURES


SUPPORTED_COHORTS = [
    {
        "id": "italian_pvs",
        "name": "Italian Parkinson's Voice & Speech",
        "expected_csv": os.path.join(EXTERNAL_DIR, "italian_pvs.csv"),
        "source_note": "Public academic corpus (requires manual download due to licensing).",
    },
    {
        "id": "mdvr_kcl",
        "name": "MDVR-KCL (Mobile Device Voice Recordings)",
        "expected_csv": os.path.join(EXTERNAL_DIR, "mdvr_kcl.csv"),
        "source_note": "King's College London dataset (requires manual download via Zenodo).",
    },
]


def evaluate_external_csv(csv_path: str, threshold: float = 0.80) -> dict:
    """Evaluate a CSV containing UCI_FEATURES columns + binary `status` column."""
    df = pd.read_csv(csv_path)
    missing = [c for c in UCI_FEATURES + ["status"] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {missing}")

    ensemble = joblib.load(os.path.join(MODELS_DIR, "ensemble.pkl"))
    X = df[UCI_FEATURES].values.astype(np.float64)
    y = df["status"].values.astype(int)
    probs = ensemble.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)

    return {
        "samples": int(len(df)),
        "roc_auc": round(float(roc_auc_score(y, probs)), 4),
        "pr_auc": round(float(average_precision_score(y, probs)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, preds)), 4),
        "sensitivity": round(float(recall_score(y, preds, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y, probs)), 4),
        "threshold": threshold,
    }


def get_external_validation_report() -> dict:
    """Return real validation results for present datasets, honest status for absent ones."""
    cohorts = []
    for meta in SUPPORTED_COHORTS:
        entry = {
            "id": meta["id"],
            "name": meta["name"],
            "source_note": meta["source_note"],
        }
        if os.path.exists(meta["expected_csv"]):
            try:
                entry["status"] = "evaluated"
                entry["metrics"] = evaluate_external_csv(meta["expected_csv"])
            except Exception as e:
                entry["status"] = "error"
                entry["error"] = str(e)
        else:
            entry["status"] = "awaiting_dataset"
            entry["metrics"] = None
        cohorts.append(entry)

    return {
        "external_dir": EXTERNAL_DIR,
        "cohorts": cohorts,
        "note": "Place labeled UCI-aligned feature CSVs into backend/data/external/ to run instant cross-cohort evaluation.",
    }


if __name__ == "__main__":
    print(json.dumps(get_external_validation_report(), indent=2))
