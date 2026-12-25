"""
PD Detect Pro v4.0 — Automated Quality, Anti-Leakage & Clinical Safety Tests
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from clinical_assistant import answer_clinical_question
from fhir_export import build_fhir_bundle
from model_trainer import (
    MODELS_DIR,
    UCI_FEATURES,
    extract_subject_id,
    load_uci_dataset,
)
from sklearn.model_selection import StratifiedGroupKFold


class TestAntiLeakageValidation:
    def test_subject_id_extraction(self):
        assert extract_subject_id("phon_R01_S01_1") == "S01"
        assert extract_subject_id("phon_R01_S50_6") == "S50"

    def test_zero_subject_overlap_across_folds(self):
        df, X, y, subjects = load_uci_dataset()
        assert len(df) == 195
        assert len(np.unique(subjects)) == 32
        sgkf = StratifiedGroupKFold(n_splits=5)
        for fold_idx, (tr, va) in enumerate(sgkf.split(X, y, groups=subjects)):
            overlap = set(subjects[tr]).intersection(set(subjects[va]))
            assert not overlap, f"Subject leakage in fold {fold_idx}: {overlap}"

    def test_model_card_exists_and_honest(self):
        card_path = os.path.join(MODELS_DIR, "model_card.json")
        assert os.path.exists(card_path), "model_card.json missing — run model_trainer.py"
        with open(card_path) as f:
            card = json.load(f)

        assert card["model_version"] == "4.0.0"
        assert card["validation_protocol"]["leakage_checks_passed"] is True
        assert card["validation_protocol"]["pre_split_augmentation"] is False
        assert "ABSTAIN" in card["screening_policy"]["corrupted_audio_policy"]

        m = card["metrics"]["subject_wise_recording_level_youden"]
        assert 0.5 <= m["roc_auc"] <= 1.0
        assert 0.0 <= m["brier_score"] <= 0.5
        assert 0.0 <= m["ece"] <= 0.5
        assert len(card["limitations"]) >= 2

    def test_artifacts_load_and_predict_bounds(self):
        import joblib

        ens = joblib.load(os.path.join(MODELS_DIR, "ensemble.pkl"))
        with open(os.path.join(MODELS_DIR, "uci_feature_stats.json")) as f:
            stats = json.load(f)

        he_vec = np.array([[stats[c]["healthy_mean"] for c in UCI_FEATURES]])
        pd_vec = np.array([[stats[c]["pd_mean"] for c in UCI_FEATURES]])

        he_p = float(ens.predict_proba(he_vec)[0][1])
        pd_p = float(ens.predict_proba(pd_vec)[0][1])

        assert 0.0 <= he_p <= 1.0
        assert 0.0 <= pd_p <= 1.0
        assert pd_p > he_p, f"Expected PD mean prob ({pd_p:.3f}) > Healthy mean prob ({he_p:.3f})"


class TestFHIRInteroperability:
    def test_fhir_r4_bundle_structure(self):
        sample_result = {
            "id": "TEST1234",
            "prediction": "Healthy",
            "probability": 0.18,
            "confidence": 82.0,
            "risk_level": "Very Low",
            "quality_score": 88.5,
            "abstained": False,
            "features": {
                "jitter_local": 0.0041,
                "shimmer_local": 0.021,
                "hnr": 23.4,
                "pitch_mean": 172.0,
                "snr_db": 21.0,
            },
        }
        bundle = build_fhir_bundle(sample_result, patient_id="demo-001")
        assert bundle["resourceType"] == "Bundle"
        assert bundle["type"] == "collection"
        assert len(bundle["entry"]) >= 2

        report = bundle["entry"][0]["resource"]
        assert report["resourceType"] == "DiagnosticReport"
        assert report["status"] == "preliminary"
        assert report["subject"]["reference"] == "Patient/demo-001"
        assert len(report["result"]) == len(bundle["entry"]) - 1

        # Verify every Observation has valid valueQuantity
        for entry in bundle["entry"][1:]:
            obs = entry["resource"]
            assert obs["resourceType"] == "Observation"
            assert "valueQuantity" in obs
            assert isinstance(obs["valueQuantity"]["value"], (int, float))


class TestClinicalAssistant:
    def test_grounded_response_with_citations(self):
        res = answer_clinical_question("What do jitter and shimmer mean?")
        assert res["grounded"] is True
        assert len(res["citations"]) >= 1
        assert "jitter" in res["answer"].lower()

    def test_abstention_policy_explanation(self):
        res = answer_clinical_question("Why did I get an Inconclusive noise result?")
        assert "inconclusive" in res["answer"].lower()
        assert "abstention" in res["answer"].lower()

    def test_empty_question_handled_safely(self):
        res = answer_clinical_question("")
        assert res["grounded"] is True
        assert "not medical advice" in res["disclaimer"].lower()


class TestRound2ExpansionModules:
    def test_praat_and_cpp_fallback(self):
        from praat_fusion import compute_cpp_db, extract_praat_features, get_fusion_capabilities

        sr = 22050
        t = np.arange(sr * 2) / sr
        tone = 0.5 * np.sin(2 * np.pi * 160.0 * t) + 0.2 * np.sin(2 * np.pi * 320.0 * t)
        cpp = compute_cpp_db(tone, sr=sr)
        assert np.isfinite(cpp) and cpp > 0.0

        feats = extract_praat_features(tone, sr=sr)
        assert "cpp_db" in feats
        assert "engine" in feats

        caps = get_fusion_capabilities()
        assert caps["cpp_cepstral_available"] is True

    def test_sqlite_telemetry_and_feedback(self, tmp_path):
        from telemetry import get_monitoring_summary, log_screening, record_clinician_feedback

        db_file = str(tmp_path / "test_monitoring.db")
        log_screening(
            {"id": "A1", "probability": 0.85, "quality_score": 82.0, "snr_db": 18.0, "abstained": False, "risk_level": "Very High"},
            db_path=db_file,
        )
        log_screening(
            {"id": "A2", "probability": 0.52, "quality_score": 25.0, "snr_db": 4.0, "abstained": True, "risk_level": "Indeterminate"},
            db_path=db_file,
        )
        fb = record_clinician_feedback("A1", "PD", updrs_score=24.0, notes="Confirmed tremor", db_path=db_file)
        assert fb["status"] == "recorded"

        summary = get_monitoring_summary(db_path=db_file)
        assert summary["total_screenings"] == 2
        assert summary["abstained_count"] == 1
        assert summary["abstention_rate_pct"] == 50.0
        assert summary["total_clinician_reviews"] == 1
        assert summary["clinician_feedback_counts"]["PD"] == 1

    def test_external_validation_honest_report(self):
        from external_validation import get_external_validation_report

        report = get_external_validation_report()
        assert len(report["cohorts"]) == 2
        ids = {c["id"] for c in report["cohorts"]}
        assert "italian_pvs" in ids and "mdvr_kcl" in ids
        for c in report["cohorts"]:
            assert c["status"] in {"evaluated", "awaiting_dataset", "error"}
