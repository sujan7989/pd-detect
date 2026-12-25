"""
Evidence-Grounded Clinical Guidelines Assistant for PD Detect Pro
Provides deterministic, citation-backed responses grounded in established
neurology screening & voice-therapy guidelines (no hallucination, zero diagnosis).
"""

GUIDELINE_KB = [
    {
        "keywords": ["jitter", "shimmer", "hnr", "biomarker", "voice", "acoustic", "ppe", "rpde", "dfa"],
        "answer": (
            "Sustained vowel dysphonia biomarkers—elevated **jitter** (pitch perturbation), "
            "**shimmer** (amplitude perturbation), lowered **HNR** (harmonic-to-noise ratio), and "
            "nonlinear entropy (**RPDE, DFA, PPE**)—are associated with hypokinetic dysarthria in "
            "Parkinson's Disease. However, common colds, vocal fatigue, or microphone noise can also "
            "shift these values, which is why screening must pair voice analysis with clinical evaluation."
        ),
        "citations": [
            "Little MA et al. (2007), BioMedical Engineering OnLine — UCI Parkinson's Dataset",
            "Tsanas A et al. (2012), IEEE Trans. Biomed. Eng. — Nonlinear dysphonia measures",
        ],
    },
    {
        "keywords": ["inconclusive", "abstain", "noise", "quality", "snr", "re-record", "corrupted"],
        "answer": (
            "PD Detect Pro uses a **safety-first abstention policy**: when audio has low SNR, excessive "
            "background noise, clipping, or borderline probability near the screening threshold, the system "
            "deliberately returns **Inconclusive** rather than risking a false reassurance ('Healthy'). "
            "Move to a quiet room, hold the microphone ~15 cm away, and sustain a steady 'aaah' for 4–5 seconds."
        ),
        "citations": [
            "PD Detect Pro Clinical Safety Policy v4.0 (Zero False-Reassurance Gate)",
        ],
    },
    {
        "keywords": ["next", "doctor", "neurologist", "updrs", "diagnos", "test", "refer", "confirm"],
        "answer": (
            "Voice screening is **never a diagnosis**. If a screening flags elevated risk or persistent "
            "vocal/motor symptoms (tremor, bradykinesia, rigidity, softer speech), schedule a review with "
            "a **board-certified neurologist** for a standardized **MDS-UPDRS** clinical assessment. "
            "Bring a symptom diary and longitudinal voice trend report (or FHIR JSON export)."
        ),
        "citations": [
            "NICE Guideline NG71 — Parkinson's disease in adults: diagnosis and management",
            "MDS-UPDRS — Movement Disorder Society Unified Parkinson's Disease Rating Scale",
        ],
    },
    {
        "keywords": ["therapy", "exercise", "lsvt", "speech", "treatment", "help", "improve"],
        "answer": (
            "For confirmed PD-related voice changes, **LSVT LOUD** (intensive amplitude-focused speech "
            "therapy) has strong clinical evidence for improving vocal loudness and intelligibility. "
            "Regular **aerobic exercise** and routine follow-up with a speech-language pathologist (SLP) "
            "and neurologist are widely recommended under clinical guidelines."
        ),
        "citations": [
            "NICE Guideline NG71 — Speech and language therapy recommendations",
            "Ramig L et al. — LSVT LOUD randomized controlled trial evidence",
        ],
    },
    {
        "keywords": ["leakage", "accuracy", "auc", "validation", "brier", "calibration", "shap", "model"],
        "answer": (
            "PD Detect Pro v4.0 is validated with **strict subject-wise StratifiedGroupKFold (5 folds)** "
            "so no patient appears in both train and test sets—eliminating the data leakage common in naive "
            "random splits. Every prediction reports calibrated risk probability, **Brier/ECE calibration** "
            "in `/model-card`, and per-feature **SHAP explanations**."
        ),
        "citations": [
            "PD Detect Pro Model Card v4.0 (`/model-card` endpoint)",
        ],
    },
    {
        "keywords": ["privacy", "data", "store", "save", "fhir", "abdm", "hipaa", "security"],
        "answer": (
            "Raw voice recordings are processed **in memory only** and are never written to disk or "
            "retained on the server after feature extraction. Screening summaries can be exported as a "
            "**PDF report** or **HL7 FHIR R4 Bundle JSON** for standards-based interoperability."
        ),
        "citations": [
            "HL7 FHIR R4 Specification (Bundle / DiagnosticReport / Observation)",
        ],
    },
]

DEFAULT_RESPONSE = {
    "answer": (
        "I can explain your **voice biomarkers** (jitter, shimmer, HNR, RPDE/DFA/PPE), our "
        "**Inconclusive abstention policy**, **anti-leakage validation metrics**, **HL7 FHIR export**, "
        "and guideline-based **next steps** (MDS-UPDRS / NICE NG71). Remember: PD Detect Pro is a "
        "research screening tool, not a medical diagnosis."
    ),
    "citations": [
        "NICE Guideline NG71 — Parkinson's disease in adults",
        "Little MA et al. (2007), UCI Machine Learning Repository",
    ],
}


def answer_clinical_question(question: str) -> dict:
    q = (question or "").strip().lower()
    if not q:
        return {
            **DEFAULT_RESPONSE,
            "grounded": True,
            "disclaimer": "Educational & research information only — not medical advice or diagnosis.",
        }

    best_entry = None
    best_score = 0
    for entry in GUIDELINE_KB:
        score = sum(1 for kw in entry["keywords"] if kw in q)
        if score > best_score:
            best_score = score
            best_entry = entry

    chosen = best_entry if best_entry and best_score > 0 else DEFAULT_RESPONSE
    return {
        "answer": chosen["answer"],
        "citations": chosen["citations"],
        "grounded": True,
        "disclaimer": "Educational & research information only — not medical advice or diagnosis.",
    }
