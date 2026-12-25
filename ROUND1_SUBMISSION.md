# Hexa Hackathon 2026–27 | Round 1 Idea Submission

## Project Title
**PD Detect Pro (v4.0) — Clinical-Grade Voice Biomarker Screening Platform**  
*Zero-leakage, explainable, privacy-first Parkinson's Disease screening from a 5-second sustained vowel recording — built for rural clinics, caregivers, and neurologists.*

---

## 1. Problem Statement
Over **10 million people worldwide** live with Parkinson's Disease (PD), and early diagnosis is notoriously delayed by **3–5 years** because neurological specialists and MDS-UPDRS clinical assessments are scarce — especially in Tier-2/3 cities and rural Primary Health Centres (PHCs).

At the same time, **90% of PD projects/demos in the wild suffer from three fatal flaws**:
1. **Data leakage & fake accuracy:** Splitting multiple recordings of the same patient randomly across train/test inflates reported accuracy to 95–99%, collapsing in real-world screening.
2. **Unsafe false reassurance:** When microphone audio is noisy, standard apps still force a `"Healthy"` prediction instead of abstaining.
3. **Black-box output & zero interoperability:** No biomarker explainability (SHAP), no clinical citations, and no standards-compliant EHR export.

---

## 2. Proposed Solution
**PD Detect Pro** turns any smartphone or browser microphone into a **safe, explainable, clinical-grade PD screening decision-support tool**:

* **5-Second Voice Capture + Quality Gate:** Extracts 22 clinically standardized dysphonia biomarkers (Jitter, Shimmer, HNR/NHR, RPDE, DFA, spread1/2, D2, PPE) plus SNR/noise checks in memory (*zero raw audio stored*).
* **Anti-Leakage Calibrated Ensemble (v4.0):** Trained on the real **UCI Parkinson's dataset (195 recordings, 32 unique subjects: 24 PD, 8 Healthy)** using strict **subject-wise `StratifiedGroupKFold` (5 folds)** — zero patient overlap, zero pre-split augmentation, probability calibration metrics (**Brier Score & ECE**), and Youden's J optimal screening threshold.
* **Safety-First Abstention Policy:** Corrupted audio or borderline probabilities near the threshold **deliberately return `Inconclusive` (Abstain)** rather than risking a false `"Healthy"` label.
* **Explainable AI (SHAP TreeExplainer):** Every prediction returns top positive & negative biomarker drivers with plain-language clinical meaning.
* **HL7 FHIR R4 Bundle Export + Clinical PDF Report:** One-click standards-based JSON (`DiagnosticReport` + `Observation` resources) ready for EHR / ABDM-aligned workflows.
* **Evidence-Grounded Clinical Guidelines Assistant:** Citation-backed Q&A grounded in **NICE NG71**, **MDS-UPDRS**, **LSVT LOUD**, and **Little et al. (2007)**.

---

## 3. Why Our ML Rigor Stands Out (Real Numbers, Zero Hype)
We explicitly benchmarked **Naive Random Split (leaked)** vs. **Strict Subject-Wise `StratifiedGroupKFold` (honest clinical metric)** on the exact same UCI dataset:

| Validation Protocol | ROC-AUC | PR-AUC | Accuracy / BalAcc | Brier Score | Reality Check |
|---|---:|---:|---:|---:|---|
| Naive Random 5-Fold (common hackathon flaw) | **0.9613** | — | 91.28% Acc | 0.0687 | **Leaked!** Same patient in train & test |
| **Strict Subject-Wise 5-Fold — ExtraTrees** | **0.8012** | **0.9326** | 59.55% BalAcc | **0.1456** | **Honest, zero patient overlap** |
| **Strict Subject-Wise 5-Fold — Ensemble (thr=0.50)** | **0.7817** | — | 63.65% BalAcc | **0.1550** | **Honest, calibrated baseline** |
| **Subject-Wise Ensemble (Youden's J = 0.80)** | **0.7817** | — | Sens 65.3% / Spec 70.8% | **0.1550** | Balanced screening operating point |
| **Patient-Level Aggregated (N = 32 subjects)** | **0.7604** | — | **70.83% BalAcc** (Spec 87.5%) | — | Multi-recording averaging |

> **Transparency Wins:** Every metric above is live-served by our `GET /model-card` endpoint and automatically verified by `pytest` in GitHub Actions CI.

---

## 4. System Architecture
```
[Browser / Mobile Mic (5s 'aaah')]
        │  (in-memory only — zero raw audio stored)
        ▼
[FastAPI Backend v4.0]
   ├── Audio Quality & Noise Gate (SNR, duration, physiological bounds)
   ├── Clinical Feature Extractor (22 UCI-aligned acoustic biomarkers)
   ├── Calibrated Ensemble Pipeline (RF + ExtraTrees + GB + SVM + LR)
   ├── Safety Abstention Layer (Corrupted / Borderline -> Inconclusive)
   ├── Explainability Engine (SHAP TreeExplainer biomarker drivers)
   ├── Interoperability Layer (PDF Report + HL7 FHIR R4 Bundle JSON)
   └── Clinical Guidelines Assistant (NICE NG71 / MDS-UPDRS citations)
        │
        ▼
[React + Tailwind Dashboard]
   ├── Live Waveform & Quality Badge
   ├── Screening Result + Confidence Ring (Healthy / PD / Inconclusive)
   ├── SHAP Biomarker Driver Bars (↑ risk / ↓ risk)
   ├── Longitudinal History & Analytics Charts
   └── One-Click PDF & HL7 FHIR R4 Export
```

---

## 5. Tech Stack
* **ML & XAI:** Python, scikit-learn, SHAP (`TreeExplainer`), SciPy, NumPy, Pandas, Joblib (optional XGBoost)
* **Backend & API:** FastAPI, Pydantic v2, Uvicorn, ReportLab (PDF), HL7 FHIR R4 JSON Exporter
* **Frontend:** React 18, Vite, Tailwind CSS, Axios, Recharts
* **Quality & DevOps:** `pytest` automated anti-leakage & safety test suite, GitHub Actions CI, Docker, Render + Vercel

---

## 6. Impact & Round 2 Roadmap (Path to Higher Clinical Accuracy)
* **External Multi-Cohort Validation:** Benchmark cross-dataset generalization on **Italian Parkinson's Voice & Speech** and **MDVR-KCL** datasets.
* **Praat / Wav2Vec 2.0 Audio Fusion:** Fuse clinically exact Praat features (true Jitter, Shimmer, HNR, **Cepstral Peak Prominence**) with self-supervised speech embeddings (`Wav2Vec 2.0` / `HuBERT`) for robust phone-mic accuracy.
* **Multilingual & Rural PHC Readiness:** Offline-first PWA with Telugu / Hindi / English guided voice capture for ASHA workers and rural PHCs.
* **Longitudinal ON/OFF Medication Tracking:** Weekly voice biomarker trends to help neurologists track disease progression and therapy response.

---

## 7. Live Links
* **Live Web App:** https://pd-detect.vercel.app
* **API Docs:** https://pd-detect-api.onrender.com/docs
* **GitHub Repository:** https://github.com/sujan7989/pd-detect

---

## 8. Disclaimer
*PD Detect Pro is a research & educational clinical screening decision-support prototype. It is NOT a medical diagnosis and is NOT FDA/CE/CDSCO approved. Always consult a qualified neurologist for clinical evaluation (MDS-UPDRS).*
