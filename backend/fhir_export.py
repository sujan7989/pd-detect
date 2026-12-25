"""
HL7 FHIR R4 Bundle Exporter for PD Detect Pro
Generates an interoperable clinical screening Bundle (DiagnosticReport + Observations)
ready for EHR / ABDM-aligned integration workflows.
"""

import uuid
from datetime import datetime, timezone


# Representative clinical/acoustic biomarker metadata
BIOMARKER_META = {
    "jitter_local": ("Jitter (local)", "%", "Voice fundamental frequency perturbation"),
    "shimmer_local": ("Shimmer (local)", "%", "Voice amplitude perturbation"),
    "hnr": ("Harmonic-to-Noise Ratio (HNR)", "dB", "Glottal closure efficiency & breathiness"),
    "pitch_mean": ("Fundamental Frequency Mean (F0)", "Hz", "Mean vocal pitch"),
    "pitch_std": ("Fundamental Frequency Std (F0 SD)", "Hz", "Vocal pitch variability/stability"),
    "rpde": ("Recurrence Period Density Entropy (RPDE)", "ratio", "Nonlinear pitch period irregularity"),
    "dfa": ("Detrended Fluctuation Analysis (DFA)", "ratio", "Signal fractal scaling exponent"),
    "snr_db": ("Recording Signal-to-Noise Ratio", "dB", "Audio capture quality"),
}


def build_fhir_bundle(result: dict, patient_id: str | None = None) -> dict:
    """Build a standards-aligned HL7 FHIR R4 Collection Bundle from an analysis result."""
    analysis_id = result.get("id") or str(uuid.uuid4())[:8].upper()
    now_iso = datetime.now(timezone.utc).isoformat()
    patient_ref = f"Patient/{patient_id or 'anonymous-' + analysis_id.lower()}"
    report_id = f"report-{analysis_id.lower()}"

    features = result.get("features", {}) or {}
    observation_entries = []
    observation_refs = []

    # Primary screening probability observation
    risk_obs_id = f"obs-pd-risk-{analysis_id.lower()}"
    observation_refs.append({"reference": f"Observation/{risk_obs_id}"})
    observation_entries.append({
        "fullUrl": f"urn:uuid:{uuid.uuid4()}",
        "resource": {
            "resourceType": "Observation",
            "id": risk_obs_id,
            "status": "preliminary",
            "category": [{
                "coding": [{
                    "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                    "code": "survey",
                    "display": "Survey / Screening",
                }]
            }],
            "code": {
                "coding": [{
                    "system": "https://pd-detect.vercel.app/fhir/CodeSystem/voice-biomarkers",
                    "code": "pd-voice-screening-risk",
                    "display": "Parkinson's Voice Screening Calibrated Probability",
                }],
                "text": "PD Voice Screening Risk Probability",
            },
            "subject": {"reference": patient_ref},
            "effectiveDateTime": now_iso,
            "valueQuantity": {
                "value": round(float(result.get("probability", 0.0)) * 100.0, 2),
                "unit": "%",
                "system": "http://unitsofmeasure.org",
                "code": "%",
            },
            "interpretation": [{
                "text": result.get("risk_level", "Indeterminate"),
            }],
            "note": [{
                "text": (
                    "AI-assisted research screening output only. Not a clinical diagnosis. "
                    f"Abstained={bool(result.get('abstained', False))}."
                )
            }],
        },
    })

    # Individual acoustic biomarker observations
    for key, (display, unit, desc) in BIOMARKER_META.items():
        if key not in features:
            continue
        obs_id = f"obs-{key.replace('_', '-')}-{analysis_id.lower()}"
        observation_refs.append({"reference": f"Observation/{obs_id}"})
        observation_entries.append({
            "fullUrl": f"urn:uuid:{uuid.uuid4()}",
            "resource": {
                "resourceType": "Observation",
                "id": obs_id,
                "status": "final",
                "category": [{
                    "coding": [{
                        "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                        "code": "exam",
                        "display": "Exam",
                    }]
                }],
                "code": {
                    "coding": [{
                        "system": "https://pd-detect.vercel.app/fhir/CodeSystem/voice-biomarkers",
                        "code": key,
                        "display": display,
                    }],
                    "text": display,
                },
                "subject": {"reference": patient_ref},
                "effectiveDateTime": now_iso,
                "valueQuantity": {
                    "value": round(float(features[key]), 6),
                    "unit": unit,
                },
                "note": [{"text": desc}],
            },
        })

    # DiagnosticReport referencing all observations
    report_resource = {
        "resourceType": "DiagnosticReport",
        "id": report_id,
        "status": "preliminary",
        "category": [{
            "coding": [{
                "system": "http://terminology.hl7.org/CodeSystem/v2-0074",
                "code": "OTH",
                "display": "Other — AI Voice Biomarker Screening",
            }]
        }],
        "code": {
            "text": "PD Detect Pro — Voice Biomarker Screening Report (Research Use Only)",
        },
        "subject": {"reference": patient_ref},
        "effectiveDateTime": now_iso,
        "issued": now_iso,
        "result": observation_refs,
        "conclusion": (
            f"Screening outcome: {result.get('prediction', 'Unknown')} "
            f"(Risk: {result.get('risk_level', 'Indeterminate')}, "
            f"Confidence: {result.get('confidence', 0)}%, "
            f"Quality: {result.get('quality_score', 'N/A')}%). "
            "Requires confirmation by a qualified neurologist."
        ),
        "presentedForm": [{
            "contentType": "text/plain",
            "title": "Clinical Disclaimer",
            "data": "",
        }],
    }

    return {
        "resourceType": "Bundle",
        "id": f"bundle-{analysis_id.lower()}",
        "type": "collection",
        "timestamp": now_iso,
        "meta": {
            "profile": ["http://hl7.org/fhir/R4/StructureDefinition/Bundle"],
            "tag": [{
                "system": "https://pd-detect.vercel.app/fhir/tags",
                "code": "research-screening-only",
                "display": "Not a medical diagnosis",
            }],
        },
        "entry": [
            {"fullUrl": f"urn:uuid:{uuid.uuid4()}", "resource": report_resource},
            *observation_entries,
        ],
    }
