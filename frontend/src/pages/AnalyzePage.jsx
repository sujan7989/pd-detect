import React, { useState } from "react";
import { ShieldCheck, Lock, FileCode2, Activity, WifiOff, ArrowRight } from "lucide-react";
import { Link } from "react-router-dom";
import AudioRecorder from "../components/AudioRecorder.jsx";
import ResultPanel from "../components/ResultPanel.jsx";

// Verified anti-leakage metrics matching backend/models/model_card.json (zero hype/leakage)
const STATS = [
  { value: "0.8012", label: "ExtraTrees ROC-AUC (SGKF)", color: "text-cyan-400" },
  { value: "0.9326", label: "ExtraTrees PR-AUC", color: "text-violet-400" },
  { value: "0%", label: "Patient Overlap (CV)", color: "text-emerald-400" },
  { value: "22", label: "Clinical Voice Biomarkers", color: "text-amber-400" },
];

const TRUST_PILLS = [
  { icon: ShieldCheck, text: "Safety Abstention (Inconclusive)" },
  { icon: Lock, text: "Zero Raw Audio Stored" },
  { icon: Activity, text: "SHAP Biomarker Explainability" },
  { icon: FileCode2, text: "HL7 FHIR R4 + PDF Export" },
];

export default function AnalyzePage({ apiStatus }) {
  const [result, setResult] = useState(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);

  const handleComplete = (data) => {
    setResult(data);
    setIsAnalyzing(false);
    setTimeout(() => document.getElementById("results")?.scrollIntoView({ behavior: "smooth" }), 120);
  };

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 py-10 sm:py-12">
      {/* ── Hero ── */}
      {!result && (
        <section className="text-center mb-12 animate-fade-up">
          <Link
            to="/model-card"
            className="inline-flex items-center gap-2 glass px-4 py-2 rounded-full text-xs font-bold uppercase tracking-widest text-cyan-300 mb-6 border border-cyan-500/25 hover:border-cyan-400/50 transition-colors"
          >
            <ShieldCheck className="w-3.5 h-3.5" />
            Anti-Leakage Verified · View Model Card
            <ArrowRight className="w-3.5 h-3.5" />
          </Link>

          <h1 className="text-4xl sm:text-6xl lg:text-7xl font-black font-display leading-[1.06] tracking-tight mb-5">
            <span className="text-white">Early Parkinson&apos;s </span>
            <span className="text-gradient-violet">Screening</span>
            <br />
            <span className="text-white">From </span>
            <span className="text-gradient-emerald">5 Seconds of Voice</span>
          </h1>

          <p className="text-base sm:text-lg text-white/55 max-w-2xl mx-auto leading-relaxed mb-9">
            A calibrated, privacy-first voice biomarker platform validated with strict subject-wise
            cross-validation — delivering explainable SHAP drivers, safety abstention on noisy audio,
            and HL7 FHIR R4 clinical summaries.
          </p>

          {/* Honest verified metrics strip */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 max-w-3xl mx-auto mb-8">
            {STATS.map(({ value, label, color }, idx) => (
              <div
                key={label}
                className="glass-dark rounded-2xl p-4 text-center card-lift animate-fade-up"
                style={{ animationDelay: `${idx * 60}ms` }}
              >
                <p className={`text-2xl sm:text-3xl font-black font-display ${color}`}>{value}</p>
                <p className="text-[11px] text-white/45 font-medium mt-1">{label}</p>
              </div>
            ))}
          </div>

          {/* Clinical trust strip */}
          <div className="flex flex-wrap justify-center gap-2">
            {TRUST_PILLS.map(({ icon: Icon, text }) => (
              <span
                key={text}
                className="glass px-3.5 py-1.5 rounded-full text-xs text-white/70 font-medium inline-flex items-center gap-1.5"
                style={{ border: "1px solid rgba(255,255,255,0.09)" }}
              >
                <Icon className="w-3.5 h-3.5 text-cyan-400" />
                {text}
              </span>
            ))}
          </div>
        </section>
      )}

      {/* ── Offline warning ── */}
      {apiStatus === "offline" && (
        <div className="max-w-2xl mx-auto mb-6 animate-fade-up">
          <div
            className="glass rounded-2xl p-4 flex items-start gap-3"
            style={{ borderColor: "rgba(244,63,94,0.35)" }}
          >
            <WifiOff className="w-5 h-5 text-rose-400 flex-shrink-0 mt-0.5" />
            <div>
              <p className="font-bold text-rose-300 text-sm">Backend API is offline</p>
              <p className="text-rose-400/80 text-xs mt-1">
                Start locally:{" "}
                <code className="bg-white/5 px-2 py-0.5 rounded font-mono">
                  cd backend && uvicorn main:app --reload --port 8000
                </code>
              </p>
            </div>
          </div>
        </div>
      )}

      {/* ── Recorder ── */}
      {!result && (
        <div className="animate-fade-up delay-200">
          <AudioRecorder
            onComplete={handleComplete}
            onStart={() => setIsAnalyzing(true)}
            isAnalyzing={isAnalyzing}
          />
        </div>
      )}

      {/* ── Results ── */}
      {result && (
        <div id="results" className="animate-fade-up">
          <div className="flex flex-wrap items-center justify-between gap-3 mb-8">
            <div>
              <p className="label mb-1">Screening Complete</p>
              <h2 className="text-2xl font-black font-display text-white">Voice Biomarker Report</h2>
            </div>
            <button
              onClick={() => {
                setResult(null);
                window.scrollTo({ top: 0, behavior: "smooth" });
              }}
              className="btn-secondary-glass flex items-center gap-2 text-sm font-semibold px-4 py-2.5"
            >
              ← New Screening
            </button>
          </div>
          <ResultPanel result={result} />
        </div>
      )}
    </div>
  );
}
