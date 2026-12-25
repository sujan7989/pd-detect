import React, { useEffect, useState } from "react";
import { ShieldCheck, AlertTriangle, BarChart3, CheckCircle2, Info, Database } from "lucide-react";
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, Cell } from "recharts";
import { getModelCard } from "../api/client.js";

// Verified baseline snapshot matching backend/models/model_card.json (used when API is offline)
const FALLBACK_CARD = {
  model_name: "PD Detect Pro Calibrated Ensemble",
  model_version: "4.0.0",
  dataset: {
    name: "UCI Parkinson's Disease Dataset (Little et al., 2007)",
    total_recordings: 195,
    unique_subjects: 32,
    pd_subjects: 24,
    healthy_subjects: 8,
    feature_count: 22,
  },
  validation_protocol: {
    method: "Strict Subject-Wise StratifiedGroupKFold (5 folds)",
    grouping_key: "subject_id (extracted from UCI recording name)",
    leakage_checks_passed: true,
    pre_split_augmentation: false,
  },
  screening_policy: {
    optimal_threshold_youden_j: 0.8,
    abstention_margin: 0.08,
    borderline_band: [0.72, 0.88],
    corrupted_audio_policy: "ABSTAIN (Inconclusive — never falsely labeled Healthy)",
  },
  metrics: {
    naive_random_cv_for_leakage_comparison: { roc_auc: 0.9613, accuracy: 0.9128, brier_score: 0.0687 },
    subject_wise_recording_level_default_05: { roc_auc: 0.7817, balanced_accuracy: 0.6365, brier_score: 0.155 },
    subject_wise_recording_level_youden: {
      roc_auc: 0.7817,
      sensitivity_recall: 0.6531,
      specificity: 0.7083,
      brier_score: 0.155,
      ece: 0.09,
    },
    patient_level_aggregated_n32: { roc_auc: 0.7604, balanced_accuracy: 0.7083, sensitivity_recall: 0.5417, specificity: 0.875 },
  },
  candidate_leaderboard: {
    ExtraTrees: { roc_auc: 0.8012, pr_auc: 0.9326, balanced_accuracy: 0.5955, sensitivity_recall: 0.8367, specificity: 0.3542, brier_score: 0.1456 },
    LogisticRegression: { roc_auc: 0.7691, pr_auc: 0.9149, balanced_accuracy: 0.6344, sensitivity_recall: 0.7687, specificity: 0.5, brier_score: 0.2052 },
    RandomForest: { roc_auc: 0.7657, pr_auc: 0.9188, balanced_accuracy: 0.6095, sensitivity_recall: 0.8231, specificity: 0.3958, brier_score: 0.1679 },
    HistGradientBoosting: { roc_auc: 0.7484, pr_auc: 0.894, balanced_accuracy: 0.6537, sensitivity_recall: 0.9116, specificity: 0.3958, brier_score: 0.1773 },
    GradientBoosting: { roc_auc: 0.732, pr_auc: 0.8766, balanced_accuracy: 0.6779, sensitivity_recall: 0.9184, specificity: 0.4375, brier_score: 0.1805 },
    SVM_RBF: { roc_auc: 0.7209, pr_auc: 0.8763, balanced_accuracy: 0.6125, sensitivity_recall: 0.8707, specificity: 0.3542, brier_score: 0.1858 },
  },
  limitations: [
    "Small cohort size (N=32 subjects; 24 PD, 8 Healthy) — external validation on Italian PVS & MDVR-KCL is planned.",
    "Consumer browser/phone microphones introduce acoustic domain shift vs. studio clinical recordings.",
    "Not FDA/CE/CDSCO approved. Must be interpreted by a qualified neurologist alongside MDS-UPDRS.",
  ],
};

export default function ModelCardPage() {
  const [card, setCard] = useState(FALLBACK_CARD);
  const [source, setSource] = useState("snapshot");

  useEffect(() => {
    getModelCard()
      .then((data) => {
        if (data && data.metrics) {
          setCard(data);
          setSource("live");
        }
      })
      .catch(() => setSource("snapshot"));
  }, []);

  const naive = card.metrics?.naive_random_cv_for_leakage_comparison || {};
  const subj = card.metrics?.subject_wise_recording_level_youden || {};
  const agg = card.metrics?.patient_level_aggregated_n32 || {};
  const et = card.candidate_leaderboard?.ExtraTrees || {};

  const comparisonData = [
    { name: "Naive Random (LEAKED)", auc: Number((naive.roc_auc || 0).toFixed(4)), fill: "#64748b" },
    { name: "Subject-Wise Ensemble", auc: Number((subj.roc_auc || 0).toFixed(4)), fill: "#10b981" },
    { name: "Subject-Wise ExtraTrees", auc: Number((et.roc_auc || 0.8012).toFixed(4)), fill: "#22d3ee" },
    { name: "Patient Aggregated (N=32)", auc: Number((agg.roc_auc || 0).toFixed(4)), fill: "#8b5cf6" },
  ];

  const leaderboardRows = Object.entries(card.candidate_leaderboard || {}).sort(
    (a, b) => (b[1].roc_auc || 0) - (a[1].roc_auc || 0)
  );

  return (
    <div style={{ maxWidth: 1180, margin: "0 auto", padding: "36px 24px 64px" }} className="space-y-6">
      <div className="glass-dark rounded-3xl p-6 sm:p-8 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <p className="label text-cyan-400 mb-2 flex items-center gap-2">
            <ShieldCheck className="w-3.5 h-3.5" /> Anti-Leakage Clinical Transparency · v{card.model_version}
          </p>
          <h1 className="text-3xl sm:text-4xl font-black font-display text-white">Model Card & Validation Audit</h1>
          <p className="text-sm text-white/55 mt-2 max-w-2xl">
            Honest subject-wise StratifiedGroupKFold benchmarks exposing how naive random splits inflate accuracy via patient leakage.
          </p>
        </div>
        <span className={`badge ${source === "live" ? "badge-healthy" : "badge-info"}`}>
          <span className={`w-1.5 h-1.5 rounded-full ${source === "live" ? "bg-emerald-500" : "bg-teal-400"}`} />
          {source === "live" ? "Live /model-card API" : "Verified Local Snapshot"}
        </span>
      </div>

      {/* Key metrics */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="glass-dark rounded-2xl p-5">
          <p className="text-[11px] uppercase tracking-wider text-white/40 font-bold">Naive Random (Leaked)</p>
          <p className="text-3xl font-black text-slate-400 mt-1">{(naive.roc_auc || 0).toFixed(4)}</p>
          <p className="text-xs text-white/40 mt-1">Inflated ROC-AUC (patient overlap)</p>
        </div>
        <div className="glass-dark rounded-2xl p-5 border border-emerald-500/25">
          <p className="text-[11px] uppercase tracking-wider text-emerald-400 font-bold">Subject-Wise Ensemble</p>
          <p className="text-3xl font-black text-emerald-400 mt-1">{(subj.roc_auc || 0).toFixed(4)}</p>
          <p className="text-xs text-white/40 mt-1">Zero patient overlap (5-fold SGKF)</p>
        </div>
        <div className="glass-dark rounded-2xl p-5 border border-cyan-500/25">
          <p className="text-[11px] uppercase tracking-wider text-cyan-400 font-bold">ExtraTrees PR-AUC</p>
          <p className="text-3xl font-black text-cyan-400 mt-1">{(et.pr_auc || 0).toFixed(4)}</p>
          <p className="text-xs text-white/40 mt-1">Brier {(et.brier_score || 0).toFixed(4)} (calibrated)</p>
        </div>
        <div className="glass-dark rounded-2xl p-5 border border-violet-500/25">
          <p className="text-[11px] uppercase tracking-wider text-violet-400 font-bold">Patient-Level (N=32)</p>
          <p className="text-3xl font-black text-violet-400 mt-1">{((agg.balanced_accuracy || 0) * 100).toFixed(1)}%</p>
          <p className="text-xs text-white/40 mt-1">Specificity {((agg.specificity || 0) * 100).toFixed(1)}%</p>
        </div>
      </div>

      {/* Bar chart comparison */}
      <div className="glass-dark rounded-3xl p-6 sm:p-8">
        <h2 className="text-lg font-bold text-white flex items-center gap-2 mb-5">
          <BarChart3 className="w-5 h-5 text-cyan-400" /> ROC-AUC Comparison: Leaked vs. Strict Subject-Wise
        </h2>
        <div style={{ width: "100%", height: 280 }}>
          <ResponsiveContainer>
            <BarChart data={comparisonData} margin={{ top: 10, right: 20, left: 0, bottom: 20 }}>
              <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
              <YAxis domain={[0.5, 1.0]} stroke="#94a3b8" fontSize={12} />
              <Tooltip contentStyle={{ background: "#0f172a", border: "1px solid rgba(255,255,255,0.1)", borderRadius: 12, color: "#fff" }} />
              <Bar dataKey="auc" radius={[10, 10, 0, 0]}>
                {comparisonData.map((entry, idx) => (
                  <Cell key={idx} fill={entry.fill} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Candidate leaderboard */}
      <div className="glass-dark rounded-3xl p-6 sm:p-8 overflow-x-auto">
        <h2 className="text-lg font-bold text-white flex items-center gap-2 mb-4">
          <Database className="w-5 h-5 text-violet-400" /> Candidate Model Leaderboard (Subject-Wise 5-Fold CV)
        </h2>
        <table className="w-full text-left text-sm">
          <thead>
            <tr className="border-b border-white/10 text-white/40 text-xs uppercase tracking-wider">
              <th className="py-3 pr-4">Model</th>
              <th className="py-3 px-3">ROC-AUC</th>
              <th className="py-3 px-3">PR-AUC</th>
              <th className="py-3 px-3">Bal. Acc</th>
              <th className="py-3 px-3">Sensitivity</th>
              <th className="py-3 px-3">Specificity</th>
              <th className="py-3 pl-3">Brier</th>
            </tr>
          </thead>
          <tbody>
            {leaderboardRows.map(([name, m]) => (
              <tr key={name} className="border-b border-white/5 text-white/80 hover:bg-white/5">
                <td className="py-3 pr-4 font-semibold text-white">{name}</td>
                <td className="py-3 px-3 font-mono text-cyan-300">{(m.roc_auc || 0).toFixed(4)}</td>
                <td className="py-3 px-3 font-mono">{(m.pr_auc || 0).toFixed(4)}</td>
                <td className="py-3 px-3 font-mono">{((m.balanced_accuracy || 0) * 100).toFixed(1)}%</td>
                <td className="py-3 px-3 font-mono">{((m.sensitivity_recall || 0) * 100).toFixed(1)}%</td>
                <td className="py-3 px-3 font-mono">{((m.specificity || 0) * 100).toFixed(1)}%</td>
                <td className="py-3 pl-3 font-mono text-emerald-300">{(m.brier_score || 0).toFixed(4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Policy + Limitations */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <div className="glass-dark rounded-3xl p-6 space-y-3">
          <h3 className="text-base font-bold text-white flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 text-emerald-400" /> Safety & Screening Policy
          </h3>
          <p className="text-xs text-white/65 leading-relaxed">
            Optimal Youden's J threshold: <strong className="text-white">{card.screening_policy?.optimal_threshold_youden_j}</strong><br />
            Borderline abstention band: <strong className="text-amber-400">{(card.screening_policy?.borderline_band || []).join(" – ")}</strong><br />
            Corrupted audio policy: <strong className="text-amber-400">{card.screening_policy?.corrupted_audio_policy}</strong>
          </p>
        </div>
        <div className="glass-dark rounded-3xl p-6 space-y-2.5">
          <h3 className="text-base font-bold text-white flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 text-amber-400" /> Known Limitations (Honest Disclosure)
          </h3>
          <ul className="space-y-1.5">
            {(card.limitations || []).map((item, i) => (
              <li key={i} className="text-xs text-white/65 flex items-start gap-2">
                <Info className="w-3.5 h-3.5 text-amber-400 flex-shrink-0 mt-0.5" />
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}
