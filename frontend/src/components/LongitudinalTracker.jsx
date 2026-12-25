import React, { useState, useEffect } from "react";
import { Plus, Trash2, TrendingUp, Pill } from "lucide-react";
import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid } from "recharts";

const STORAGE_KEY = "neurovoice_on_off_tracker_v1";
const MED_STATES = ["ON", "OFF", "Pre-Dose", "Unmedicated"];
const STATE_COLORS = {
  ON: "#10b981",
  OFF: "#f43f5e",
  "Pre-Dose": "#f59e0b",
  Unmedicated: "#22d3ee",
};

export default function LongitudinalTracker() {
  const [entries, setEntries] = useState([]);
  const [riskPct, setRiskPct] = useState("42");
  const [medState, setMedState] = useState("ON");
  const [notes, setNotes] = useState("");

  useEffect(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
      setEntries(Array.isArray(saved) ? saved : []);
    } catch {
      setEntries([]);
    }
  }, []);

  const persist = (next) => {
    setEntries(next);
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    } catch {}
  };

  const addEntry = (e) => {
    e.preventDefault();
    const val = Math.max(0, Math.min(100, Number(riskPct) || 0));
    const entry = {
      id: Date.now().toString(36).toUpperCase(),
      date: new Date().toLocaleDateString("en-IN", { day: "2-digit", month: "short" }),
      riskPct: val,
      medState,
      notes: notes.trim(),
    };
    persist([...entries, entry].slice(-30));
    setNotes("");
  };

  const removeEntry = (id) => persist(entries.filter((x) => x.id !== id));

  return (
    <div className="glass-dark rounded-3xl p-6 sm:p-8 space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <p className="label text-cyan-400 mb-1 flex items-center gap-1.5">
            <Pill className="w-3.5 h-3.5" /> Longitudinal Voice-Drift & Medication ON/OFF Tracker
          </p>
          <h3 className="text-xl font-black font-display text-white">Weekly Biomarker Trend</h3>
          <p className="text-xs text-white/50 mt-1">
            Track screening risk alongside levodopa ON/OFF state to share objective shifts with your neurologist. Saved locally in your browser.
          </p>
        </div>
        <span className="badge badge-info flex-shrink-0">{entries.length} entries</span>
      </div>

      <form onSubmit={addEntry} className="grid grid-cols-1 sm:grid-cols-4 gap-3">
        <input
          type="number"
          min="0"
          max="100"
          step="0.1"
          value={riskPct}
          onChange={(e) => setRiskPct(e.target.value)}
          placeholder="Risk %"
          className="input-glass"
          aria-label="Screening Risk Percent"
        />
        <select
          value={medState}
          onChange={(e) => setMedState(e.target.value)}
          className="input-glass"
          aria-label="Medication State"
          style={{ background: "rgba(15,23,42,0.9)" }}
        >
          {MED_STATES.map((s) => (
            <option key={s} value={s}>{s} Medication State</option>
          ))}
        </select>
        <input
          type="text"
          value={notes}
          onChange={(e) => setNotes(e.target.value)}
          placeholder="Optional note (e.g. tremor, morning dose)"
          className="input-glass"
        />
        <button
          type="submit"
          className="btn-primary-glow rounded-xl px-4 py-3 text-sm flex items-center justify-center gap-1.5"
        >
          <Plus className="w-4 h-4" /> Log Reading
        </button>
      </form>

      {entries.length > 0 ? (
        <>
          <div style={{ width: "100%", height: 240 }}>
            <ResponsiveContainer>
              <LineChart data={entries} margin={{ top: 10, right: 16, left: -12, bottom: 5 }}>
                <CartesianGrid stroke="rgba(255,255,255,0.06)" strokeDasharray="3 3" />
                <XAxis dataKey="date" stroke="#94a3b8" fontSize={12} />
                <YAxis domain={[0, 100]} stroke="#94a3b8" fontSize={12} />
                <Tooltip
                  contentStyle={{
                    background: "#0f172a",
                    border: "1px solid rgba(255,255,255,0.12)",
                    borderRadius: 12,
                    color: "#fff",
                  }}
                />
                <Line type="monotone" dataKey="riskPct" stroke="#22d3ee" strokeWidth={2.5} dot={{ r: 4 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>

          <div className="space-y-2 max-h-52 overflow-y-auto pr-1">
            {[...entries].reverse().map((e) => (
              <div key={e.id} className="glass rounded-xl px-4 py-2.5 flex items-center justify-between gap-3 text-xs">
                <div className="flex items-center gap-3">
                  <span className="font-mono text-white/50">{e.date}</span>
                  <span
                    className="px-2 py-0.5 rounded-full font-bold"
                    style={{
                      background: `${STATE_COLORS[e.medState] || "#22d3ee"}22`,
                      color: STATE_COLORS[e.medState] || "#22d3ee",
                    }}
                  >
                    {e.medState}
                  </span>
                  <span className="text-white font-bold">{e.riskPct}% risk</span>
                  {e.notes && <span className="text-white/50 hidden sm:inline">{e.notes}</span>}
                </div>
                <button
                  onClick={() => removeEntry(e.id)}
                  className="text-white/30 hover:text-rose-400 transition-colors"
                  aria-label="Delete entry"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
            ))}
          </div>
        </>
      ) : (
        <div className="text-center py-8 text-xs text-white/40 flex flex-col items-center gap-2">
          <TrendingUp className="w-6 h-6 text-white/25" />
          Log your first screening reading above to plot weekly voice-drift & ON/OFF medication trends.
        </div>
      )}
    </div>
  );
}
