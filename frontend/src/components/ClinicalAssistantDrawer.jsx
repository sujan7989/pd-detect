import React, { useState } from "react";
import { MessageSquareHeart, X, Send, BookOpen, ShieldAlert, Loader2 } from "lucide-react";
import { askClinicalAssistant } from "../api/client.js";

const QUICK_PROMPTS = [
  "What do jitter and shimmer mean?",
  "Why did I get an Inconclusive result?",
  "What should I ask my neurologist?",
  "How does LSVT LOUD speech therapy help?",
  "How do you prevent data leakage?",
];

export default function ClinicalAssistantDrawer({ buttonLabel = "Clinical Guide" }) {
  const [open, setOpen] = useState(false);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [messages, setMessages] = useState([
    {
      role: "assistant",
      text: "Ask me about voice biomarkers, our safety abstention policy, HL7 FHIR export, or NICE NG71 / MDS-UPDRS clinical next steps.",
      citations: ["NICE Guideline NG71", "MDS-UPDRS"],
    },
  ]);

  const sendQuestion = async (q) => {
    const trimmed = (q || "").trim();
    if (!trimmed) return;
    setMessages((prev) => [...prev, { role: "user", text: trimmed }]);
    setInput("");
    setLoading(true);
    try {
      const data = await askClinicalAssistant(trimmed);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: data.answer,
          citations: data.citations || [],
          disclaimer: data.disclaimer,
        },
      ]);
    } catch {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: "Clinical assistant API is currently offline. Start the backend server or retry once connected.",
          citations: [],
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <>
      <button
        onClick={() => setOpen(true)}
        style={{
          position: "fixed",
          bottom: 24,
          right: 24,
          zIndex: 60,
          display: "flex",
          alignItems: "center",
          gap: 8,
          padding: "12px 18px",
          borderRadius: 999,
          border: "1px solid rgba(34,211,238,0.4)",
          background: "linear-gradient(135deg, rgba(124,58,237,0.92), rgba(8,145,178,0.92))",
          color: "#fff",
          fontWeight: 700,
          fontSize: 13,
          cursor: "pointer",
          boxShadow: "0 10px 30px rgba(8,145,178,0.35)",
        }}
      >
        <MessageSquareHeart size={16} />
        {buttonLabel}
      </button>

      {open && (
        <div
          style={{
            position: "fixed",
            bottom: 84,
            right: 24,
            width: "min(400px, calc(100vw - 32px))",
            maxHeight: "70vh",
            zIndex: 70,
            borderRadius: 24,
            overflow: "hidden",
            background: "var(--bg-elevated)",
            backdropFilter: "blur(24px)",
            border: "1px solid var(--border-subtle)",
            boxShadow: "0 20px 60px rgba(0,0,0,0.28)",
            display: "flex",
            flexDirection: "column",
          }}
        >
          {/* Header */}
          <div style={{ padding: "14px 18px", borderBottom: "1px solid var(--border-subtle)", display: "flex", alignItems: "center", justifyContent: "space-between" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <BookOpen size={16} color="#0891b2" />
              <span style={{ color: "var(--text-primary)", fontWeight: 700, fontSize: 14 }}>Evidence-Grounded Clinical Guide</span>
            </div>
            <button onClick={() => setOpen(false)} style={{ background: "transparent", border: "none", color: "var(--text-muted)", cursor: "pointer" }}>
              <X size={18} />
            </button>
          </div>

          {/* Messages */}
          <div style={{ flex: 1, overflowY: "auto", padding: 14 }} className="space-y-3">
            {messages.map((m, i) => (
              <div
                key={i}
                style={{
                  padding: "10px 13px",
                  borderRadius: 14,
                  fontSize: 12.5,
                  lineHeight: 1.5,
                  background: m.role === "user" ? "rgba(124,58,237,0.18)" : "var(--bg-subtle)",
                  color: "var(--text-primary)",
                  marginLeft: m.role === "user" ? 32 : 0,
                  marginRight: m.role === "user" ? 0 : 12,
                }}
              >
                <p>{m.text.replace(/\*\*/g, "")}</p>
                {m.citations && m.citations.length > 0 && (
                  <div style={{ marginTop: 8, display: "flex", flexWrap: "wrap", gap: 4 }}>
                    {m.citations.map((c, idx) => (
                      <span
                        key={idx}
                        style={{
                          fontSize: 10,
                          padding: "2px 7px",
                          borderRadius: 999,
                          background: "rgba(34,211,238,0.12)",
                          border: "1px solid rgba(34,211,238,0.3)",
                          color: "#67e8f9",
                        }}
                      >
                        {c}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            ))}
            {loading && (
              <div style={{ display: "flex", alignItems: "center", gap: 6, color: "#94a3b8", fontSize: 12 }}>
                <Loader2 size={14} className="animate-spin" /> Consulting clinical guidelines…
              </div>
            )}
          </div>

          {/* Quick prompts */}
          <div style={{ padding: "8px 14px", borderTop: "1px solid rgba(255,255,255,0.06)", display: "flex", gap: 6, overflowX: "auto" }}>
            {QUICK_PROMPTS.map((qp) => (
              <button
                key={qp}
                onClick={() => sendQuestion(qp)}
                style={{
                  whiteSpace: "nowrap",
                  fontSize: 11,
                  padding: "4px 10px",
                  borderRadius: 999,
                  background: "var(--bg-subtle)",
                  border: "1px solid var(--border-subtle)",
                  color: "var(--text-secondary)",
                  cursor: "pointer",
                }}
              >
                {qp}
              </button>
            ))}
          </div>

          {/* Input */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              sendQuestion(input);
            }}
            style={{ padding: 12, borderTop: "1px solid var(--border-subtle)", display: "flex", gap: 8 }}
          >
            <input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask about biomarkers, FHIR, next steps…"
              style={{
                flex: 1,
                borderRadius: 12,
                padding: "8px 12px",
                background: "var(--bg-subtle)",
                border: "1px solid var(--border-subtle)",
                color: "var(--text-primary)",
                fontSize: 12.5,
                outline: "none",
              }}
            />
            <button
              type="submit"
              disabled={loading}
              style={{
                borderRadius: 12,
                padding: "8px 12px",
                background: "rgba(34,211,238,0.2)",
                border: "1px solid rgba(34,211,238,0.4)",
                color: "#67e8f9",
                cursor: "pointer",
              }}
            >
              <Send size={15} />
            </button>
          </form>

          <div style={{ padding: "6px 14px 10px", display: "flex", alignItems: "center", gap: 6, fontSize: 10, color: "#fbbf24" }}>
            <ShieldAlert size={12} /> Educational guidance only — not a medical diagnosis.
          </div>
        </div>
      )}
    </>
  );
}
