import React, { useEffect, useState } from "react";
import QRCode from "qrcode";
import { QrCode, Printer } from "lucide-react";

/**
 * Generates a real ISO scannable QR code embedding the anonymous screening
 * triage summary (zero raw audio, zero PII) for pre-visit neurologist handoff.
 */
export default function ReferralQrCard({ result, triageTier }) {
  const [qrUrl, setQrUrl] = useState("");

  useEffect(() => {
    if (!result) return;
    const payload = JSON.stringify({
      system: "NeuroVoice AI v4.0",
      id: result.id,
      date: result.timestamp,
      outcome: result.prediction,
      risk_pct: result.risk_percent,
      risk_level: result.risk_level,
      abstained: Boolean(result.abstained),
      triage: triageTier,
      quality_pct: result.quality_score,
      note: "Research screening summary only — verify via MDS-UPDRS.",
    });
    QRCode.toDataURL(payload, {
      width: 148,
      margin: 1,
      color: { dark: "#0f172a", light: "#ffffff" },
    })
      .then(setQrUrl)
      .catch(() => setQrUrl(""));
  }, [result, triageTier]);

  if (!qrUrl) return null;

  return (
    <div className="mt-3 pt-3 border-t border-white/10 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
      <div className="flex items-center gap-3">
        <img
          src={qrUrl}
          alt="Scannable FHIR Triage Summary QR Code"
          width={84}
          height={84}
          className="rounded-xl bg-white p-1 flex-shrink-0"
        />
        <div>
          <p className="text-xs font-bold text-white flex items-center gap-1.5">
            <QrCode className="w-3.5 h-3.5 text-cyan-400" /> Scannable Clinical Referral QR
          </p>
          <p className="text-[11px] text-white/55 mt-0.5 max-w-sm">
            Contains anonymous triage ID, risk probability, quality score, and abstention status (zero raw audio stored) for quick clinic handoff.
          </p>
        </div>
      </div>
      <button
        onClick={() => window.print()}
        className="btn-secondary-glass px-3.5 py-2 text-xs flex items-center gap-1.5 flex-shrink-0"
      >
        <Printer className="w-3.5 h-3.5" /> Print Referral Sheet
      </button>
    </div>
  );
}
