import React, { useState, useEffect, Suspense, lazy } from "react";
import { Routes, Route, NavLink, useLocation } from "react-router-dom";
import {
  Brain, Activity, History, BookOpen, BarChart2, ShieldCheck,
  Menu, X, AlertTriangle, WifiOff, Loader2, Sun, Moon, Globe,
} from "lucide-react";
import AnalyzePage   from "./pages/AnalyzePage.jsx";
import ParticleField from "./components/ParticleField.jsx";
import ClinicalAssistantDrawer from "./components/ClinicalAssistantDrawer.jsx";
import ErrorBoundary from "./components/ErrorBoundary.jsx";
import { TRANSLATIONS } from "./i18n/translations.js";
import { checkHealth } from "./api/client.js";

const HistoryPage   = lazy(() => import("./pages/HistoryPage.jsx"));
const DashboardPage = lazy(() => import("./pages/DashboardPage.jsx"));
const ModelCardPage = lazy(() => import("./pages/ModelCardPage.jsx"));
const AboutPage     = lazy(() => import("./pages/AboutPage.jsx"));

const PageLoader = () => (
  <div style={{ display: "flex", alignItems: "center", justifyContent: "center", minHeight: 320, gap: 10, color: "rgba(255,255,255,0.55)", fontSize: 13 }}>
    <Loader2 size={18} className="animate-spin" color="#22d3ee" />
    Loading view…
  </div>
);

const getNav = (t) => [
  { to: "/",           label: t.nav.analyze,   icon: Activity,    end: true },
  { to: "/dashboard",  label: t.nav.dashboard, icon: BarChart2              },
  { to: "/history",    label: t.nav.history,   icon: History                },
  { to: "/model-card", label: t.nav.modelCard, icon: ShieldCheck            },
  { to: "/about",      label: t.nav.about,     icon: BookOpen               },
];

export default function App() {
  const [apiStatus,   setApiStatus]   = useState("checking");
  const [mobileOpen,  setMobileOpen]  = useState(false);
  const [scrolled,    setScrolled]    = useState(false);
  const [darkMode,    setDarkMode]    = useState(true);
  const [lang,        setLang]        = useState("en");
  const location = useLocation();
  const t = TRANSLATIONS[lang] || TRANSLATIONS.en;
  const NAV = getNav(t);

  useEffect(() => { setMobileOpen(false); }, [location]);

  useEffect(() => {
    const fn = () => setScrolled(window.scrollY > 20);
    window.addEventListener("scroll", fn);
    return () => window.removeEventListener("scroll", fn);
  }, []);

  // Apply theme to body
  useEffect(() => {
    if (darkMode) {
      document.body.style.background = "";
      document.body.style.color = "";
      document.documentElement.classList.remove("light-mode");
    } else {
      document.body.style.background = "#f1f5f9";
      document.body.style.color = "#0f172a";
      document.documentElement.classList.add("light-mode");
    }
  }, [darkMode]);

  useEffect(() => {
    const ping = async () => {
      try { await checkHealth(); setApiStatus("online"); }
      catch { setApiStatus("offline"); }
    };
    ping();
    const id = setInterval(ping, 20000);
    return () => clearInterval(id);
  }, []);

  return (
    <div style={{ minHeight: "100vh", display: "flex", flexDirection: "column", position: "relative", overflow: "hidden" }}>

      {/* Particle background */}
      <ParticleField />

      {/* Ambient glow layers (zero-blur radial gradients = 60 FPS, zero GPU lag) */}
      <div aria-hidden="true" style={{ position: "fixed", inset: 0, pointerEvents: "none", zIndex: 0, overflow: "hidden" }}>
        <div style={{ position: "absolute", width: 900, height: 900, background: "radial-gradient(circle, rgba(139,92,246,0.12) 0%, transparent 65%)", top: "-25%", left: "-18%" }} />
        <div style={{ position: "absolute", width: 820, height: 820, background: "radial-gradient(circle, rgba(6,182,212,0.10) 0%, transparent 65%)", top: "18%", right: "-20%" }} />
        <div style={{ position: "absolute", width: 680, height: 680, background: "radial-gradient(circle, rgba(16,185,129,0.07) 0%, transparent 65%)", bottom: "-15%", left: "28%" }} />
        {/* Subtle grid */}
        <div style={{ position: "absolute", inset: 0, opacity: 0.025, backgroundImage: "linear-gradient(rgba(255,255,255,0.4) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,0.4) 1px, transparent 1px)", backgroundSize: "64px 64px" }} />
      </div>

      {/* ── Navbar ── */}
      <header
        style={{
          position: "sticky",
          top: 0,
          zIndex: 50,
          transition: "all 0.3s",
          background: scrolled
            ? darkMode ? "rgba(3,7,18,0.88)" : "rgba(255,255,255,0.92)"
            : darkMode ? "transparent" : "rgba(255,255,255,0.65)",
          backdropFilter: scrolled ? "blur(20px)" : "blur(10px)",
          borderBottom: scrolled
            ? darkMode ? "1px solid rgba(255,255,255,0.08)" : "1px solid rgba(15,23,42,0.10)"
            : "1px solid transparent",
        }}
      >
        <div style={{ maxWidth: 1280, margin: "0 auto", padding: "0 24px", height: 64, display: "flex", alignItems: "center", justifyContent: "space-between", gap: 16 }}>

          {/* Logo */}
          <NavLink to="/" style={{ display: "flex", alignItems: "center", gap: 12, textDecoration: "none", flexShrink: 0 }}>
            <div style={{ position: "relative", width: 40, height: 40 }}>
              <div style={{ position: "absolute", inset: 0, borderRadius: 12, background: "linear-gradient(135deg, #7c3aed, #0891b2)", opacity: 0.75, filter: "blur(6px)" }} />
              <div style={{ position: "relative", width: 40, height: 40, borderRadius: 12, background: "linear-gradient(135deg, #7c3aed, #0891b2)", display: "flex", alignItems: "center", justifyContent: "center" }}>
                <Brain size={20} color="#fff" />
              </div>
            </div>
            <div className="hidden sm:block">
              <p style={{ fontSize: 15, fontWeight: 800, background: "linear-gradient(135deg, #a78bfa, #22d3ee)", WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent", lineHeight: 1 }}>{t.brand}</p>
              <p style={{ fontSize: 10, color: "rgba(255,255,255,0.3)", marginTop: 2, fontWeight: 500, letterSpacing: "0.05em" }}>{t.tagline}</p>
            </div>
          </NavLink>

          {/* Desktop nav */}
          <nav
            className="hidden md:flex"
            style={{
              alignItems: "center",
              padding: 4,
              background: darkMode ? "rgba(255,255,255,0.05)" : "rgba(15,23,42,0.05)",
              backdropFilter: "blur(12px)",
              border: darkMode ? "1px solid rgba(255,255,255,0.09)" : "1px solid rgba(15,23,42,0.10)",
              borderRadius: 18,
              gap: 2,
            }}
          >
            {NAV.map(({ to, label, icon: Icon, end }) => (
              <NavLink
                key={to}
                to={to}
                end={end}
                style={({ isActive }) => ({
                  display: "flex",
                  alignItems: "center",
                  gap: 6,
                  padding: "8px 14px",
                  borderRadius: 12,
                  fontSize: 13,
                  fontWeight: 600,
                  textDecoration: "none",
                  transition: "all 0.2s",
                  background: isActive ? "linear-gradient(135deg, #7c3aed, #0891b2)" : "transparent",
                  color: isActive ? "#fff" : darkMode ? "rgba(255,255,255,0.6)" : "#334155",
                  boxShadow: isActive ? "0 2px 12px rgba(139,92,246,0.28)" : "none",
                })}
                onMouseEnter={(e) => {
                  if (!e.currentTarget.style.background.includes("gradient")) {
                    e.currentTarget.style.background = darkMode ? "rgba(255,255,255,0.08)" : "rgba(15,23,42,0.07)";
                    e.currentTarget.style.color = darkMode ? "#fff" : "#0f172a";
                  }
                }}
                onMouseLeave={(e) => {
                  const isAct = e.currentTarget.getAttribute("aria-current") === "page";
                  if (!isAct) {
                    e.currentTarget.style.background = "transparent";
                    e.currentTarget.style.color = darkMode ? "rgba(255,255,255,0.6)" : "#334155";
                  }
                }}
              >
                <Icon size={14} />
                {label}
              </NavLink>
            ))}
          </nav>

          {/* Right side */}
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            {/* Multilingual EN / TE / HI toggle */}
            <div
              title="Switch language (English / Telugu / Hindi)"
              style={{
                display: "flex",
                alignItems: "center",
                gap: 2,
                padding: 3,
                borderRadius: 10,
                background: darkMode ? "rgba(255,255,255,0.06)" : "rgba(15,23,42,0.06)",
                border: darkMode ? "1px solid rgba(255,255,255,0.12)" : "1px solid rgba(15,23,42,0.12)",
              }}
            >
              <Globe size={13} color={darkMode ? "rgba(255,255,255,0.6)" : "#475569"} style={{ margin: "0 4px" }} />
              {["en", "te", "hi"].map((code) => (
                <button
                  key={code}
                  onClick={() => setLang(code)}
                  style={{
                    border: "none",
                    borderRadius: 7,
                    padding: "3px 7px",
                    fontSize: 11,
                    fontWeight: 700,
                    cursor: "pointer",
                    background: lang === code ? (darkMode ? "rgba(34,211,238,0.25)" : "#0891b2") : "transparent",
                    color: lang === code ? (darkMode ? "#67e8f9" : "#ffffff") : (darkMode ? "rgba(255,255,255,0.6)" : "#334155"),
                  }}
                >
                  {TRANSLATIONS[code].label}
                </button>
              ))}
            </div>
            {/* Dark/Light toggle */}
            <button
              onClick={() => setDarkMode(!darkMode)}
              title={darkMode ? "Switch to Light Mode" : "Switch to Dark Mode"}
              style={{
                background: darkMode ? "rgba(255,255,255,0.07)" : "#ffffff",
                border: darkMode ? "1px solid rgba(255,255,255,0.12)" : "1px solid rgba(15,23,42,0.14)",
                borderRadius: 10, padding: "6px 10px", cursor: "pointer",
                color: darkMode ? "rgba(255,255,255,0.8)" : "#0f172a",
                display: "flex", alignItems: "center",
                gap: 5, fontSize: 12, fontWeight: 600, transition: "all 0.2s",
              }}
            >
              {darkMode ? <Sun size={14} /> : <Moon size={14} />}
              <span className="hidden sm:inline">{darkMode ? "Light" : "Dark"}</span>
            </button>
            {/* API status badge */}
            <div
              className="hidden sm:flex"
              style={{
                alignItems: "center", gap: 6, padding: "6px 12px",
                background: darkMode ? "rgba(255,255,255,0.05)" : "#ffffff",
                border: darkMode ? "1px solid rgba(255,255,255,0.09)" : "1px solid rgba(15,23,42,0.12)",
                borderRadius: 12, fontSize: 12, fontWeight: 600,
              }}
            >
              {apiStatus === "checking" && <><Loader2 size={12} color="#fbbf24" className="animate-spin" /><span style={{ color: "#fbbf24" }}>Connecting</span></>}
              {apiStatus === "online"   && <><div style={{ width: 7, height: 7, borderRadius: "50%", background: "#10b981", boxShadow: "0 0 6px #10b981" }} /><span style={{ color: "#10b981" }}>API Online</span></>}
              {apiStatus === "offline"  && <><WifiOff size={12} color="#f43f5e" /><span style={{ color: "#f43f5e" }}>API Offline</span></>}
            </div>

            {/* Mobile menu button */}
            <button
              onClick={() => setMobileOpen(!mobileOpen)}
              className="md:hidden"
              style={{ background: "rgba(255,255,255,0.06)", border: "1px solid rgba(255,255,255,0.09)", borderRadius: 10, padding: 8, cursor: "pointer", color: "rgba(255,255,255,0.6)", display: "flex", alignItems: "center", justifyContent: "center" }}
            >
              {mobileOpen ? <X size={20} /> : <Menu size={20} />}
            </button>
          </div>
        </div>

        {/* Mobile nav drawer */}
        {mobileOpen && (
          <div
            className="md:hidden animate-fade-up"
            style={{ borderTop: "1px solid rgba(255,255,255,0.07)", background: "rgba(3,7,18,0.97)", backdropFilter: "blur(24px)", padding: "12px 16px", display: "flex", flexDirection: "column", gap: 4 }}
          >
            {NAV.map(({ to, label, icon: Icon, end }) => (
              <NavLink
                key={to}
                to={to}
                end={end}
                style={({ isActive }) => ({
                  display: "flex",
                  alignItems: "center",
                  gap: 12,
                  padding: "12px 16px",
                  borderRadius: 14,
                  fontSize: 14,
                  fontWeight: 600,
                  textDecoration: "none",
                  transition: "all 0.2s",
                  background: isActive ? "linear-gradient(135deg, rgba(124,58,237,0.25), rgba(8,145,178,0.25))" : "transparent",
                  border: isActive ? "1px solid rgba(139,92,246,0.3)" : "1px solid transparent",
                  color: isActive ? "#c4b5fd" : "rgba(255,255,255,0.45)",
                })}
              >
                <Icon size={16} />
                {label}
              </NavLink>
            ))}
          </div>
        )}
      </header>

      {/* ── Disclaimer banner ── */}
      <div style={{ position: "relative", zIndex: 10, borderBottom: "1px solid rgba(251,191,36,0.15)", background: "rgba(251,191,36,0.05)", padding: "8px 24px" }}>
        <div style={{ maxWidth: 1280, margin: "0 auto", display: "flex", alignItems: "center", gap: 8 }}>
          <AlertTriangle size={13} color="rgba(251,191,36,0.8)" style={{ flexShrink: 0 }} />
          <span style={{ fontSize: 12, color: "rgba(251,191,36,0.7)" }}>
            <strong style={{ color: "rgba(251,191,36,0.9)", fontWeight: 700 }}>{t.disclaimerTitle}</strong>{" "}
            {t.disclaimerBody}
          </span>
        </div>
      </div>

      {/* ── Main content ── */}
      <main style={{ flex: 1, position: "relative", zIndex: 10 }}>
        <ErrorBoundary>
          <Suspense fallback={<PageLoader />}>
            <div key={location.pathname} className="page-transition">
              <Routes location={location}>
                <Route path="/"           element={<AnalyzePage   apiStatus={apiStatus} />} />
                <Route path="/dashboard"  element={<DashboardPage />} />
                <Route path="/history"    element={<HistoryPage   />} />
                <Route path="/model-card" element={<ModelCardPage />} />
                <Route path="/about"      element={<AboutPage     />} />
              </Routes>
            </div>
          </Suspense>
        </ErrorBoundary>
      </main>

      <ClinicalAssistantDrawer buttonLabel={t.assistantBtn} />

      {/* ── Footer ── */}
      <footer
        style={{
          position: "relative",
          zIndex: 10,
          borderTop: darkMode ? "1px solid rgba(255,255,255,0.07)" : "1px solid rgba(15,23,42,0.10)",
          background: darkMode ? "rgba(3,7,18,0.75)" : "rgba(255,255,255,0.85)",
          backdropFilter: "blur(20px)",
          padding: "28px 24px",
        }}
      >
        <div style={{ maxWidth: 1280, margin: "0 auto", display: "flex", flexDirection: "column", gap: 16, alignItems: "center" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <div style={{ width: 32, height: 32, borderRadius: 10, background: "linear-gradient(135deg, #7c3aed, #0891b2)", display: "flex", alignItems: "center", justifyContent: "center" }}>
              <Brain size={16} color="#fff" />
            </div>
            <span style={{ fontWeight: 800, fontSize: 15, background: "linear-gradient(135deg, #7c3aed, #0891b2)", WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent" }}>NeuroVoice AI</span>
            <span style={{ fontSize: 11, color: darkMode ? "rgba(255,255,255,0.4)" : "#475569" }}>v4.0 · Anti-Leakage ML · UCI-195 &amp; UCI-470</span>
          </div>
          <p style={{ fontSize: 11, color: darkMode ? "rgba(255,255,255,0.4)" : "#475569", textAlign: "center", maxWidth: 640, lineHeight: 1.7 }}>
            Built with Python (FastAPI + scikit-learn + SHAP + SQLite) and React.
            Validated strictly subject-wise on official UCI Parkinson&apos;s datasets. For research and educational purposes only.
            Not FDA/CE/CDSCO approved. Results do not constitute a medical diagnosis.
          </p>
        </div>
      </footer>
    </div>
  );
}
