import React from "react";
import { AlertTriangle, RotateCcw } from "lucide-react";

export default class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, message: "" };
  }

  static getDerivedStateFromError(error) {
    return {
      hasError: true,
      message: error?.message || "Something went wrong while rendering this view.",
    };
  }

  componentDidCatch(error) {
    console.error("UI ErrorBoundary caught:", error);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div style={{ maxWidth: 560, margin: "80px auto", padding: 24 }}>
          <div className="glass-dark rounded-3xl p-8 text-center space-y-4">
            <AlertTriangle className="w-10 h-10 text-amber-400 mx-auto" />
            <h2 className="text-xl font-bold text-white">Unexpected display issue</h2>
            <p className="text-sm text-white/60">{this.state.message}</p>
            <button
              onClick={() => window.location.reload()}
              className="btn-primary-glow px-5 py-2.5 rounded-xl inline-flex items-center gap-2 text-sm"
            >
              <RotateCcw className="w-4 h-4" /> Reload App
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
