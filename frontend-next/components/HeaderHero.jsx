"use client";

import { asPercent } from "@/lib/format";

export default function HeaderHero({ health, metadata, activeTab, onTabChange, tabs }) {
  return (
    <>
      <header className="topbar glass">
        <div className="brand">
          <div className="brand-logo">NV</div>
          <div>
            <div className="brand-title">NVMe Health Core</div>
            <div className="brand-sub">Enterprise Predictive Telemetry Platform</div>
          </div>
        </div>
        <div className="health-row">
          <span className="chip">System <strong>{health.ready ? "Ready" : "Not Ready"}</strong></span>
          <span className="chip">Acc <strong>{asPercent(metadata?.accuracy)}</strong></span>
          <span className="chip">CV <strong>{asPercent(metadata?.cv_mean)}</strong></span>
        </div>
      </header>

      <section className="hero">
        <div className="hero-grid">
          <div>
            <h1>NVMe Intelligence Platform For Fleet-Scale Reliability.</h1>
            <p>
              Interactive telemetry analytics, simulation, and production-grade anomaly reporting.
              Fully responsive layouts with strict spacing, no viewport overflow, and clean visual hierarchy.
            </p>
          </div>
          <div className="kpi-grid">
            <div className="kpi"><div className="kpi-label">Validation Accuracy</div><div className="kpi-value">{asPercent(metadata?.accuracy)}</div></div>
            <div className="kpi"><div className="kpi-label">Cross Validation</div><div className="kpi-value">{asPercent(metadata?.cv_mean)}</div></div>
            <div className="kpi"><div className="kpi-label">Macro F1</div><div className="kpi-value">{asPercent(metadata?.macro_f1)}</div></div>
            <div className="kpi"><div className="kpi-label">Features</div><div className="kpi-value">{(metadata?.features || []).length}</div></div>
          </div>
        </div>
      </section>

      <nav className="tabs glass" aria-label="Dashboard Sections">
        {tabs.map((tab) => (
          <button
            key={tab.id}
            className={`tab-btn ${activeTab === tab.id ? "active" : ""}`}
            onClick={() => onTabChange(tab.id)}
            type="button"
          >
            {tab.label}
          </button>
        ))}
      </nav>
    </>
  );
}
