"use client";

import { Gauge } from "lucide-react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { asPercent, PATTERN_META } from "@/lib/format";

function ChartTooltip({ active, payload, label }) {
  if (!active || !payload || !payload.length) return null;
  return (
    <div className="card soft" style={{ padding: 8 }}>
      <div className="note">{label ?? ""}</div>
      {payload.map((entry) => (
        <div key={entry.name} className="note" style={{ color: entry.color || "var(--text)" }}>
          {entry.name}: {entry.value}
        </div>
      ))}
    </div>
  );
}

export default function ArchitecturePanel({ metadata, architectureFeatureData }) {
  return (
    <section className="panel active">
      <div className="grid-3">
        <div className="card">
          <div className="section-head"><h3>Model Metrics</h3></div>
          <div className="grid-2">
            <div className="metric-card">
              <div className="metric-name">Accuracy</div>
              <div className="metric-value">{asPercent(metadata?.accuracy)}</div>
              <div className="metric-meta">Held-out set</div>
            </div>
            <div className="metric-card">
              <div className="metric-name">Macro F1</div>
              <div className="metric-value">{asPercent(metadata?.macro_f1)}</div>
              <div className="metric-meta">Class balance view</div>
            </div>
            <div className="metric-card">
              <div className="metric-name">CV Mean</div>
              <div className="metric-value">{asPercent(metadata?.cv_mean)}</div>
              <div className="metric-meta">Cross validation</div>
            </div>
            <div className="metric-card">
              <div className="metric-name">Features</div>
              <div className="metric-value">{(metadata?.features || []).length}</div>
              <div className="metric-meta">Engineered + base</div>
            </div>
          </div>
        </div>

        <div className="card" style={{ gridColumn: "span 2" }}>
          <div className="section-head">
            <h3>Feature Importance</h3>
            <div className="note"><Gauge size={14} style={{ marginRight: 4 }} /> Ranked telemetry influence</div>
          </div>
          <div className="chart-box" style={{ height: 420 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={architectureFeatureData} layout="vertical" margin={{ left: 20, right: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#dbe7f4" />
                <XAxis type="number" stroke="#5d7690" />
                <YAxis type="category" dataKey="name" width={170} stroke="#5d7690" />
                <Tooltip content={<ChartTooltip />} />
                <Bar dataKey="value" fill="#0c8bd8" radius={[4, 4, 4, 4]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="grid-2" style={{ marginTop: 12 }}>
        <div className="card">
          <div className="section-head"><h3>Class Definitions</h3></div>
          <div className="progress-list">
            {Object.entries(metadata?.class_labels || {}).map(([klass, label]) => (
              <div key={klass} className="progress-row">
                <div className="progress-labels">
                  <span className="name">Class {klass}</span>
                  <span style={{ color: PATTERN_META[klass]?.color || "#0c8bd8" }}>{label}</span>
                </div>
                <div className="progress-track">
                  <div className="progress-fill" style={{ width: "100%", background: PATTERN_META[klass]?.color || "#0c8bd8" }} />
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="card soft">
          <div className="section-head"><h3>Inference Pipeline</h3></div>
          <div className="note" style={{ lineHeight: 1.7 }}>
            1. Telemetry is normalized and encoded into model-ready vectors.<br />
            2. Random Forest predicts class probabilities and baseline label.<br />
            3. Thermal and power guardrails apply rule-based overrides.<br />
            4. Final payload includes explainable confidence-by-class metrics.
          </div>
        </div>
      </div>
    </section>
  );
}