"use client";

import {
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip
} from "recharts";
import { PATTERN_META, RANGE_DEFAULTS, asNumber, asPercent, prettyName } from "@/lib/format";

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

export default function SimulationPanel({
  metadata,
  simulationInput,
  onUpdate,
  onReset,
  simBusy,
  simulationResult
}) {
  return (
    <section className="panel active">
      <div className="grid-2">
        <div className="card">
          <div className="section-head">
            <div>
              <h3>Simulation Inputs</h3>
              <p>Move telemetry sliders and observe real-time confidence shifts.</p>
            </div>
            <button className="btn secondary" onClick={onReset} type="button">Reset Inputs</button>
          </div>

          <div className="sim-grid">
            {(metadata?.numeric_input_cols || []).map((column) => {
              const [min, max, step, defaultValue, unit] = RANGE_DEFAULTS[column] || [0, 100, 1, 10, ""];
              const current = simulationInput[column] ?? defaultValue;
              return (
                <div key={column} className="form-card">
                  <div className="form-label">{prettyName(column)} <span className="form-value">{current}{unit}</span></div>
                  <input
                    className="range-input"
                    type="range"
                    min={min}
                    max={max}
                    step={step}
                    value={current}
                    onChange={(event) => onUpdate(column, asNumber(event.target.value))}
                  />
                </div>
              );
            })}
          </div>

          <div className="sim-grid" style={{ marginTop: 8 }}>
            {["Vendor", "Model", "Firmware_Version"].map((field) => {
              const key = field === "Vendor" ? "vendor_options" : field === "Model" ? "model_options" : "fw_options";
              const options = (metadata?.[key] || []).filter((v) => String(v) !== "__UNKNOWN__");
              return (
                <div key={field} className="form-card">
                  <div className="form-label">{prettyName(field)}</div>
                  <select className="form-select" value={simulationInput[field] || ""} onChange={(event) => onUpdate(field, event.target.value)}>
                    {options.map((value) => <option key={value} value={value}>{value}</option>)}
                  </select>
                </div>
              );
            })}
          </div>
        </div>

        <div className="content-stack">
          <div className="card">
            <div className="section-head"><h3>Simulation Result</h3></div>
            {simBusy && <div className="loading-pill">Running simulation...</div>}
            {simulationResult && (
              <div className="result-card">
                <div className="result-top">
                  <div>
                    <div className="result-title" style={{ color: PATTERN_META[simulationResult.prediction]?.color || "#0b6bb2" }}>
                      {simulationResult.label}
                    </div>
                    <div className="result-sub">{simulationResult.pattern} | Confidence {asPercent(simulationResult.confidence)}</div>
                  </div>
                  <div className="chip">Prediction <strong>{simulationResult.prediction}</strong></div>
                </div>
                <div className="grid-2">
                  <div className="metric-card"><div className="metric-name">Thermal Override</div><div className="metric-value">{simulationResult.mode2_score === 1 ? "Triggered" : "Safe"}</div></div>
                  <div className="metric-card"><div className="metric-name">Power Override</div><div className="metric-value">{simulationResult.mode3_score === 1 ? "Triggered" : "Safe"}</div></div>
                </div>
              </div>
            )}

            <div className="progress-list" style={{ marginTop: 10 }}>
              {Object.entries(simulationResult?.confidence_details || {}).sort((a, b) => asNumber(b[1]) - asNumber(a[1])).map(([klass, value]) => (
                <div key={klass} className="progress-row">
                  <div className="progress-labels"><span className="name">{PATTERN_META[klass]?.label || `Class ${klass}`}</span><span>{asPercent(value)}</span></div>
                  <div className="progress-track"><div className="progress-fill" style={{ width: `${Math.max(0, Math.min(100, asNumber(value)))}%`, background: PATTERN_META[klass]?.color || "#0b6bb2" }} /></div>
                </div>
              ))}
            </div>
          </div>

          <div className="chart-shell">
            <div className="chart-title">Confidence Radar</div>
            <div className="chart-box">
              <ResponsiveContainer width="100%" height="100%">
                <RadarChart
                  data={Object.entries(simulationResult?.confidence_details || {}).map(([klass, value]) => ({
                    className: PATTERN_META[klass]?.label || `Class ${klass}`,
                    confidence: asNumber(value)
                  }))}
                >
                  <PolarGrid stroke="#dbe7f4" />
                  <PolarAngleAxis dataKey="className" stroke="#5d7690" fontSize={10} />
                  <PolarRadiusAxis angle={90} domain={[0, 100]} stroke="#5d7690" />
                  <Radar dataKey="confidence" stroke="#0c8bd8" fill="#0c8bd8" fillOpacity={0.35} />
                  <Tooltip content={<ChartTooltip />} />
                </RadarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
