"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";
import { asPercent, PATTERN_META, prettyName } from "@/lib/format";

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

export default function DatasetPanel({
  datasetBusy,
  datasetStats,
  onRefresh,
  datasetCorrelationData,
  activeHistogram,
  onHistogramChange
}) {
  return (
    <section className="panel active">
      <div className="card">
        <div className="section-head">
          <div>
            <h3>Dataset Explorer</h3>
            <p>Analyze class distribution, correlations, and telemetry histograms.</p>
          </div>
          <button className="btn secondary" onClick={onRefresh} disabled={datasetBusy} type="button">
            Refresh
          </button>
        </div>

        {datasetBusy && <div className="loading-pill">Loading dataset statistics...</div>}
        {!datasetStats && !datasetBusy && <div className="note">Dataset stats not loaded yet.</div>}

        {datasetStats && (
          <div className="content-stack">
            <div className="grid-4">
              <div className="metric-card">
                <div className="metric-name">Total Drives</div>
                <div className="metric-value">{datasetStats.total_drives}</div>
              </div>
              <div className="metric-card">
                <div className="metric-name">Healthy</div>
                <div className="metric-value">{datasetStats.healthy_count}</div>
              </div>
              <div className="metric-card">
                <div className="metric-name">Failures</div>
                <div className="metric-value">{datasetStats.failure_count}</div>
              </div>
              <div className="metric-card">
                <div className="metric-name">Failure Rate</div>
                <div className="metric-value">{asPercent(datasetStats.failure_rate)}</div>
              </div>
            </div>

            <div className="grid-2">
              <div className="chart-shell">
                <div className="chart-title">Failure Distribution</div>
                <div className="chart-box">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={Object.entries(datasetStats.failure_distribution || {}).map(([key, value]) => ({
                        label: PATTERN_META[key]?.label || `Class ${key}`,
                        count: value,
                        color: PATTERN_META[key]?.color || "#0b6bb2"
                      }))}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#dbe7f4" />
                      <XAxis dataKey="label" stroke="#5d7690" />
                      <YAxis stroke="#5d7690" />
                      <Tooltip content={<ChartTooltip />} />
                      <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                        {Object.entries(datasetStats.failure_distribution || {}).map(([key], idx) => (
                          <Cell key={`dist-${idx}`} fill={PATTERN_META[key]?.color || "#0b6bb2"} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="card soft">
                <div className="section-head"><h3>Top Correlations</h3></div>
                <div className="progress-list">
                  {datasetCorrelationData.map((item) => {
                    const pct = Math.min(100, Math.abs(item.value) * 100);
                    const color = item.value >= 0 ? "#0c8bd8" : "#d64d43";
                    return (
                      <div key={item.name} className="progress-row">
                        <div className="progress-labels">
                          <span className="name">{item.name}</span>
                          <span style={{ color }}>{item.value.toFixed(3)}</span>
                        </div>
                        <div className="progress-track">
                          <div className="progress-fill" style={{ width: `${pct}%`, background: color }} />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>

            <div className="grid-2">
              <div className="chart-shell">
                <div className="section-head" style={{ marginBottom: 8 }}>
                  <div className="chart-title">Histogram Explorer</div>
                  <div className="button-row">
                    {Object.keys(datasetStats.histogram_data || {}).map((feature) => (
                      <button
                        key={feature}
                        className={`btn ${activeHistogram === feature ? "primary" : "secondary"}`}
                        onClick={() => onHistogramChange(feature)}
                        type="button"
                      >
                        {prettyName(feature)}
                      </button>
                    ))}
                  </div>
                </div>
                <div className="chart-box">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={(datasetStats.histogram_data?.[activeHistogram]?.counts || []).map((count, idx) => ({
                        bucket: `${datasetStats.histogram_data?.[activeHistogram]?.bins?.[idx] ?? ""}-${datasetStats.histogram_data?.[activeHistogram]?.bins?.[idx + 1] ?? ""}`,
                        count
                      }))}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="#dbe7f4" />
                      <XAxis dataKey="bucket" stroke="#5d7690" hide />
                      <YAxis stroke="#5d7690" />
                      <Tooltip content={<ChartTooltip />} />
                      <Bar dataKey="count" fill="#0c8bd8" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="chart-shell">
                <div className="chart-title">Vendor Failure Rate</div>
                <div className="chart-box">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={(datasetStats.vendor_stats || []).slice(0, 14)}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#dbe7f4" />
                      <XAxis dataKey="Vendor" stroke="#5d7690" hide />
                      <YAxis stroke="#5d7690" />
                      <Tooltip content={<ChartTooltip />} />
                      <Legend />
                      <Bar dataKey="total" fill="#0c8bd8" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="failures" fill="#d64d43" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}