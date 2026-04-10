"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis
} from "recharts";
import { Download, FileText, RefreshCcw, UploadCloud } from "lucide-react";
import { asNumber, asPercent, inferPatternCode, prettyName, PATTERN_META } from "@/lib/format";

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

export default function FleetPanel({
  selectedFile,
  onSelectFile,
  onRunAnalysis,
  onClear,
  busy,
  metrics,
  criticalRows,
  filteredRows,
  allRows,
  search,
  onSearch,
  onSort,
  onDownloadCsv,
  onDownloadPdf,
  statusDistribution,
  confidenceDistribution,
  scatterData,
  colorFor
}) {
  return (
    <section className="panel active">
      <div className="card">
        <div className="section-head">
          <div>
            <h2>Fleet Inference Workspace</h2>
            <p>Upload CSV telemetry for batch prediction and operational triage.</p>
          </div>
        </div>
        <label className={`upload-zone ${busy ? "drag" : ""}`}>
          <input
            type="file"
            accept=".csv"
            onChange={(event) => onSelectFile(event.target.files?.[0] || null)}
          />
          <UploadCloud size={26} />
          <div style={{ marginTop: 8, fontWeight: 700 }}>Drop CSV here or click to upload</div>
          <div className="note" style={{ marginTop: 4 }}>{selectedFile ? selectedFile.name : "No file selected"}</div>
        </label>
        <div className="button-row" style={{ marginTop: 10 }}>
          <button className="btn primary" onClick={onRunAnalysis} disabled={!selectedFile || busy} type="button">Run Analysis</button>
          <button className="btn secondary" onClick={onClear} type="button">Clear</button>
          <span className="loading-pill hidden" style={{ display: busy ? "inline-flex" : "none" }}>
            <RefreshCcw size={14} style={{ marginRight: 6 }} /> Running inference...
          </span>
        </div>
      </div>

      <div className="card" style={{ marginTop: 12 }}>
        <div className="section-head"><h3>Executive Snapshot</h3></div>
        <div className="grid-4">
          {metrics.map((metric) => (
            <div key={metric.name} className="metric-card">
              <div className="metric-name">{metric.name}</div>
              <div className="metric-value">{metric.value}</div>
              <div className="metric-meta">{metric.meta}</div>
            </div>
          ))}
        </div>
      </div>

      <div className="grid-3" style={{ marginTop: 12 }}>
        <div className="card">
          <div className="section-head"><h3>Critical Queue</h3></div>
          <div className="risk-list">
            {criticalRows.length === 0 && <div className="note">No anomalies detected yet.</div>}
            {criticalRows.map((row, idx) => {
              const code = inferPatternCode(row);
              return (
                <div key={`${row.Drive_ID || "drive"}-${idx}`} className="risk-row">
                  <div>
                    <div style={{ fontWeight: 700 }}>{row.Drive_ID || "Unknown Drive"}</div>
                    <div className="note">{row.Predicted_Status || PATTERN_META[code]?.label}</div>
                  </div>
                  <div style={{ color: colorFor(code), fontWeight: 700 }}>{asPercent(row.Confidence_Pct)}</div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="card" style={{ gridColumn: "span 2" }}>
          <div className="section-head">
            <div className="button-row">
              <input className="search-input" value={search} onChange={(event) => onSearch(event.target.value)} placeholder="Search rows" />
              <button className="btn secondary" onClick={onDownloadCsv} disabled={!allRows.length} type="button"><Download size={14} /> CSV</button>
              <button className="btn warn" onClick={onDownloadPdf} disabled={!allRows.length} type="button"><FileText size={14} /> Detailed PDF</button>
            </div>
            <div className="note">Showing {filteredRows.length} of {allRows.length} rows</div>
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  {["Drive_ID", "Vendor", "Model", "Firmware_Version", "Temperature_C", "Percent_Life_Used", "Media_Errors", "Power_On_Hours", "Predicted_Status", "Confidence_Pct"].map((column) => (
                    <th key={column} onClick={() => onSort(column)}>{prettyName(column)}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {filteredRows.length === 0 && <tr><td colSpan={10} className="note">No rows</td></tr>}
                {filteredRows.map((row, idx) => {
                  const code = inferPatternCode(row);
                  return (
                    <tr key={`${row.Drive_ID || "row"}-${idx}`}>
                      <td>{row.Drive_ID || "-"}</td>
                      <td>{row.Vendor || "-"}</td>
                      <td>{row.Model || "-"}</td>
                      <td>{row.Firmware_Version || "-"}</td>
                      <td>{asNumber(row.Temperature_C).toFixed(1)}</td>
                      <td>{asNumber(row.Percent_Life_Used).toFixed(1)}</td>
                      <td>{Math.round(asNumber(row.Media_Errors))}</td>
                      <td>{Math.round(asNumber(row.Power_On_Hours))}</td>
                      <td><span className="status-pill" style={{ background: colorFor(code) }}>{row.Predicted_Status || PATTERN_META[code]?.label}</span></td>
                      <td>{asPercent(row.Confidence_Pct)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div className="grid-3" style={{ marginTop: 12 }}>
        <div className="chart-shell">
          <div className="chart-title">Status Distribution</div>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie data={statusDistribution} dataKey="value" nameKey="label" innerRadius={60} outerRadius={92}>
                  {statusDistribution.map((entry, idx) => <Cell key={`c-${idx}`} fill={entry.color} />)}
                </Pie>
                <Tooltip content={<ChartTooltip />} />
                <Legend />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="chart-shell">
          <div className="chart-title">Confidence Distribution</div>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={confidenceDistribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#dbe7f4" />
                <XAxis dataKey="range" stroke="#5d7690" />
                <YAxis stroke="#5d7690" />
                <Tooltip content={<ChartTooltip />} />
                <Bar dataKey="count" fill="#0c8bd8" radius={[6, 6, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="chart-shell">
          <div className="chart-title">Risk Map: Life Used vs Media Errors</div>
          <div className="chart-box">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart>
                <CartesianGrid strokeDasharray="3 3" stroke="#dbe7f4" />
                <XAxis type="number" dataKey="x" name="Life Used" unit="%" stroke="#5d7690" />
                <YAxis type="number" dataKey="y" name="Media Errors" stroke="#5d7690" />
                <Tooltip cursor={{ strokeDasharray: "3 3" }} content={<ChartTooltip />} />
                <Scatter data={scatterData} fill="#0b6bb2" />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </section>
  );
}
