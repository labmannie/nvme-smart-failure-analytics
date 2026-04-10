"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import ArchitecturePanel from "@/components/ArchitecturePanel";
import DatasetPanel from "@/components/DatasetPanel";
import FleetPanel from "@/components/FleetPanel";
import HeaderHero from "@/components/HeaderHero";
import SimulationPanel from "@/components/SimulationPanel";
import ToastStack from "@/components/ToastStack";
import { API_BASE, fetchJson, postForm, postJson } from "@/lib/api";
import { PATTERN_META, RANGE_DEFAULTS, asNumber, asPercent, inferPatternCode, prettyName } from "@/lib/format";

const TABS = [
  { id: "fleet", label: "Fleet Analysis" },
  { id: "simulation", label: "Simulation Lab" },
  { id: "dataset", label: "Dataset Explorer" },
  { id: "architecture", label: "Model Architecture" }
];

const INITIAL_SUMMARY = {
  total: 0,
  anomalies: 0,
  uncertain: 0,
  fleet_score: 0,
  avg_confidence: 0,
  status_distribution: {}
};

function buildSimulationDefaults(metadata) {
  const defaults = {};
  (metadata?.numeric_input_cols || []).forEach((column) => {
    const [, , , defaultValue] = RANGE_DEFAULTS[column] || [0, 100, 1, 10, ""];
    defaults[column] = defaultValue;
  });

  ["Vendor", "Model", "Firmware_Version"].forEach((field) => {
    const key = field === "Vendor" ? "vendor_options" : field === "Model" ? "model_options" : "fw_options";
    const options = (metadata?.[key] || []).filter((value) => String(value) !== "__UNKNOWN__");
    defaults[field] = options[0] || "";
  });

  return defaults;
}

export default function Page() {
  const [activeTab, setActiveTab] = useState("fleet");
  const [health, setHealth] = useState({ ready: false, error: "" });
  const [metadata, setMetadata] = useState(null);
  const [loadingMeta, setLoadingMeta] = useState(true);
  const [toasts, setToasts] = useState([]);

  const [selectedFile, setSelectedFile] = useState(null);
  const [fleetRows, setFleetRows] = useState([]);
  const [fleetSummary, setFleetSummary] = useState(INITIAL_SUMMARY);
  const [fleetBusy, setFleetBusy] = useState(false);

  const [search, setSearch] = useState("");
  const [sort, setSort] = useState({ key: "Confidence_Pct", asc: false });

  const [simulationInput, setSimulationInput] = useState({});
  const [simulationResult, setSimulationResult] = useState(null);
  const [simBusy, setSimBusy] = useState(false);

  const [datasetStats, setDatasetStats] = useState(null);
  const [datasetBusy, setDatasetBusy] = useState(false);
  const [activeHistogram, setActiveHistogram] = useState("");

  const toastCounter = useRef(0);

  const pushToast = (message, kind = "success") => {
    toastCounter.current += 1;
    const id = `toast-${toastCounter.current}`;
    setToasts((prev) => [...prev, { id, message, kind }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((item) => item.id !== id));
    }, 3200);
  };

  const loadDatasetStats = async () => {
    setDatasetBusy(true);
    try {
      const data = await fetchJson("/api/dataset/stats");
      setDatasetStats(data);
      const keys = Object.keys(data.histogram_data || {});
      setActiveHistogram(keys[0] || "");
    } catch (error) {
      pushToast(error.message || "Could not load dataset stats", "error");
    } finally {
      setDatasetBusy(false);
    }
  };

  const runSimulation = async () => {
    if (!metadata || !Object.keys(simulationInput).length) return;
    setSimBusy(true);
    try {
      const result = await postJson("/api/predict/single", simulationInput);
      setSimulationResult(result);
    } catch (error) {
      pushToast(error.message || "Simulation failed", "error");
    } finally {
      setSimBusy(false);
    }
  };

  useEffect(() => {
    const boot = async () => {
      setLoadingMeta(true);
      try {
        const [healthPayload, metadataPayload] = await Promise.all([
          fetchJson("/api/health"),
          fetchJson("/api/metadata")
        ]);
        setHealth(healthPayload);
        setMetadata(metadataPayload);
        setSimulationInput(buildSimulationDefaults(metadataPayload));
      } catch (error) {
        pushToast(error.message || "Could not load metadata", "error");
      } finally {
        setLoadingMeta(false);
      }
    };

    boot();
  }, []);

  useEffect(() => {
    if (!metadata || !Object.keys(simulationInput).length) return;
    const timer = window.setTimeout(() => {
      runSimulation();
    }, 180);
    return () => window.clearTimeout(timer);
  }, [metadata, simulationInput]);

  useEffect(() => {
    if (activeTab === "dataset" && !datasetStats && !datasetBusy) {
      loadDatasetStats();
    }
  }, [activeTab]);

  const summaryMetrics = useMemo(
    () => [
      { name: "Total Drives", value: fleetSummary.total, meta: "Records scored" },
      { name: "Anomalies", value: fleetSummary.anomalies, meta: `${fleetSummary.uncertain || 0} uncertain` },
      { name: "Fleet Score", value: `${asNumber(fleetSummary.fleet_score).toFixed(1)}%`, meta: "Healthy ratio" },
      { name: "Avg Confidence", value: `${asNumber(fleetSummary.avg_confidence).toFixed(1)}%`, meta: "Model certainty" }
    ],
    [fleetSummary]
  );

  const filteredRows = useMemo(() => {
    const query = search.trim().toLowerCase();
    let rows = [...fleetRows];

    if (query) {
      rows = rows.filter((row) => JSON.stringify(row).toLowerCase().includes(query));
    }

    rows.sort((a, b) => {
      const firstValue = a[sort.key];
      const secondValue = b[sort.key];
      const firstNumber = Number(firstValue);
      const secondNumber = Number(secondValue);
      const comparison = Number.isFinite(firstNumber) && Number.isFinite(secondNumber)
        ? firstNumber - secondNumber
        : String(firstValue ?? "").localeCompare(String(secondValue ?? ""));

      return sort.asc ? comparison : -comparison;
    });

    return rows;
  }, [fleetRows, search, sort]);

  const criticalRows = useMemo(
    () => fleetRows
      .filter((row) => inferPatternCode(row) !== 0)
      .sort((a, b) => asNumber(b.Confidence_Pct) - asNumber(a.Confidence_Pct))
      .slice(0, 10),
    [fleetRows]
  );

  const statusDistribution = useMemo(() => {
    const statusMap = fleetSummary.status_distribution || {};
    return Object.entries(statusMap).map(([label, value], idx) => {
      const code = Number(
        Object.keys(PATTERN_META).find((key) =>
          label.toLowerCase().includes(PATTERN_META[key].label.toLowerCase().split(" ")[0])
        ) || idx
      );

      return {
        label,
        value,
        color: PATTERN_META[code]?.color || "#56708b"
      };
    });
  }, [fleetSummary]);

  const confidenceDistribution = useMemo(() => {
    const bins = [0, 20, 40, 60, 80, 100];
    const counts = [0, 0, 0, 0, 0];

    fleetRows.forEach((row) => {
      const value = asNumber(row.Confidence_Pct);
      for (let idx = 0; idx < bins.length - 1; idx += 1) {
        const low = bins[idx];
        const high = bins[idx + 1];
        if (value >= low && (value < high || (idx === bins.length - 2 && value <= high))) {
          counts[idx] += 1;
          break;
        }
      }
    });

    return [
      { range: "0-20", count: counts[0] },
      { range: "20-40", count: counts[1] },
      { range: "40-60", count: counts[2] },
      { range: "60-80", count: counts[3] },
      { range: "80-100", count: counts[4] }
    ];
  }, [fleetRows]);

  const scatterData = useMemo(
    () => fleetRows.slice(0, 2500).map((row) => {
      const code = inferPatternCode(row);
      return {
        x: asNumber(row.Percent_Life_Used),
        y: asNumber(row.Media_Errors),
        z: asNumber(row.Confidence_Pct),
        code,
        color: PATTERN_META[code]?.color || "#56708b"
      };
    }),
    [fleetRows]
  );

  const architectureFeatureData = useMemo(() => {
    if (!metadata?.feature_importances) return [];
    return Object.entries(metadata.feature_importances)
      .map(([name, value]) => ({ name: prettyName(name), value: Math.round(asNumber(value) * 10000) / 100 }))
      .sort((a, b) => b.value - a.value);
  }, [metadata]);

  const datasetCorrelationData = useMemo(() => {
    if (!datasetStats?.top_correlations) return [];
    return Object.entries(datasetStats.top_correlations)
      .map(([name, value]) => ({ name: prettyName(name), value: asNumber(value) }))
      .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
      .slice(0, 12);
  }, [datasetStats]);

  const runFleetAnalysis = async () => {
    if (!selectedFile) {
      pushToast("Select a CSV file first", "warn");
      return;
    }

    setFleetBusy(true);
    try {
      const form = new FormData();
      form.append("file", selectedFile);
      const payload = await postForm("/api/predict/batch/csv", form);
      setFleetRows(payload.results || []);
      setFleetSummary({ ...INITIAL_SUMMARY, ...(payload.summary || {}) });
      pushToast(`Analysis complete for ${(payload.results || []).length} drives`, "success");
    } catch (error) {
      pushToast(error.message || "Batch analysis failed", "error");
    } finally {
      setFleetBusy(false);
    }
  };

  const clearFleet = () => {
    setSelectedFile(null);
    setFleetRows([]);
    setFleetSummary(INITIAL_SUMMARY);
    setSearch("");
  };

  const updateSimInput = (key, value) => {
    setSimulationInput((prev) => ({ ...prev, [key]: value }));
  };

  const resetSimulation = () => {
    if (!metadata) return;
    setSimulationInput(buildSimulationDefaults(metadata));
  };

  const sortFleetRows = (column) => {
    setSort((prev) => (prev.key === column ? { ...prev, asc: !prev.asc } : { key: column, asc: true }));
  };

  const downloadCsv = () => {
    if (!fleetRows.length) {
      pushToast("No fleet results to export", "warn");
      return;
    }

    const columns = Object.keys(fleetRows[0]);
    const lines = [
      columns.join(","),
      ...fleetRows.map((row) => columns.map((column) => `"${String(row[column] ?? "").replace(/"/g, '""')}"`).join(","))
    ];

    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `nvme_fleet_results_${Date.now()}.csv`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const downloadPdf = async () => {
    if (!fleetRows.length) {
      pushToast("Run fleet analysis before PDF export", "warn");
      return;
    }

    try {
      const response = await fetch(`${API_BASE}/api/report/pdf`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          summary: fleetSummary,
          rows: fleetRows,
          metadata,
          dataset_stats: datasetStats,
          creator: "LabManNIE"
        })
      });

      if (!response.ok) {
        const err = await response.json().catch(() => ({}));
        throw new Error(err.error || `Report generation failed (${response.status})`);
      }

      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `nvme_detailed_report_${Date.now()}.pdf`;
      link.click();
      URL.revokeObjectURL(url);
      pushToast("Detailed PDF report downloaded", "success");
    } catch (error) {
      pushToast(error.message || "Could not download report", "error");
    }
  };

  const colorFor = (code) => PATTERN_META[asNumber(code)]?.color || "#56708b";

  if (loadingMeta) {
    return (
      <main className="page-shell">
        <div className="card">Loading dashboard...</div>
      </main>
    );
  }

  return (
    <main className="page-shell">
      <HeaderHero
        health={health}
        metadata={metadata}
        activeTab={activeTab}
        onTabChange={setActiveTab}
        tabs={TABS}
      />

      <div className="content-stack">
        {activeTab === "fleet" && (
          <FleetPanel
            selectedFile={selectedFile}
            onSelectFile={setSelectedFile}
            onRunAnalysis={runFleetAnalysis}
            onClear={clearFleet}
            busy={fleetBusy}
            metrics={summaryMetrics}
            criticalRows={criticalRows}
            filteredRows={filteredRows}
            allRows={fleetRows}
            search={search}
            onSearch={setSearch}
            onSort={sortFleetRows}
            onDownloadCsv={downloadCsv}
            onDownloadPdf={downloadPdf}
            statusDistribution={statusDistribution}
            confidenceDistribution={confidenceDistribution}
            scatterData={scatterData}
            colorFor={colorFor}
          />
        )}

        {activeTab === "simulation" && (
          <SimulationPanel
            metadata={metadata}
            simulationInput={simulationInput}
            onUpdate={updateSimInput}
            onReset={resetSimulation}
            simBusy={simBusy}
            simulationResult={simulationResult}
          />
        )}

        {activeTab === "dataset" && (
          <DatasetPanel
            datasetBusy={datasetBusy}
            datasetStats={datasetStats}
            onRefresh={loadDatasetStats}
            datasetCorrelationData={datasetCorrelationData}
            activeHistogram={activeHistogram}
            onHistogramChange={setActiveHistogram}
          />
        )}

        {activeTab === "architecture" && (
          <ArchitecturePanel
            metadata={metadata}
            architectureFeatureData={architectureFeatureData}
          />
        )}
      </div>

      <ToastStack toasts={toasts} />
    </main>
  );
}