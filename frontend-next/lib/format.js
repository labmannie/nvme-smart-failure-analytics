export const PATTERN_META = {
  0: { label: "Healthy", color: "#139c70" },
  1: { label: "Wear-Out Failure", color: "#df9121" },
  2: { label: "Thermal Failure", color: "#f07d27" },
  3: { label: "Power Failure", color: "#d64d43" },
  4: { label: "Controller/Firmware Failure", color: "#0c8bd8" },
  5: { label: "Early-Life Failure", color: "#b62f2a" }
};

export const RANGE_DEFAULTS = {
  Temperature_C: [20, 95, 1, 45, " C"],
  Media_Errors: [0, 2500, 1, 10, ""],
  Unsafe_Shutdowns: [0, 150, 1, 2, ""],
  Read_Error_Rate: [0, 900, 1, 5, ""],
  Write_Error_Rate: [0, 900, 1, 5, ""],
  Percent_Life_Used: [0, 100, 1, 20, " %"],
  Power_On_Hours: [0, 100000, 50, 5000, ""],
  Total_TBW_TB: [0, 500, 1, 30, " TB"],
  Total_TBR_TB: [0, 800, 1, 40, " TB"],
  CRC_Errors: [0, 250, 1, 0, ""]
};

export function asNumber(value, fallback = 0) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

export function asPercent(value) {
  return `${asNumber(value).toFixed(1)}%`;
}

export function prettyName(raw) {
  return String(raw)
    .replace(/_/g, " ")
    .replace(/\b\w/g, (m) => m.toUpperCase());
}

export function inferPatternCode(row) {
  if (row.Prediction_Code !== undefined && row.Prediction_Code !== null) {
    return asNumber(row.Prediction_Code, 0);
  }
  const text = String(row.Predicted_Status || "").toLowerCase();
  if (text.includes("wear")) return 1;
  if (text.includes("thermal")) return 2;
  if (text.includes("power")) return 3;
  if (text.includes("controller") || text.includes("firmware")) return 4;
  if (text.includes("early")) return 5;
  return 0;
}
