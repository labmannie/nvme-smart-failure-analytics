from __future__ import annotations

import io
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_file, send_from_directory
from flask_cors import CORS


BASE_DIR = Path(__file__).resolve().parent

MODEL_CANDIDATES = ["nvme_model.pkl", "nvme_model_final.pkl"]
ENCODER_CANDIDATES = ["nvme_encoders.pkl"]
METADATA_CANDIDATES = ["model_metadata.json", "model_metadata_final.json"]
DATASET_CANDIDATES = ["NVMe_Drive_Failure_Dataset.csv"]

DEFAULT_UNKNOWN_TOKEN = "__UNKNOWN__"
DEFAULT_NUMERIC_INPUT_COLS = [
    "Temperature_C",
    "Media_Errors",
    "Unsafe_Shutdowns",
    "Read_Error_Rate",
    "Write_Error_Rate",
    "Percent_Life_Used",
    "Power_On_Hours",
    "Total_TBW_TB",
    "Total_TBR_TB",
    "CRC_Errors",
]
DEFAULT_CATEGORICAL_COLS = ["Vendor", "Model", "Firmware_Version"]
DEFAULT_ENGINEERED_FEATURES = [
    "Power_Cycle_Stress",
    "Error_Density",
    "Error_to_Age_Ratio",
    "Thermal_Stress_Index",
    "Write_Read_Error_Ratio",
]

STATUS_MAP = {
    0: {"label": "Healthy", "color": "#0e9f6e", "pattern": "Pattern 0"},
    1: {"label": "Wear-Out Failure", "color": "#f59e0b", "pattern": "Pattern 1"},
    2: {"label": "Thermal Failure", "color": "#f97316", "pattern": "Pattern 2"},
    3: {"label": "Power Failure", "color": "#ef4444", "pattern": "Pattern 3"},
    4: {
        "label": "Controller/Firmware Failure",
        "color": "#0ea5e9",
        "pattern": "Pattern 4",
    },
    5: {"label": "Early-Life Failure", "color": "#dc2626", "pattern": "Pattern 5"},
}


def _resolve_first_existing(candidates: List[str]) -> Path | None:
    for filename in candidates:
        candidate = BASE_DIR / filename
        if candidate.exists():
            return candidate
    return None


def _fallback_metadata() -> Dict[str, object]:
    features = (
        DEFAULT_NUMERIC_INPUT_COLS
        + [f"{c}_enc" for c in DEFAULT_CATEGORICAL_COLS]
        + DEFAULT_ENGINEERED_FEATURES
    )
    return {
        "features": features,
        "numeric_input_cols": DEFAULT_NUMERIC_INPUT_COLS,
        "categorical_cols": DEFAULT_CATEGORICAL_COLS,
        "engineered_features": DEFAULT_ENGINEERED_FEATURES,
        "encoding_unknown_token": DEFAULT_UNKNOWN_TOKEN,
        "numeric_medians": {col: 0.0 for col in DEFAULT_NUMERIC_INPUT_COLS},
        "accuracy": 0.0,
        "cv_accuracy_mean": 0.0,
        "cv_accuracy_std": 0.0,
        "feature_importances": {},
        "vendor_options": [],
        "model_options": [],
        "fw_options": [],
        "class_labels": {str(k): v["label"] for k, v in STATUS_MAP.items()},
    }


def _load_artifacts() -> Tuple[object, Dict[str, object], Dict[str, object], str | None]:
    model_path = _resolve_first_existing(MODEL_CANDIDATES)
    encoder_path = _resolve_first_existing(ENCODER_CANDIDATES)
    metadata_path = _resolve_first_existing(METADATA_CANDIDATES)

    if not model_path or not encoder_path or not metadata_path:
        missing = []
        if not model_path:
            missing.append(f"model ({MODEL_CANDIDATES})")
        if not encoder_path:
            missing.append(f"encoders ({ENCODER_CANDIDATES})")
        if not metadata_path:
            missing.append(f"metadata ({METADATA_CANDIDATES})")
        return None, {}, _fallback_metadata(), "Missing artifacts: " + ", ".join(missing)

    try:
        model = joblib.load(model_path)
        if hasattr(model, "n_jobs"):
            model.n_jobs = 1
        encoders = joblib.load(encoder_path)
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        return model, encoders, metadata, None
    except Exception as exc:  # pragma: no cover
        return None, {}, _fallback_metadata(), f"Artifact loading failed: {exc}"


MODEL, ENCODERS, METADATA, LOAD_ERROR = _load_artifacts()
MODEL_READY = LOAD_ERROR is None

if not MODEL_READY:
    print(f"[server] startup warning: {LOAD_ERROR}")
else:
    print("[server] artifacts loaded successfully")


app = Flask(__name__, static_folder=str(BASE_DIR))
CORS(app)


def _numeric_input_cols() -> List[str]:
    cols = METADATA.get("numeric_input_cols")
    if isinstance(cols, list) and cols:
        return [str(c) for c in cols]
    return DEFAULT_NUMERIC_INPUT_COLS


def _categorical_cols() -> List[str]:
    cols = METADATA.get("categorical_cols")
    if isinstance(cols, list) and cols:
        return [str(c) for c in cols]
    return DEFAULT_CATEGORICAL_COLS


def _feature_cols() -> List[str]:
    cols = METADATA.get("features")
    if isinstance(cols, list) and cols:
        return [str(c) for c in cols]
    return (
        _numeric_input_cols()
        + [f"{c}_enc" for c in _categorical_cols()]
        + DEFAULT_ENGINEERED_FEATURES
    )


def _numeric_medians() -> Dict[str, float]:
    med = METADATA.get("numeric_medians", {})
    out: Dict[str, float] = {}
    for col in _numeric_input_cols():
        try:
            out[col] = float(med.get(col, 0.0))
        except Exception:
            out[col] = 0.0
    return out


def _unknown_token() -> str:
    token = METADATA.get("encoding_unknown_token", DEFAULT_UNKNOWN_TOKEN)
    if isinstance(token, str) and token:
        return token
    return DEFAULT_UNKNOWN_TOKEN


def _ensure_model_ready() -> None:
    if not MODEL_READY:
        raise RuntimeError(LOAD_ERROR or "Model artifacts not loaded.")


def _encode_with_unknown(
    series: pd.Series, encoder, unknown_token: str, fallback_value: str
) -> np.ndarray:
    values = series.fillna(unknown_token).astype(str)
    known = values.isin(encoder.classes_)
    values = values.where(known, fallback_value)
    return encoder.transform(values)


def _prepare_feature_frame(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    numeric_cols = _numeric_input_cols()
    categorical_cols = _categorical_cols()
    medians = _numeric_medians()
    unknown_token = _unknown_token()

    for col in numeric_cols:
        df[col] = pd.to_numeric(df.get(col, np.nan), errors="coerce")
        df[col] = df[col].fillna(medians.get(col, 0.0))

    non_negative_cols = [
        "Media_Errors",
        "Unsafe_Shutdowns",
        "Read_Error_Rate",
        "Write_Error_Rate",
        "Percent_Life_Used",
        "Power_On_Hours",
        "Total_TBW_TB",
        "Total_TBR_TB",
        "CRC_Errors",
    ]
    for col in non_negative_cols:
        if col in df.columns:
            df[col] = df[col].clip(lower=0)

    for col in categorical_cols:
        if col not in ENCODERS:
            df[f"{col}_enc"] = 0
            continue

        encoder = ENCODERS[col]
        fallback = (
            unknown_token
            if unknown_token in encoder.classes_
            else str(encoder.classes_[0])
        )
        df[f"{col}_enc"] = _encode_with_unknown(
            df.get(col, pd.Series([fallback] * len(df))),
            encoder,
            unknown_token=unknown_token,
            fallback_value=fallback,
        )

    power_on = df.get("Power_On_Hours", 0.0) + 1.0
    read_rate = df.get("Read_Error_Rate", 0.0)
    write_rate = df.get("Write_Error_Rate", 0.0)
    percent_life = df.get("Percent_Life_Used", 0.0)
    temperature = df.get("Temperature_C", 0.0)

    df["Power_Cycle_Stress"] = df.get("Unsafe_Shutdowns", 0.0) / power_on
    df["Error_Density"] = df.get("Media_Errors", 0.0) / power_on
    df["Error_to_Age_Ratio"] = (
        df.get("Media_Errors", 0.0) + read_rate + write_rate
    ) / (percent_life + 1.0)
    df["Thermal_Stress_Index"] = (temperature - 25.0).clip(lower=0.0) * (
        percent_life / 100.0
    )
    df["Write_Read_Error_Ratio"] = (write_rate + 1.0) / (read_rate + 1.0)

    for feature in _feature_cols():
        if feature not in df.columns:
            df[feature] = 0.0

    return df[_feature_cols()].fillna(0.0)


def _rule_engine(row: pd.Series) -> Tuple[int | None, float]:
    thermal_trigger = (
        row.get("Temperature_C", 0) >= 75
        and row.get("Percent_Life_Used", 0) >= 40
        and row.get("Error_Density", 0) >= 0.005
    )
    if thermal_trigger:
        return 2, 99.9

    power_trigger = (
        row.get("Unsafe_Shutdowns", 0) >= 8
        and row.get("CRC_Errors", 0) >= 1
        and row.get("Power_Cycle_Stress", 0) >= 0.001
    )
    if power_trigger:
        return 3, 99.9

    return None, 0.0


def predict_pipeline(raw_df: pd.DataFrame) -> List[Dict[str, object]]:
    _ensure_model_ready()

    feature_df = _prepare_feature_frame(raw_df)
    preds = MODEL.predict(feature_df)
    if hasattr(MODEL, "predict_proba"):
        probs = MODEL.predict_proba(feature_df) * 100.0
        classes = [int(c) for c in MODEL.classes_.tolist()]
    else:
        probs = np.zeros((len(feature_df), 1), dtype=float)
        classes = [int(c) for c in sorted(set(preds.tolist()))]

    enriched_df = raw_df.copy()
    for col in feature_df.columns:
        if col not in enriched_df.columns:
            enriched_df[col] = feature_df[col]

    results: List[Dict[str, object]] = []
    for i, pred in enumerate(preds):
        pred = int(pred)

        confidence_details: Dict[str, float] = {}
        if len(classes) > 0 and probs.shape[1] == len(classes):
            confidence_details = {
                str(classes[idx]): float(probs[i][idx]) for idx in range(len(classes))
            }

        ml_conf = float(max(confidence_details.values(), default=100.0))

        rule_pred, rule_conf = _rule_engine(enriched_df.iloc[i])
        final_pred = int(rule_pred) if rule_pred is not None else pred
        final_conf = float(rule_conf if rule_pred is not None else ml_conf)

        if rule_pred is not None:
            confidence_details[str(final_pred)] = rule_conf

        status = STATUS_MAP.get(final_pred, STATUS_MAP[0])
        results.append(
            {
                "prediction": final_pred,
                "label": status["label"],
                "color": status["color"],
                "pattern": status["pattern"],
                "confidence": round(final_conf, 1),
                "confidence_details": confidence_details,
                "mode2_score": 1.0 if final_pred == 2 else 0.0,
                "mode3_score": 1.0 if final_pred == 3 else 0.0,
            }
        )

    return results


def _dataset_path() -> Path | None:
    resolved = _resolve_first_existing(DATASET_CANDIDATES)
    return resolved


def _safe_json_error(message: str, code: int = 400):
    return jsonify({"error": message}), code


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _distribution_from_rows(rows: List[Dict[str, object]]) -> Dict[str, int]:
    distribution: Dict[str, int] = {}
    for row in rows:
        label = str(row.get("Predicted_Status", "Unknown"))
        distribution[label] = distribution.get(label, 0) + 1
    return distribution


def _aggregate_failure_rate(
    rows: List[Dict[str, object]], group_key: str
) -> List[Tuple[str, int, int, float]]:
    grouped: Dict[str, Dict[str, int]] = {}
    for row in rows:
        name = str(row.get(group_key, "Unknown") or "Unknown")
        if name not in grouped:
            grouped[name] = {"total": 0, "failures": 0}
        grouped[name]["total"] += 1
        pred_code = int(_safe_float(row.get("Prediction_Code", 0), 0.0))
        if pred_code != 0:
            grouped[name]["failures"] += 1

    summary: List[Tuple[str, int, int, float]] = []
    for name, vals in grouped.items():
        total = vals["total"]
        failures = vals["failures"]
        rate = (failures / total * 100.0) if total else 0.0
        summary.append((name, total, failures, round(rate, 2)))

    summary.sort(key=lambda item: (item[3], item[1]), reverse=True)
    return summary


def _build_pdf_report(payload: Dict[str, object]) -> bytes:
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            PageBreak,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "PDF generation dependency missing. Install 'reportlab' in your backend environment."
        ) from exc

    rows_raw = payload.get("rows", [])
    if not isinstance(rows_raw, list) or not rows_raw:
        raise ValueError("Request must include a non-empty 'rows' array.")

    rows = [r for r in rows_raw if isinstance(r, dict)]
    if not rows:
        raise ValueError("No valid row objects were provided in 'rows'.")

    summary = payload.get("summary", {}) if isinstance(payload.get("summary"), dict) else {}
    metadata = (
        payload.get("metadata", {}) if isinstance(payload.get("metadata"), dict) else {}
    )
    dataset_stats = (
        payload.get("dataset_stats", {})
        if isinstance(payload.get("dataset_stats"), dict)
        else {}
    )
    creator = str(payload.get("creator", "LabManNIE"))

    total_drives = int(_safe_float(summary.get("total", len(rows)), len(rows)))
    anomalies = int(_safe_float(summary.get("anomalies", 0), 0.0))
    uncertain = int(_safe_float(summary.get("uncertain", 0), 0.0))
    fleet_score = _safe_float(summary.get("fleet_score", 0.0), 0.0)
    avg_conf = _safe_float(summary.get("avg_confidence", 0.0), 0.0)

    status_dist = _distribution_from_rows(rows)
    vendor_rates = _aggregate_failure_rate(rows, "Vendor")
    firmware_rates = _aggregate_failure_rate(rows, "Firmware_Version")

    top_risky = sorted(
        [r for r in rows if int(_safe_float(r.get("Prediction_Code", 0), 0.0)) != 0],
        key=lambda r: _safe_float(r.get("Confidence_Pct", 0.0), 0.0),
        reverse=True,
    )

    confidence_bands = {"0-20": 0, "20-40": 0, "40-60": 0, "60-80": 0, "80-100": 0}
    for row in rows:
        conf = _safe_float(row.get("Confidence_Pct", 0.0), 0.0)
        if conf < 20:
            confidence_bands["0-20"] += 1
        elif conf < 40:
            confidence_bands["20-40"] += 1
        elif conf < 60:
            confidence_bands["40-60"] += 1
        elif conf < 80:
            confidence_bands["60-80"] += 1
        else:
            confidence_bands["80-100"] += 1

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title="NVMe Detailed Fleet Report",
        author=creator,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleStyle",
        parent=styles["Title"],
        fontSize=24,
        textColor=colors.HexColor("#0A3558"),
        spaceAfter=10,
    )
    h1_style = ParagraphStyle(
        "HeadingOneStyle",
        parent=styles["Heading1"],
        fontSize=16,
        textColor=colors.HexColor("#0B4A78"),
        spaceBefore=4,
        spaceAfter=8,
    )
    body_style = ParagraphStyle(
        "BodyStyle",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=14,
        textColor=colors.HexColor("#253B50"),
    )
    note_style = ParagraphStyle(
        "NoteStyle",
        parent=body_style,
        fontSize=8.5,
        textColor=colors.HexColor("#52697E"),
    )

    def table_style(header_color: str = "#0B4A78") -> TableStyle:
        return TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_color)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#C8D8E8")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5FAFF")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )

    story = []
    section_count = 0

    # Page 1: Cover
    story.append(Paragraph("NVMe Fleet Health Intelligence Report", title_style))
    story.append(Paragraph("Enterprise Predictive Maintenance Dossier", h1_style))
    story.append(
        Paragraph(
            f"Prepared by <b>{creator}</b> on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}. "
            "This report consolidates ML inference outcomes, risk prioritization, telemetry diagnostics, "
            "and operational actions for production NVMe fleets.",
            body_style,
        )
    )
    story.append(Spacer(1, 10))
    cover_table = Table(
        [
            ["Total Drives", "Anomalies", "Uncertain", "Fleet Score", "Avg Confidence"],
            [str(total_drives), str(anomalies), str(uncertain), f"{fleet_score:.1f}%", f"{avg_conf:.1f}%"],
        ]
    )
    cover_table.setStyle(table_style("#0A3558"))
    story.append(cover_table)
    story.append(Spacer(1, 12))
    story.append(
        Paragraph(
            "Report Structure: Executive Summary, Model Performance, Class Distribution, "
            "Vendor/Firmware Risk, Top Anomalies, Confidence Bands, and Detailed Drive Inventory Appendix.",
            note_style,
        )
    )
    section_count += 1

    # Page 2: Executive Summary
    story.append(PageBreak())
    story.append(Paragraph("Executive Summary", h1_style))
    story.append(
        Paragraph(
            "The fleet inference run classifies drives into healthy and multiple failure categories "
            "with explainable confidence output. This section highlights high-level outcomes and risk exposure.",
            body_style,
        )
    )
    story.append(Spacer(1, 8))
    summary_table = Table(
        [["Status Label", "Drive Count"]]
        + [[label, str(count)] for label, count in status_dist.items()]
    )
    summary_table.setStyle(table_style("#0B4A78"))
    story.append(summary_table)
    section_count += 1

    # Page 3: Model Performance
    story.append(PageBreak())
    story.append(Paragraph("Model Performance and Governance", h1_style))
    performance_rows = [
        ["Metric", "Value"],
        ["Validation Accuracy", f"{_safe_float(metadata.get('accuracy', 0.0)):.2f}%"],
        ["Macro F1", f"{_safe_float(metadata.get('macro_f1', 0.0)):.2f}%"],
        ["Weighted F1", f"{_safe_float(metadata.get('weighted_f1', 0.0)):.2f}%"],
        ["Cross Validation Mean", f"{_safe_float(metadata.get('cv_mean', 0.0)):.2f}%"],
        ["Cross Validation Std", f"{_safe_float(metadata.get('cv_std', 0.0)):.2f}%"],
        ["Feature Count", str(len(metadata.get("features", [])))],
    ]
    perf_table = Table(performance_rows, colWidths=[220, 250])
    perf_table.setStyle(table_style("#0C6AAE"))
    story.append(perf_table)
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "Governance note: Rule-based override layers enforce thermal and power safety triggers "
            "to prevent silent false negatives in critical edge conditions.",
            note_style,
        )
    )
    section_count += 1

    # Page 4: Vendor Risk
    story.append(PageBreak())
    story.append(Paragraph("Vendor Risk Profile", h1_style))
    vendor_rows = [["Vendor", "Total", "Failures", "Failure Rate %"]]
    vendor_rows += [[name, str(total), str(fails), f"{rate:.2f}"] for name, total, fails, rate in vendor_rates[:35]]
    vendor_table = Table(vendor_rows, colWidths=[180, 90, 90, 110])
    vendor_table.setStyle(table_style("#0D7EBE"))
    story.append(vendor_table)
    section_count += 1

    # Page 5: Firmware Risk
    story.append(PageBreak())
    story.append(Paragraph("Firmware Reliability Profile", h1_style))
    firmware_rows = [["Firmware", "Total", "Failures", "Failure Rate %"]]
    firmware_rows += [
        [name, str(total), str(fails), f"{rate:.2f}"] for name, total, fails, rate in firmware_rates[:45]
    ]
    fw_table = Table(firmware_rows, colWidths=[180, 90, 90, 110])
    fw_table.setStyle(table_style("#0F86C2"))
    story.append(fw_table)
    section_count += 1

    # Page 6: Top anomalies
    story.append(PageBreak())
    story.append(Paragraph("Priority Anomaly Queue", h1_style))
    anomaly_rows = [["Drive ID", "Vendor", "Model", "Status", "Confidence %", "Temp C", "Life %"]]
    anomaly_rows += [
        [
            str(r.get("Drive_ID", "-")),
            str(r.get("Vendor", "-")),
            str(r.get("Model", "-")),
            str(r.get("Predicted_Status", "-")),
            f"{_safe_float(r.get('Confidence_Pct', 0.0)):.1f}",
            f"{_safe_float(r.get('Temperature_C', 0.0)):.1f}",
            f"{_safe_float(r.get('Percent_Life_Used', 0.0)):.1f}",
        ]
        for r in top_risky[:65]
    ]
    anomaly_table = Table(anomaly_rows, colWidths=[90, 70, 80, 130, 70, 50, 50])
    anomaly_table.setStyle(table_style("#D0642F"))
    story.append(anomaly_table)
    section_count += 1

    # Page 7: Confidence analysis
    story.append(PageBreak())
    story.append(Paragraph("Confidence Band Analysis", h1_style))
    conf_rows = [["Band", "Drive Count"]] + [[band, str(count)] for band, count in confidence_bands.items()]
    conf_table = Table(conf_rows, colWidths=[220, 250])
    conf_table.setStyle(table_style("#0E986C"))
    story.append(conf_table)
    story.append(Spacer(1, 8))
    story.append(
        Paragraph(
            "Higher density in the 80-100 band indicates strong classifier certainty for the observed telemetry window. "
            "Rows under 60 confidence should be considered for accelerated telemetry refresh and manual verification.",
            body_style,
        )
    )
    section_count += 1

    # Page 8: Dataset intelligence
    story.append(PageBreak())
    story.append(Paragraph("Dataset Intelligence Snapshot", h1_style))
    top_corr = dataset_stats.get("top_correlations", {}) if isinstance(dataset_stats, dict) else {}
    corr_rows = [["Feature", "Correlation"]] + [
        [str(name), f"{_safe_float(value):.3f}"] for name, value in list(top_corr.items())[:18]
    ]
    corr_table = Table(corr_rows, colWidths=[280, 190])
    corr_table.setStyle(table_style("#0A5F93"))
    story.append(corr_table)
    section_count += 1

    # Detailed inventory pages
    inventory_chunk = 28
    detail_rows = rows[:1200]
    for page_idx, start in enumerate(range(0, len(detail_rows), inventory_chunk), start=1):
        chunk = detail_rows[start : start + inventory_chunk]
        if not chunk:
            continue
        story.append(PageBreak())
        story.append(Paragraph(f"Detailed Drive Inventory (Part {page_idx})", h1_style))
        table_data = [[
            "Drive ID",
            "Vendor",
            "Model",
            "Firmware",
            "Status",
            "Confidence %",
            "Temp C",
            "Life %",
            "Media Errors",
        ]]
        table_data += [
            [
                str(r.get("Drive_ID", "-")),
                str(r.get("Vendor", "-")),
                str(r.get("Model", "-")),
                str(r.get("Firmware_Version", "-")),
                str(r.get("Predicted_Status", "-")),
                f"{_safe_float(r.get('Confidence_Pct', 0.0)):.1f}",
                f"{_safe_float(r.get('Temperature_C', 0.0)):.1f}",
                f"{_safe_float(r.get('Percent_Life_Used', 0.0)):.1f}",
                str(int(_safe_float(r.get("Media_Errors", 0.0), 0.0))),
            ]
            for r in chunk
        ]
        detail_table = Table(
            table_data,
            colWidths=[72, 52, 62, 55, 95, 48, 42, 42, 52],
        )
        detail_table.setStyle(table_style("#365E7A"))
        story.append(detail_table)
        section_count += 1
        if section_count >= 20:
            break

    # Ensure report has at least 10 sections/pages.
    appendix_index = 1
    while section_count < 10:
        story.append(PageBreak())
        story.append(Paragraph(f"Appendix {appendix_index}: Methodology Notes", h1_style))
        story.append(
            Paragraph(
                "This appendix page is included to preserve consistent long-form report structure. "
                "Recommended follow-up: compare this report with prior fleet snapshots to identify temporal drift "
                "in wear and error-density signatures.",
                body_style,
            )
        )
        section_count += 1
        appendix_index += 1

    doc.build(story)
    buffer.seek(0)
    return buffer.read()


@app.route("/")
def index():
    legacy_frontend = BASE_DIR / "index.html"
    if legacy_frontend.exists():
        return send_from_directory(BASE_DIR, "index.html")
    return jsonify(
        {
            "service": "NVMe Health Core API",
            "status": "ok",
            "health_endpoint": "/api/health",
        }
    )


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify(
        {
            "ready": MODEL_READY,
            "error": LOAD_ERROR,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
    )


@app.route("/api/metadata", methods=["GET"])
def get_metadata():
    return jsonify(
        {
            "accuracy": float(METADATA.get("accuracy", 0)),
            "macro_f1": float(METADATA.get("macro_f1", 0)),
            "weighted_f1": float(METADATA.get("weighted_f1", 0)),
            "cv_mean": float(
                METADATA.get("cv_accuracy_mean", METADATA.get("cv_mean", 0))
            ),
            "cv_std": float(
                METADATA.get("cv_accuracy_std", METADATA.get("cv_std", 0))
            ),
            "cv_macro_f1_mean": float(METADATA.get("cv_macro_f1_mean", 0)),
            "cv_macro_f1_std": float(METADATA.get("cv_macro_f1_std", 0)),
            "features": _feature_cols(),
            "numeric_input_cols": _numeric_input_cols(),
            "categorical_cols": _categorical_cols(),
            "feature_importances": METADATA.get("feature_importances", {}),
            "class_labels": METADATA.get("class_labels", {}),
            "vendor_options": METADATA.get("vendor_options")
            or list(ENCODERS.get("Vendor", []).classes_ if ENCODERS.get("Vendor") else []),
            "model_options": METADATA.get("model_options")
            or list(ENCODERS.get("Model", []).classes_ if ENCODERS.get("Model") else []),
            "fw_options": METADATA.get("fw_options")
            or list(
                ENCODERS.get("Firmware_Version", []).classes_
                if ENCODERS.get("Firmware_Version")
                else []
            ),
            "generated_at_utc": METADATA.get("generated_at_utc"),
        }
    )


@app.route("/api/predict/single", methods=["POST"])
def predict_single():
    _ensure_model_ready()
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _safe_json_error("Request body must be a JSON object.")

    df = pd.DataFrame([payload])
    result = predict_pipeline(df)[0]
    return jsonify(result)


@app.route("/api/predict/batch", methods=["POST"])
@app.route("/api/predict/batch/csv", methods=["POST"])
def predict_batch_csv():
    _ensure_model_ready()

    if "file" not in request.files:
        return _safe_json_error("No file uploaded. Use form-data key 'file'.")

    file = request.files["file"]
    if not file or not file.filename:
        return _safe_json_error("Uploaded file is empty.")

    start_time = time.time()
    try:
        df = pd.read_csv(file)
    except Exception as exc:
        return _safe_json_error(f"Invalid CSV file: {exc}")

    if df.empty:
        return _safe_json_error("Uploaded CSV has no rows.")

    original_df = df.copy()
    predictions = predict_pipeline(df)

    results_out: List[Dict[str, object]] = []
    anomalies = 0
    uncertain = 0
    status_counts: Dict[str, int] = {}
    confidences: List[float] = []

    for idx, pred in enumerate(predictions):
        confidence = float(pred["confidence"])
        confidences.append(confidence)

        if int(pred["prediction"]) != 0:
            anomalies += 1
        if confidence < 50:
            uncertain += 1

        label = str(pred["label"])
        status_counts[label] = status_counts.get(label, 0) + 1

        row_dict = original_df.iloc[idx].fillna("").to_dict()
        row_dict.update(
            {
                "Prediction_Code": int(pred["prediction"]),
                "Predicted_Status": pred["label"],
                "Color": pred["color"],
                "Pattern": pred["pattern"],
                "Confidence_Pct": round(confidence, 1),
                "mode2_score": pred["mode2_score"],
                "mode3_score": pred["mode3_score"],
            }
        )
        results_out.append(row_dict)

    total = len(results_out)
    fleet_score = round(((total - anomalies) / total) * 100.0, 1) if total > 0 else 0.0

    return jsonify(
        {
            "results": results_out,
            "summary": {
                "total": total,
                "anomalies": anomalies,
                "uncertain": uncertain,
                "fleet_score": fleet_score,
                "avg_confidence": round(float(np.mean(confidences)), 1),
                "status_distribution": status_counts,
                "elapsed_s": round(time.time() - start_time, 2),
            },
        }
    )


@app.route("/api/report/pdf", methods=["POST"])
def build_report_pdf():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _safe_json_error("Request body must be a JSON object.")

    try:
        pdf_bytes = _build_pdf_report(payload)
    except ValueError as exc:
        return _safe_json_error(str(exc), 400)
    except RuntimeError as exc:
        return _safe_json_error(str(exc), 500)
    except Exception as exc:  # pragma: no cover
        return _safe_json_error(f"Failed to generate report: {exc}", 500)

    filename = f"nvme_detailed_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=filename,
    )


@app.route("/api/dataset/stats", methods=["GET"])
def get_dataset_stats():
    dataset_path = _dataset_path()
    if not dataset_path:
        return _safe_json_error("Dataset CSV not found on server.", 404)

    try:
        df = pd.read_csv(dataset_path)
    except Exception as exc:
        return _safe_json_error(f"Could not read dataset: {exc}", 500)

    if df.empty:
        return _safe_json_error("Dataset is empty.", 500)

    target_col = "Failure_Mode"
    if target_col not in df.columns:
        return _safe_json_error("Dataset missing Failure_Mode column.", 500)

    numeric_df = df.select_dtypes(include=[np.number]).copy()
    if target_col not in numeric_df.columns:
        numeric_df[target_col] = pd.to_numeric(df[target_col], errors="coerce")

    total_drives = int(len(df))
    failure_count = int((df[target_col] != 0).sum())
    healthy_count = int((df[target_col] == 0).sum())
    failure_rate = round((failure_count / total_drives) * 100.0, 2)

    correlations = numeric_df.corr(numeric_only=True).get(target_col, pd.Series(dtype=float))
    top_correlations = (
        correlations.drop(labels=[target_col], errors="ignore")
        .dropna()
        .sort_values(key=lambda s: s.abs(), ascending=False)
        .head(12)
        .round(3)
        .to_dict()
    )

    histogram_data = {}
    for col in ["Percent_Life_Used", "Temperature_C", "Media_Errors", "Power_On_Hours"]:
        if col in numeric_df.columns:
            counts, bins = np.histogram(numeric_df[col].dropna(), bins=16)
            histogram_data[col] = {
                "counts": counts.astype(int).tolist(),
                "bins": np.round(bins, 2).tolist(),
            }

    vendor_stats = []
    if "Vendor" in df.columns:
        vendor_stats_df = (
            df.groupby("Vendor", dropna=False)
            .agg(
                total=("Vendor", "size"),
                failures=(target_col, lambda x: int((x != 0).sum())),
            )
            .reset_index()
        )
        vendor_stats_df["failure_rate"] = (
            vendor_stats_df["failures"] / vendor_stats_df["total"] * 100.0
        ).round(2)
        vendor_stats = vendor_stats_df.sort_values(
            by=["failure_rate", "total"], ascending=[False, False]
        ).to_dict(orient="records")

    firmware_stats = []
    if "Firmware_Version" in df.columns:
        firmware_df = (
            df.groupby("Firmware_Version", dropna=False)
            .agg(
                total=("Firmware_Version", "size"),
                failures=(target_col, lambda x: int((x != 0).sum())),
            )
            .reset_index()
        )
        firmware_df["failure_rate"] = (
            firmware_df["failures"] / firmware_df["total"] * 100.0
        ).round(2)
        firmware_stats = firmware_df.sort_values(
            by=["failure_rate", "total"], ascending=[False, False]
        ).to_dict(orient="records")

    pattern_averages = (
        numeric_df.groupby(target_col, dropna=False).mean(numeric_only=True).round(3)
    )
    overall_stats = numeric_df.describe(include="all").round(3).to_dict()

    return jsonify(
        {
            "total_drives": total_drives,
            "healthy_count": healthy_count,
            "failure_count": failure_count,
            "failure_rate": failure_rate,
            "failure_distribution": df[target_col].value_counts().sort_index().to_dict(),
            "top_correlations": top_correlations,
            "histogram_data": histogram_data,
            "vendor_stats": vendor_stats,
            "firmware_stats": firmware_stats,
            "pattern_averages": pattern_averages.to_dict(orient="index"),
            "overall_stats": overall_stats,
            "numeric_cols": list(numeric_df.columns),
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )


@app.errorhandler(404)
def not_found(_):
    return jsonify({"error": "Endpoint not found"}), 404


@app.errorhandler(Exception)
def handle_exception(exc):  # pragma: no cover
    if isinstance(exc, RuntimeError):
        return jsonify({"error": str(exc)}), 500
    return jsonify({"error": f"Unexpected server error: {exc}"}), 500


if __name__ == "__main__":
    debug = os.environ.get("NVME_DEBUG", "0") == "1"
    print("[server] starting NVMe Health Core API")
    print("[server] dashboard: http://127.0.0.1:5000/")
    app.run(host="127.0.0.1", port=5000, debug=debug)

