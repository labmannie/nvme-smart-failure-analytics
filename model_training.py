from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from imblearn.combine import SMOTETomek
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder


RANDOM_STATE = 42
UNKNOWN_TOKEN = "__UNKNOWN__"

# Keeps joblib from probing unavailable CPU topology in restricted environments.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

TARGET_COL = "Failure_Mode"

CATEGORICAL_COLS = ["Vendor", "Model", "Firmware_Version"]
NUMERIC_INPUT_COLS = [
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

ENGINEERED_FEATURES = [
    "Power_Cycle_Stress",
    "Error_Density",
    "Error_to_Age_Ratio",
    "Thermal_Stress_Index",
    "Write_Read_Error_Ratio",
]

FEATURES = (
    NUMERIC_INPUT_COLS
    + [f"{col}_enc" for col in CATEGORICAL_COLS]
    + ENGINEERED_FEATURES
)

DEFAULT_DATASET_PATH = Path("NVMe_Drive_Failure_Dataset.csv")
MODEL_PATH = Path("nvme_model.pkl")
ENCODER_PATH = Path("nvme_encoders.pkl")
METADATA_PATH = Path("model_metadata.json")

TRAINING_PROFILES = {
    "quick": {
        "n_estimators": 180,
        "max_depth": 14,
        "min_samples_leaf": 3,
        "cv_folds": 3,
        "cv_sample_frac": 0.45,
    },
    "balanced": {
        "n_estimators": 260,
        "max_depth": 16,
        "min_samples_leaf": 2,
        "cv_folds": 3,
        "cv_sample_frac": 0.60,
    },
    "full": {
        "n_estimators": 360,
        "max_depth": 18,
        "min_samples_leaf": 2,
        "cv_folds": 5,
        "cv_sample_frac": 1.00,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train NVMe failure prediction model and export production artifacts."
    )
    parser.add_argument(
        "--dataset",
        default=str(DEFAULT_DATASET_PATH),
        help="Path to source dataset CSV.",
    )
    parser.add_argument(
        "--profile",
        choices=sorted(TRAINING_PROFILES.keys()),
        default="balanced",
        help="Training profile. quick is fastest; full is most exhaustive.",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=None,
        help="Override CV folds. If omitted, profile default is used.",
    )
    parser.add_argument(
        "--cv-sample-frac",
        type=float,
        default=None,
        help="Override CV sample fraction (0.1-1.0). Smaller is faster.",
    )
    parser.add_argument(
        "--max-cv-rows",
        type=int,
        default=6000,
        help="Max rows used for CV evaluation (default: 6000).",
    )
    parser.add_argument(
        "--skip-cv",
        action="store_true",
        help="Skip cross-validation for fastest training runs.",
    )
    return parser.parse_args()


def load_dataset(dataset_path: Path) -> pd.DataFrame:
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}. Place the CSV in the project root "
            "or pass --dataset with a valid path."
        )
    df = pd.read_csv(dataset_path)
    if df.empty:
        raise ValueError("Dataset is empty. Training aborted.")
    return df


def validate_schema(df: pd.DataFrame) -> None:
    required_cols = set(NUMERIC_INPUT_COLS + CATEGORICAL_COLS + [TARGET_COL])
    missing = sorted(required_cols - set(df.columns))
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    if df[TARGET_COL].isna().any():
        raise ValueError(f"Target column '{TARGET_COL}' contains missing values.")

    target_values = sorted(df[TARGET_COL].dropna().unique().tolist())
    if len(target_values) < 2:
        raise ValueError(
            f"Target column '{TARGET_COL}' must contain at least two classes; got {target_values}."
        )


def fit_label_encoders(df: pd.DataFrame) -> Dict[str, LabelEncoder]:
    encoders: Dict[str, LabelEncoder] = {}
    for col in CATEGORICAL_COLS:
        values = df[col].fillna(UNKNOWN_TOKEN).astype(str)
        if UNKNOWN_TOKEN not in values.values:
            values = pd.concat([values, pd.Series([UNKNOWN_TOKEN])], ignore_index=True)
        le = LabelEncoder()
        le.fit(values)
        encoders[col] = le
    return encoders


def _encode_with_unknown(series: pd.Series, encoder: LabelEncoder) -> np.ndarray:
    values = series.fillna(UNKNOWN_TOKEN).astype(str)
    known_mask = values.isin(encoder.classes_)
    values = values.where(known_mask, UNKNOWN_TOKEN)
    return encoder.transform(values)


def build_feature_frame(
    raw_df: pd.DataFrame, encoders: Dict[str, LabelEncoder]
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    df = raw_df.copy()

    # Coerce numeric telemetry safely and fill missing values with column medians.
    for col in NUMERIC_INPUT_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    medians = df[NUMERIC_INPUT_COLS].median(numeric_only=True).fillna(0.0).to_dict()
    for col in NUMERIC_INPUT_COLS:
        df[col] = df[col].fillna(medians[col])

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
        df[col] = df[col].clip(lower=0)

    for col in CATEGORICAL_COLS:
        df[f"{col}_enc"] = _encode_with_unknown(df[col], encoders[col])

    power_on = df["Power_On_Hours"] + 1.0
    read_rate = df["Read_Error_Rate"]
    write_rate = df["Write_Error_Rate"]

    df["Power_Cycle_Stress"] = df["Unsafe_Shutdowns"] / power_on
    df["Error_Density"] = df["Media_Errors"] / power_on
    df["Error_to_Age_Ratio"] = (df["Media_Errors"] + read_rate + write_rate) / (
        df["Percent_Life_Used"] + 1.0
    )
    df["Thermal_Stress_Index"] = (
        (df["Temperature_C"] - 25.0).clip(lower=0.0) * (df["Percent_Life_Used"] / 100.0)
    )
    df["Write_Read_Error_Ratio"] = (write_rate + 1.0) / (read_rate + 1.0)

    return df[FEATURES], medians


def build_model(
    *,
    n_estimators: int,
    max_depth: int,
    min_samples_leaf: int,
) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def evaluate_model(
    model: RandomForestClassifier, X_test: pd.DataFrame, y_test: pd.Series
) -> Dict[str, object]:
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    macro_f1 = f1_score(y_test, preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_test, preds, average="weighted", zero_division=0)
    report = classification_report(y_test, preds, zero_division=0)
    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "report": report,
    }


def run_cross_validation(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    cv_folds: int,
    cv_sample_frac: float,
    max_cv_rows: int,
    model_params: Dict[str, int],
) -> Tuple[float, float, float, float]:
    cv_sample_frac = max(0.10, min(1.00, cv_sample_frac))

    X_cv = X
    y_cv = y
    if cv_sample_frac < 1.0:
        _, X_cv, _, y_cv = train_test_split(
            X,
            y,
            test_size=cv_sample_frac,
            random_state=RANDOM_STATE,
            stratify=y,
        )

    if max_cv_rows > 0 and len(X_cv) > max_cv_rows:
        _, X_cv, _, y_cv = train_test_split(
            X_cv,
            y_cv,
            test_size=max_cv_rows,
            random_state=RANDOM_STATE,
            stratify=y_cv,
        )

    cv_folds = max(2, min(cv_folds, 8))
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    cv_pipeline = ImbPipeline(
        steps=[
            ("sampler", SMOTETomek(random_state=RANDOM_STATE)),
            ("model", build_model(**model_params)),
        ]
    )
    acc_scores = cross_val_score(
        cv_pipeline, X_cv, y_cv, cv=cv, scoring="accuracy", n_jobs=1
    )
    f1_scores = cross_val_score(
        cv_pipeline, X_cv, y_cv, cv=cv, scoring="f1_macro", n_jobs=1
    )
    return (
        float(acc_scores.mean()),
        float(acc_scores.std()),
        float(f1_scores.mean()),
        float(f1_scores.std()),
    )


def class_label_map(classes: List[int]) -> Dict[str, str]:
    labels = {
        0: "Healthy",
        1: "Wear-Out Failure",
        2: "Thermal Failure (Rule-Based)",
        3: "Power Failure (Rule-Based)",
        4: "Controller/Firmware Failure",
        5: "Early-Life Failure",
    }
    mapping: Dict[str, str] = {}
    for cls in classes:
        mapping[str(cls)] = labels.get(cls, f"Class {cls}")
    if "2" not in mapping:
        mapping["2"] = labels[2]
    if "3" not in mapping:
        mapping["3"] = labels[3]
    return mapping


def save_artifacts(
    model: RandomForestClassifier,
    encoders: Dict[str, LabelEncoder],
    metadata: Dict[str, object],
) -> None:
    joblib.dump(model, MODEL_PATH)
    joblib.dump(encoders, ENCODER_PATH)
    with METADATA_PATH.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def main() -> None:
    args = parse_args()
    dataset_path = Path(args.dataset)
    run_started = time.perf_counter()

    profile_config = TRAINING_PROFILES[args.profile].copy()
    cv_folds = int(args.cv_folds or profile_config["cv_folds"])
    cv_sample_frac = float(args.cv_sample_frac or profile_config["cv_sample_frac"])
    model_params = {
        "n_estimators": int(profile_config["n_estimators"]),
        "max_depth": int(profile_config["max_depth"]),
        "min_samples_leaf": int(profile_config["min_samples_leaf"]),
    }

    print(f"[train] loading dataset from: {dataset_path}")
    print(f"[train] profile: {args.profile}")
    print(
        f"[train] model params: trees={model_params['n_estimators']}, "
        f"depth={model_params['max_depth']}, min_leaf={model_params['min_samples_leaf']}"
    )
    df = load_dataset(dataset_path)
    validate_schema(df)

    encoders = fit_label_encoders(df)
    X, numeric_medians = build_feature_frame(df, encoders)
    y = pd.to_numeric(df[TARGET_COL], errors="coerce").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    sampler = SMOTETomek(random_state=RANDOM_STATE)
    X_train_bal, y_train_bal = sampler.fit_resample(X_train, y_train)

    model = build_model(**model_params)
    model.fit(X_train_bal, y_train_bal)

    evaluation = evaluate_model(model, X_test, y_test)
    if args.skip_cv:
        cv_acc_mean, cv_acc_std, cv_f1_mean, cv_f1_std = (0.0, 0.0, 0.0, 0.0)
        print("[train] cross-validation skipped (--skip-cv enabled)")
    else:
        print(
            f"[train] running CV: folds={cv_folds}, sample_frac={cv_sample_frac:.2f}, "
            f"max_rows={args.max_cv_rows}"
        )
        cv_acc_mean, cv_acc_std, cv_f1_mean, cv_f1_std = run_cross_validation(
            X,
            y,
            cv_folds=cv_folds,
            cv_sample_frac=cv_sample_frac,
            max_cv_rows=args.max_cv_rows,
            model_params=model_params,
        )

    importances = dict(zip(FEATURES, np.round(model.feature_importances_, 6)))

    metadata: Dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(dataset_path),
        "dataset_rows": int(df.shape[0]),
        "dataset_cols": int(df.shape[1]),
        "target_column": TARGET_COL,
        "training_profile": args.profile,
        "cv_folds": cv_folds if not args.skip_cv else 0,
        "cv_sample_frac": round(cv_sample_frac if not args.skip_cv else 0.0, 2),
        "max_cv_rows": int(args.max_cv_rows if not args.skip_cv else 0),
        "features": FEATURES,
        "numeric_input_cols": NUMERIC_INPUT_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "engineered_features": ENGINEERED_FEATURES,
        "encoding_unknown_token": UNKNOWN_TOKEN,
        "numeric_medians": {k: float(v) for k, v in numeric_medians.items()},
        "accuracy": round(float(evaluation["accuracy"]) * 100.0, 2),
        "macro_f1": round(float(evaluation["macro_f1"]) * 100.0, 2),
        "weighted_f1": round(float(evaluation["weighted_f1"]) * 100.0, 2),
        "cv_accuracy_mean": round(cv_acc_mean * 100.0, 2),
        "cv_accuracy_std": round(cv_acc_std * 100.0, 2),
        "cv_macro_f1_mean": round(cv_f1_mean * 100.0, 2),
        "cv_macro_f1_std": round(cv_f1_std * 100.0, 2),
        "feature_importances": importances,
        "class_labels": class_label_map(sorted(set(y.tolist()))),
        "vendor_options": sorted(encoders["Vendor"].classes_.tolist()),
        "model_options": sorted(encoders["Model"].classes_.tolist()),
        "fw_options": sorted(encoders["Firmware_Version"].classes_.tolist()),
        "training_runtime_seconds": round(time.perf_counter() - run_started, 2),
    }

    save_artifacts(model, encoders, metadata)

    print("[train] model training complete")
    print(f"[train] test accuracy: {metadata['accuracy']}%")
    print(f"[train] test macro f1: {metadata['macro_f1']}%")
    print(
        "[train] cv accuracy: "
        f"{metadata['cv_accuracy_mean']}% +/- {metadata['cv_accuracy_std']}%"
    )
    print(
        "[train] cv macro f1: "
        f"{metadata['cv_macro_f1_mean']}% +/- {metadata['cv_macro_f1_std']}%"
    )
    print("[train] classification report:")
    print(evaluation["report"])
    print(
        "[train] saved artifacts: "
        f"{MODEL_PATH.name}, {ENCODER_PATH.name}, {METADATA_PATH.name}"
    )
    print(f"[train] runtime: {metadata['training_runtime_seconds']} seconds")


if __name__ == "__main__":
    main()
