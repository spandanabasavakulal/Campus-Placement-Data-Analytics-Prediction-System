"""Prediction interface using the persisted Scikit-learn pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.data_preprocessing import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_LABELS,
    NUMERICAL_FEATURES,
    POSITIVE_CLASS,
    load_dataset,
)
from src.model_training import BEST_MODEL_PATH, METRICS_PATH


def load_trained_model(model_path: str | Path | None = None) -> Any:
    """Load the persisted Joblib pipeline."""
    path = Path(model_path) if model_path is not None else BEST_MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run `python -m src.model_training` first."
        )
    return joblib.load(path)


def load_model_metrics(metrics_path: str | Path | None = None) -> dict[str, Any]:
    """Load saved model comparison metrics JSON."""
    path = Path(metrics_path) if metrics_path is not None else METRICS_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Model metrics not found at {path}. Run `python -m src.model_training` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_student_input(student_input: dict[str, Any], df_ref: pd.DataFrame) -> None:
    """Validate presence, numeric bounds (0-100), and valid categories for student input."""
    missing = [f for f in ALL_MODEL_FEATURES if f not in student_input or student_input[f] is None]
    if missing:
        raise ValueError(f"Missing required student attributes: {missing}")

    for col in NUMERICAL_FEATURES:
        try:
            val = float(student_input[col])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid numeric value for '{col}': {student_input[col]}") from exc
        if not (0.0 <= val <= 100.0):
            raise ValueError(f"'{col}' must be between 0 and 100 (got {val}).")

    for col in CATEGORICAL_FEATURES:
        allowed = sorted(df_ref[col].dropna().unique().tolist())
        if student_input[col] not in allowed:
            raise ValueError(f"Invalid value '{student_input[col]}' for '{col}'. Allowed: {allowed}")


def predict_placement(
    student_input: dict[str, Any],
    model: Any | None = None,
    reference_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Predict placement outcome and confidence for a single student record."""
    df_ref = reference_df if reference_df is not None else load_dataset()
    _validate_student_input(student_input, df_ref)

    pipeline = model if model is not None else load_trained_model()
    input_df = pd.DataFrame([{feat: student_input[feat] for feat in ALL_MODEL_FEATURES}])

    pred_class = int(pipeline.predict(input_df)[0])
    status_label = "Placed" if pred_class == 1 else "Not Placed"

    placed_prob: float | None = None
    not_placed_prob: float | None = None
    confidence: float | None = None

    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(input_df)[0]
        not_placed_prob = round(float(probs[0]) * 100, 2)
        placed_prob = round(float(probs[1]) * 100, 2)
        confidence = round(float(max(probs)) * 100, 2)

    interpretation = _build_interpretation(student_input, status_label, df_ref)

    return {
        "predicted_class": pred_class,
        "predicted_status": status_label,
        "placed_probability": placed_prob,
        "not_placed_probability": not_placed_prob,
        "confidence": confidence,
        "interpretation": interpretation,
    }


def _build_interpretation(
    student_input: dict[str, Any],
    predicted_status: str,
    df_ref: pd.DataFrame,
) -> list[str]:
    """Compare student attributes against historical placed averages to explain the estimate."""
    placed_df = df_ref[df_ref["status"] == "Placed"]
    notes: list[str] = []

    for col in ["ssc_p", "hsc_p", "degree_p", "etest_p", "mba_p"]:
        val = float(student_input[col])
        placed_mean = float(placed_df[col].mean())
        label = FEATURE_LABELS.get(col, col)
        diff = val - placed_mean
        if diff >= 3:
            notes.append(f"**{label}** ({val:.1f}%) is above the historical placed average ({placed_mean:.1f}%).")
        elif diff <= -3:
            notes.append(f"**{label}** ({val:.1f}%) is below the historical placed average ({placed_mean:.1f}%).")
        else:
            notes.append(f"**{label}** ({val:.1f}%) is close to the historical placed average ({placed_mean:.1f}%).")

    workex_val = student_input["workex"]
    workex_sub = df_ref[df_ref["workex"] == workex_val]
    workex_rate = (workex_sub["status"] == POSITIVE_CLASS).mean() * 100 if len(workex_sub) else 0.0
    notes.append(
        f"**Work Experience ({workex_val}):** Historically associated with a {workex_rate:.1f}% placement rate in this dataset."
    )

    spec_val = student_input["specialisation"]
    spec_sub = df_ref[df_ref["specialisation"] == spec_val]
    spec_rate = (spec_sub["status"] == POSITIVE_CLASS).mean() * 100 if len(spec_sub) else 0.0
    notes.append(
        f"**MBA Specialization ({spec_val}):** Historically associated with a {spec_rate:.1f}% placement rate."
    )

    notes.append(
        f"_Note: '{predicted_status}' is a statistical estimate learned from 215 historical records and does not guarantee actual placement._"
    )
    return notes


if __name__ == "__main__":
    sample_student = {
        "gender": "M",
        "ssc_p": 75.0,
        "ssc_b": "Central",
        "hsc_p": 74.0,
        "hsc_b": "Central",
        "hsc_s": "Commerce",
        "degree_p": 70.0,
        "degree_t": "Comm&Mgmt",
        "workex": "Yes",
        "etest_p": 78.0,
        "specialisation": "Mkt&Fin",
        "mba_p": 65.0,
    }
    res = predict_placement(sample_student)
    print("Prediction Result:", {k: v for k, v in res.items() if k != "interpretation"})
    for line in res["interpretation"]:
        print(" -", line)
