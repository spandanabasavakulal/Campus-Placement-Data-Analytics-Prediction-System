"""Data loading, validation, and leak-free preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATHS = [
    PROJECT_ROOT / "data" / "Placement_Data_Full_Class.csv",
    PROJECT_ROOT / "data" / "campus_recruitment.csv",
]

NUMERICAL_FEATURES: list[str] = [
    "ssc_p",
    "hsc_p",
    "degree_p",
    "etest_p",
    "mba_p",
]

CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "ssc_b",
    "hsc_b",
    "hsc_s",
    "degree_t",
    "workex",
    "specialisation",
]

ALL_MODEL_FEATURES: list[str] = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN: str = "status"
POSITIVE_CLASS: str = "Placed"
NEGATIVE_CLASS: str = "Not Placed"
EXCLUDED_COLUMNS: list[str] = ["sl_no", "salary"]

FEATURE_LABELS: dict[str, str] = {
    "gender": "Gender",
    "ssc_p": "10th (SSC) Percentage",
    "ssc_b": "10th (SSC) Board",
    "hsc_p": "12th (HSC) Percentage",
    "hsc_b": "12th (HSC) Board",
    "hsc_s": "12th (HSC) Stream",
    "degree_p": "Degree Percentage",
    "degree_t": "Degree Type",
    "workex": "Work Experience",
    "etest_p": "Employability Test Percentage",
    "specialisation": "MBA Specialization",
    "mba_p": "MBA Percentage",
    "salary": "Salary (INR/year)",
    "status": "Placement Status",
}


def resolve_data_path(data_path: str | Path | None = None) -> Path:
    """Resolve the dataset CSV path or raise a clear FileNotFoundError."""
    if data_path is not None:
        path = Path(data_path)
        if path.exists():
            return path
        raise FileNotFoundError(f"Dataset not found at: {path}")

    for candidate in DEFAULT_DATA_PATHS:
        if candidate.exists():
            return candidate

    searched = ", ".join(str(p) for p in DEFAULT_DATA_PATHS)
    raise FileNotFoundError(
        f"Campus placement dataset not found. Searched: {searched}. "
        "Please download Placement_Data_Full_Class.csv from Kaggle and place it in data/."
    )


def load_dataset(data_path: str | Path | None = None) -> pd.DataFrame:
    """Load the dataset, validate required columns, and drop exact duplicates."""
    path = resolve_data_path(data_path)
    df = pd.read_csv(path)

    required_cols = set(ALL_MODEL_FEATURES + [TARGET_COLUMN])
    missing_cols = sorted(required_cols - set(df.columns))
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    # Remove exact duplicate records if present (dataset has 0, kept for robustness)
    df = df.drop_duplicates().reset_index(drop=True)
    return df


def prepare_features_and_target(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate input features (X) and binary target (y), excluding ID and leakage columns."""
    X = df[ALL_MODEL_FEATURES].copy()
    y = (df[TARGET_COLUMN] == POSITIVE_CLASS).astype(int)
    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform stratified train-test split to preserve target class balance."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def build_preprocessor(
    scale_numerical: bool = True,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer for numerical and categorical features."""
    cat_cols = categorical_features if categorical_features is not None else CATEGORICAL_FEATURES
    num_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numerical:
        num_steps.append(("scaler", StandardScaler()))

    num_pipeline = Pipeline(steps=num_steps)

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    drop="if_binary",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, NUMERICAL_FEATURES),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def detect_outliers_iqr(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Detect outliers using the 1.5*IQR rule for numerical columns."""
    cols = columns or NUMERICAL_FEATURES + (["salary"] if "salary" in df.columns else [])
    rows = []
    for col in cols:
        series = df[col].dropna()
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = series[(series < lower) | (series > upper)]
        rows.append(
            {
                "column": col,
                "label": FEATURE_LABELS.get(col, col),
                "q1": round(q1, 2),
                "q3": round(q3, 2),
                "iqr": round(iqr, 2),
                "lower_bound": round(lower, 2),
                "upper_bound": round(upper, 2),
                "outlier_count": int(len(outliers)),
                "outlier_pct": round(len(outliers) / len(series) * 100, 2) if len(series) else 0.0,
            }
        )
    return pd.DataFrame(rows)


def get_dataset_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core dataset metrics for reporting and dashboard KPIs."""
    total_records = int(len(df))
    placed_df = df[df[TARGET_COLUMN] == POSITIVE_CLASS]
    not_placed_df = df[df[TARGET_COLUMN] == NEGATIVE_CLASS]

    placed_count = int(len(placed_df))
    not_placed_count = int(len(not_placed_df))
    placement_rate = round((placed_count / total_records) * 100, 2) if total_records else 0.0

    placed_salaries = placed_df["salary"].dropna() if "salary" in df.columns else pd.Series(dtype=float)

    return {
        "total_records": total_records,
        "num_columns": int(df.shape[1]),
        "placed_count": placed_count,
        "not_placed_count": not_placed_count,
        "placement_rate": placement_rate,
        "avg_salary": float(placed_salaries.mean()) if len(placed_salaries) else 0.0,
        "median_salary": float(placed_salaries.median()) if len(placed_salaries) else 0.0,
        "min_salary": float(placed_salaries.min()) if len(placed_salaries) else 0.0,
        "max_salary": float(placed_salaries.max()) if len(placed_salaries) else 0.0,
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_values": df.isnull().sum().to_dict(),
    }


if __name__ == "__main__":
    raw_df = load_dataset()
    X_all, y_all = prepare_features_and_target(raw_df)
    X_train, X_test, y_train, y_test = split_data(X_all, y_all)

    preprocessor = build_preprocessor(scale_numerical=True)
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    print("Dataset shape:", raw_df.shape)
    print("Train shape:", X_train.shape, "-> transformed:", X_train_t.shape)
    print("Test shape:", X_test.shape, "-> transformed:", X_test_t.shape)
    print("Train target rate:", round(y_train.mean() * 100, 2), "%")
    print("Test target rate:", round(y_test.mean() * 100, 2), "%")
    print("Transformed feature names:", list(preprocessor.get_feature_names_out()))
    print("\nIQR Outlier Summary:")
    print(detect_outliers_iqr(raw_df).to_string(index=False))
