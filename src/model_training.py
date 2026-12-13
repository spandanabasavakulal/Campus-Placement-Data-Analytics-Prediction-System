"""Model training, stratified cross-validation, evaluation, and Joblib persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.data_preprocessing import (
    ALL_MODEL_FEATURES,
    build_preprocessor,
    load_dataset,
    prepare_features_and_target,
    split_data,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
METRICS_PATH = MODELS_DIR / "model_comparison.json"

RANDOM_STATE = 42


def get_candidate_models(random_state: int = RANDOM_STATE) -> dict[str, tuple[Any, bool]]:
    """Return candidate classifiers paired with whether numerical scaling is required."""
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=random_state),
            True,
        ),
        "Decision Tree": (
            DecisionTreeClassifier(
                max_depth=4,
                min_samples_leaf=5,
                random_state=random_state,
            ),
            False,
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=200,
                max_depth=6,
                min_samples_leaf=3,
                random_state=random_state,
            ),
            False,
        ),
        "SVM": (
            CalibratedClassifierCV(
                SVC(kernel="rbf", C=1.0, random_state=random_state),
                ensemble=False,
            ),
            True,
        ),
        "KNN": (
            KNeighborsClassifier(n_neighbors=7),
            True,
        ),
    }


def train_and_evaluate_models(
    data_path: str | Path | None = None,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Train all 5 models with stratified CV and evaluate on a held-out test set."""
    df = load_dataset(data_path)
    X, y = prepare_features_and_target(df)
    X_train, X_test, y_train, y_test = split_data(
        X, y, test_size=test_size, random_state=random_state
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    results: list[dict[str, Any]] = []
    trained_pipelines: dict[str, Pipeline] = {}

    for name, (estimator, needs_scaling) in get_candidate_models(random_state).items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numerical=needs_scaling)),
                ("classifier", estimator),
            ]
        )

        # Stratified 5-fold CV strictly on training set
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
        )

        # Fit on full training set and evaluate on held-out test set
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        if hasattr(pipeline, "predict_proba"):
            y_prob = pipeline.predict_proba(X_test)[:, 1]
        else:
            y_prob = pipeline.decision_function(X_test)

        cm = confusion_matrix(y_test, y_pred).tolist()
        cls_report = classification_report(
            y_test,
            y_pred,
            target_names=["Not Placed", "Placed"],
            output_dict=True,
            zero_division=0,
        )
        cls_report_str = classification_report(
            y_test,
            y_pred,
            target_names=["Not Placed", "Placed"],
            zero_division=0,
        )

        row = {
            "model_name": name,
            "scaled_features": needs_scaling,
            "cv_accuracy_mean": round(float(np.mean(cv_scores["test_accuracy"])), 4),
            "cv_accuracy_std": round(float(np.std(cv_scores["test_accuracy"])), 4),
            "cv_f1_mean": round(float(np.mean(cv_scores["test_f1"])), 4),
            "cv_f1_std": round(float(np.std(cv_scores["test_f1"])), 4),
            "cv_roc_auc_mean": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
            "cv_roc_auc_std": round(float(np.std(cv_scores["test_roc_auc"])), 4),
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "test_recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "test_f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "confusion_matrix": cm,
            "classification_report": cls_report,
            "classification_report_text": cls_report_str,
        }
        results.append(row)
        trained_pipelines[name] = pipeline

    # Rank models primarily by Stratified CV F1-Score, then Test F1-Score, then CV ROC-AUC
    ranked = sorted(
        results,
        key=lambda r: (r["cv_f1_mean"], r["test_f1"], r["cv_roc_auc_mean"]),
        reverse=True,
    )
    best_model_name = ranked[0]["model_name"]
    best_pipeline = trained_pipelines[best_model_name]

    payload: dict[str, Any] = {
        "best_model_name": best_model_name,
        "selection_criterion": "Highest 5-fold Stratified CV F1-Score (tie-broken by Test F1 and CV ROC-AUC)",
        "dataset_size": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "features": ALL_MODEL_FEATURES,
        "random_state": random_state,
        "results": ranked,
    }

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_pipeline, BEST_MODEL_PATH)
        METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


if __name__ == "__main__":
    summary = train_and_evaluate_models(save_artifacts=True)
    print(f"Best Model Selected: {summary['best_model_name']}")
    print(f"Selection Criterion: {summary['selection_criterion']}")
    print(
        f"Split: {summary['train_size']} train / {summary['test_size']} test "
        f"(total {summary['dataset_size']})\n"
    )

    cols = [
        "model_name",
        "cv_accuracy_mean",
        "cv_f1_mean",
        "cv_roc_auc_mean",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_roc_auc",
    ]
    print(pd.DataFrame(summary["results"])[cols].to_string(index=False))

    best_row = summary["results"][0]
    print(f"\n=== Classification Report ({best_row['model_name']}) ===")
    print(best_row["classification_report_text"])
    print("Confusion Matrix:", best_row["confusion_matrix"])
    print(f"Saved model to: {BEST_MODEL_PATH}")
    print(f"Saved metrics to: {METRICS_PATH}")
