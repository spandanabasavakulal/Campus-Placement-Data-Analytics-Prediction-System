"""Model training, stratified cross-validation, evaluation, and Joblib persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.data_preprocessing import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    POSITIVE_CLASS,
    TARGET_COLUMN,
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


def _compute_group_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    group_series: pd.Series,
) -> list[dict[str, Any]]:
    """Compute group-wise placement, prediction, TPR, FPR, FNR, and confusion matrix."""
    rows: list[dict[str, Any]] = []
    for grp in sorted(group_series.unique()):
        mask = (group_series == grp).values
        yt = y_true.values[mask]
        yp = y_pred[mask]
        cm = confusion_matrix(yt, yp, labels=[0, 1])
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
        rows.append(
            {
                "group": str(grp),
                "sample_count": int(len(yt)),
                "actual_placement_rate": round(float(yt.mean()) * 100, 2),
                "predicted_placement_rate": round(float(yp.mean()) * 100, 2),
                "recall_tpr": round(float(tpr), 4),
                "fpr": round(float(fpr), 4),
                "fnr": round(float(fnr), 4),
                "accuracy": round(float(accuracy_score(yt, yp)), 4),
                "confusion_matrix": cm.tolist(),
            }
        )
    return rows


def _compute_gender_fairness(
    df: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    best_model_name: str,
    best_pipeline: Pipeline,
    cv: StratifiedKFold,
    random_state: int,
) -> dict[str, Any]:
    """Evaluate gender-group metrics and compare the selected model with vs. without gender."""
    hist_rates = []
    for grp in sorted(df["gender"].unique()):
        sub = df[df["gender"] == grp]
        placed_n = int((sub[TARGET_COLUMN] == POSITIVE_CLASS).sum())
        hist_rates.append(
            {
                "group": str(grp),
                "total": int(len(sub)),
                "placed": placed_n,
                "not_placed": int(len(sub) - placed_n),
                "placement_rate_pct": round(placed_n / len(sub) * 100, 2),
            }
        )

    y_pred_with = best_pipeline.predict(X_test)
    group_metrics_with = _compute_group_metrics(y_test, y_pred_with, X_test["gender"])

    # Train identical model family without 'gender' feature
    cat_no_gender = [c for c in CATEGORICAL_FEATURES if c != "gender"]
    features_no_gender = [c for c in ALL_MODEL_FEATURES if c != "gender"]
    estimator_ng, needs_scaling = get_candidate_models(random_state)[best_model_name]
    pipeline_no_gender = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numerical=needs_scaling, categorical_features=cat_no_gender)),
            ("classifier", estimator_ng),
        ]
    )
    cv_ng = cross_validate(
        pipeline_no_gender,
        X_train[features_no_gender],
        y_train,
        cv=cv,
        scoring={"accuracy": "accuracy", "f1": "f1", "roc_auc": "roc_auc"},
        return_train_score=False,
    )
    pipeline_no_gender.fit(X_train[features_no_gender], y_train)
    y_pred_without = pipeline_no_gender.predict(X_test[features_no_gender])
    y_prob_without = pipeline_no_gender.predict_proba(X_test[features_no_gender])[:, 1]
    group_metrics_without = _compute_group_metrics(y_test, y_pred_without, X_test["gender"])

    return {
        "historical_rates": hist_rates,
        "with_gender": {
            "test_accuracy": round(float(accuracy_score(y_test, y_pred_with)), 4),
            "test_f1": round(float(f1_score(y_test, y_pred_with, zero_division=0)), 4),
            "group_metrics": group_metrics_with,
        },
        "without_gender": {
            "cv_accuracy_mean": round(float(np.mean(cv_ng["test_accuracy"])), 4),
            "cv_f1_mean": round(float(np.mean(cv_ng["test_f1"])), 4),
            "cv_roc_auc_mean": round(float(np.mean(cv_ng["test_roc_auc"])), 4),
            "test_accuracy": round(float(accuracy_score(y_test, y_pred_without)), 4),
            "test_f1": round(float(f1_score(y_test, y_pred_without, zero_division=0)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, y_prob_without)), 4),
            "group_metrics": group_metrics_without,
        },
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
        cv_oof_probs = cross_val_predict(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
        )[:, 1]
        cv_prob_true, cv_prob_pred = calibration_curve(
            y_train, cv_oof_probs, n_bins=5, strategy="uniform"
        )

        # Fit on full training set and evaluate on held-out test set
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        if hasattr(pipeline, "predict_proba"):
            y_prob = pipeline.predict_proba(X_test)[:, 1]
        else:
            y_prob = pipeline.decision_function(X_test)

        test_prob_true, test_prob_pred = calibration_curve(
            y_test, y_prob, n_bins=5, strategy="uniform"
        )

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
            "cv_precision_mean": round(float(np.mean(cv_scores["test_precision"])), 4),
            "cv_precision_std": round(float(np.std(cv_scores["test_precision"])), 4),
            "cv_recall_mean": round(float(np.mean(cv_scores["test_recall"])), 4),
            "cv_recall_std": round(float(np.std(cv_scores["test_recall"])), 4),
            "cv_f1_mean": round(float(np.mean(cv_scores["test_f1"])), 4),
            "cv_f1_std": round(float(np.std(cv_scores["test_f1"])), 4),
            "cv_roc_auc_mean": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
            "cv_roc_auc_std": round(float(np.std(cv_scores["test_roc_auc"])), 4),
            "cv_brier_score": round(float(brier_score_loss(y_train, cv_oof_probs)), 4),
            "cv_calibration_curve": {
                "prob_true": [round(float(v), 4) for v in cv_prob_true],
                "prob_pred": [round(float(v), 4) for v in cv_prob_pred],
            },
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "test_recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "test_f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "test_brier_score": round(float(brier_score_loss(y_test, y_prob)), 4),
            "test_calibration_curve": {
                "prob_true": [round(float(v), 4) for v in test_prob_true],
                "prob_pred": [round(float(v), 4) for v in test_prob_pred],
            },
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

    fairness_analysis = _compute_gender_fairness(
        df=df,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        best_model_name=best_model_name,
        best_pipeline=best_pipeline,
        cv=cv,
        random_state=random_state,
    )

    payload: dict[str, Any] = {
        "best_model_name": best_model_name,
        "selection_criterion": "Highest 5-fold Stratified CV F1-Score (tie-broken by Test F1 and CV ROC-AUC)",
        "dataset_size": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "features": ALL_MODEL_FEATURES,
        "random_state": random_state,
        "results": ranked,
        "fairness_analysis": fairness_analysis,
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
