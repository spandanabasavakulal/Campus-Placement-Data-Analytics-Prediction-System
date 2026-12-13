"""Page 3: Machine Learning Model Performance, Calibration, and Fairness Evaluation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ui import get_cached_metrics, render_kpi_card, setup_page
from src.visualization import (
    plot_calibration_curves,
    plot_confusion_matrix,
    plot_model_comparison,
)

setup_page("Model Performance", icon="🤖")

st.title("🤖 Model Performance & Evaluation")
st.markdown(
    "Comparison of five classification algorithms trained on identical stratified splits (`172` train / `43` test) "
    "using leak-free `ColumnTransformer` + `Pipeline` preprocessing."
)

metrics = get_cached_metrics()
results = metrics["results"]
results_df = pd.DataFrame(results)
best_name = metrics["best_model_name"]
best_row = next(r for r in results if r["model_name"] == best_name)

c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi_card("Selected Best Model", best_name, "Highest 5-fold CV F1")
with c2:
    render_kpi_card("5-Fold CV F1", f"{best_row['cv_f1_mean']:.4f}", f"± {best_row['cv_f1_std']:.4f}")
with c3:
    render_kpi_card("Test Accuracy", f"{best_row['test_accuracy']*100:.2f}%", f"Test F1: {best_row['test_f1']:.4f}")
with c4:
    render_kpi_card("Test ROC-AUC", f"{best_row['test_roc_auc']:.4f}", f"CV Brier: {best_row['cv_brier_score']:.4f}")

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

st.plotly_chart(plot_model_comparison(results_df), width="stretch")

st.subheader("Cross-Validation Stability Analysis (5-Fold Stratified CV)")
st.markdown(
    "All five models were evaluated on the exact same 5-fold stratified training splits (`n = 172`) "
    "to measure stability across folds before touching the held-out test set (`n = 43`)."
)
cv_cols = [
    "model_name",
    "cv_accuracy_mean",
    "cv_precision_mean",
    "cv_recall_mean",
    "cv_f1_mean",
    "cv_f1_std",
    "cv_roc_auc_mean",
]
cv_table = results_df[cv_cols].rename(
    columns={
        "model_name": "Model",
        "cv_accuracy_mean": "Mean CV Accuracy",
        "cv_precision_mean": "Mean CV Precision",
        "cv_recall_mean": "Mean CV Recall",
        "cv_f1_mean": "Mean CV F1",
        "cv_f1_std": "CV F1 Std Dev",
        "cv_roc_auc_mean": "Mean CV ROC-AUC",
    }
)
st.dataframe(cv_table, width="stretch", hide_index=True)

st.subheader("Held-Out Test Set Evaluation")
test_cols = [
    "model_name",
    "test_accuracy",
    "test_precision",
    "test_recall",
    "test_f1",
    "test_roc_auc",
    "test_brier_score",
]
test_table = results_df[test_cols].rename(
    columns={
        "model_name": "Model",
        "test_accuracy": "Test Accuracy",
        "test_precision": "Test Precision",
        "test_recall": "Test Recall",
        "test_f1": "Test F1",
        "test_roc_auc": "Test ROC-AUC",
        "test_brier_score": "Test Brier Score",
    }
)
st.dataframe(test_table, width="stretch", hide_index=True)

st.subheader("Detailed Model Inspection")
selected_model = st.selectbox("Select Model to Inspect", [r["model_name"] for r in results], index=0)
selected_row = next(r for r in results if r["model_name"] == selected_model)

left, right = st.columns(2)
with left:
    st.plotly_chart(plot_confusion_matrix(selected_row["confusion_matrix"], selected_model), width="stretch")
with right:
    st.markdown(f"#### Classification Report — {selected_model}")
    st.code(selected_row["classification_report_text"], language="text")

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

# --- Probability Calibration Analysis ---
st.subheader("Probability Calibration Analysis")
st.markdown(
    "**Calibration vs. Accuracy:** Classification accuracy measures whether the predicted class label (`Placed` vs `Not Placed`) "
    "matches the true label at a 0.50 threshold, whereas **probability calibration** measures whether a predicted probability "
    "(e.g., 80%) corresponds to an actual ~80% observed placement frequency. Lower **Brier Score** indicates better-calibrated probabilities."
)

cal_mode = st.radio(
    "Calibration Evaluation Split (Leakage-Free)",
    ["5-Fold Out-of-Fold CV (Training Set, n=172)", "Held-Out Test Set (Read-Only Evaluation, n=43)"],
    horizontal=True,
)
curve_key = "cv_calibration_curve" if "CV" in cal_mode else "test_calibration_curve"
st.plotly_chart(
    plot_calibration_curves(results, curve_key=curve_key, title=f"Calibration Curve — {cal_mode}"),
    width="stretch",
)

brier_df = results_df[["model_name", "cv_brier_score", "test_brier_score"]].rename(
    columns={
        "model_name": "Model",
        "cv_brier_score": "CV Out-of-Fold Brier Score",
        "test_brier_score": "Test Brier Score",
    }
)
st.dataframe(brier_df, width="stretch", hide_index=True)
st.caption(
    "Note: Out-of-fold CV calibration curves are computed strictly within the 5 training folds; "
    "the held-out test set is never used for fitting or probability calibration."
)

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

# --- Fairness & Bias Analysis ---
st.subheader("Fairness & Bias Analysis (Diagnostic Educational Review)")
fairness = metrics.get("fairness_analysis")
if fairness:
    st.markdown("#### 1. Historical Placement Rates by Gender (Full Dataset, n = 215)")
    hist_df = pd.DataFrame(fairness["historical_rates"]).rename(
        columns={
            "group": "Gender",
            "total": "Total Students",
            "placed": "Placed",
            "not_placed": "Not Placed",
            "placement_rate_pct": "Historical Placement Rate (%)",
        }
    )
    st.dataframe(hist_df, width="stretch", hide_index=True)

    st.markdown(f"#### 2. Held-Out Test Set Group Metrics — {best_name} (With vs. Without Gender)")
    comp_tab1, comp_tab2 = st.tabs([f"{best_name} (With Gender)", f"{best_name} (Without Gender)"])

    with comp_tab1:
        wg = fairness["with_gender"]
        st.caption(f"Overall Test Accuracy: **{wg['test_accuracy']:.4f}** | Test F1: **{wg['test_f1']:.4f}**")
        wg_df = pd.DataFrame(wg["group_metrics"]).rename(
            columns={
                "group": "Gender",
                "sample_count": "Test Samples",
                "actual_placement_rate": "Actual Placed (%)",
                "predicted_placement_rate": "Predicted Placed (%)",
                "recall_tpr": "Recall (TPR)",
                "fpr": "False Positive Rate",
                "fnr": "False Negative Rate",
                "accuracy": "Group Accuracy",
            }
        )
        st.dataframe(wg_df.drop(columns=["confusion_matrix"]), width="stretch", hide_index=True)
        cm_cols = st.columns(len(wg["group_metrics"]))
        for col_ui, grp_row in zip(cm_cols, wg["group_metrics"]):
            with col_ui:
                st.plotly_chart(
                    plot_confusion_matrix(grp_row["confusion_matrix"], f"Gender = {grp_row['group']} (n={grp_row['sample_count']})"),
                    width="stretch",
                )

    with comp_tab2:
        ng = fairness["without_gender"]
        st.caption(
            f"CV Accuracy: **{ng['cv_accuracy_mean']:.4f}** | CV F1: **{ng['cv_f1_mean']:.4f}** | "
            f"Test Accuracy: **{ng['test_accuracy']:.4f}** | Test F1: **{ng['test_f1']:.4f}**"
        )
        ng_df = pd.DataFrame(ng["group_metrics"]).rename(
            columns={
                "group": "Gender",
                "sample_count": "Test Samples",
                "actual_placement_rate": "Actual Placed (%)",
                "predicted_placement_rate": "Predicted Placed (%)",
                "recall_tpr": "Recall (TPR)",
                "fpr": "False Positive Rate",
                "fnr": "False Negative Rate",
                "accuracy": "Group Accuracy",
            }
        )
        st.dataframe(ng_df.drop(columns=["confusion_matrix"]), width="stretch", hide_index=True)
        cm_cols2 = st.columns(len(ng["group_metrics"]))
        for col_ui, grp_row in zip(cm_cols2, ng["group_metrics"]):
            with col_ui:
                st.plotly_chart(
                    plot_confusion_matrix(
                        grp_row["confusion_matrix"],
                        f"Without Gender | {grp_row['group']} (n={grp_row['sample_count']})",
                    ),
                    width="stretch",
                )

    st.warning(
        """
        **Fairness & Responsible-Use Disclosure:**
        - **Not a Fairness Certification:** Similar or slightly different group metrics on a 43-student test set do **not** prove a model is fair or unbiased.
        - **Small Subgroup Sample Sizes:** Per-gender test subgroups are very small, making FPR/FNR estimates sensitive to single-student changes.
        - **Historical Selection Bias:** Historical campus recruitment records may reflect recruiter preferences, self-selection, or societal biases rather than candidate merit.
        - **Do Not Use Gender in Real Hiring:** Gender-based predictions must **never** be used for real recruitment or screening decisions. This section is provided strictly as an educational diagnostic analysis.
        """
    )

st.markdown(
    f"""
    <div class="warning-box">
        <strong>Generalization & Sample Size Caveat:</strong> Because the dataset contains only <strong>{metrics['dataset_size']}</strong>
        records (<code>{metrics['train_size']}</code> training, <code>{metrics['test_size']}</code> held-out test),
        single-split test metrics can fluctuate across splits. Five-fold stratified cross-validation
        was used as the primary selection criterion ({metrics['selection_criterion']}).
    </div>
    """,
    unsafe_allow_html=True,
)
