"""Page 3: Machine Learning Model Performance & Evaluation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ui import get_cached_metrics, render_kpi_card, setup_page
from src.visualization import plot_confusion_matrix, plot_model_comparison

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
    render_kpi_card("Test ROC-AUC", f"{best_row['test_roc_auc']:.4f}", f"CV AUC: {best_row['cv_roc_auc_mean']:.4f}")

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

st.plotly_chart(plot_model_comparison(results_df), width="stretch")

st.subheader("Full Evaluation Table")
display_cols = [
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
renamed = results_df[display_cols].rename(
    columns={
        "model_name": "Model",
        "cv_accuracy_mean": "CV Accuracy",
        "cv_f1_mean": "CV F1",
        "cv_roc_auc_mean": "CV ROC-AUC",
        "test_accuracy": "Test Accuracy",
        "test_precision": "Test Precision",
        "test_recall": "Test Recall",
        "test_f1": "Test F1",
        "test_roc_auc": "Test ROC-AUC",
    }
)
st.dataframe(renamed, width="stretch", hide_index=True)

st.subheader("Detailed Model Inspection")
selected_model = st.selectbox("Select Model to Inspect", [r["model_name"] for r in results], index=0)
selected_row = next(r for r in results if r["model_name"] == selected_model)

left, right = st.columns(2)
with left:
    st.plotly_chart(plot_confusion_matrix(selected_row["confusion_matrix"], selected_model), width="stretch")
with right:
    st.markdown(f"#### Classification Report — {selected_model}")
    st.code(selected_row["classification_report_text"], language="text")

st.markdown(
    f"""
    <div class="warning-box">
        <strong>Generalization & Sample Size Caveat:</strong> Because the dataset contains only <strong>{metrics['dataset_size']}</strong>
        records (<code>{metrics['train_size']}</code> training, <code>{metrics['test_size']}</code> held-out test),
        single-split test metrics can fluctuate by ±5–7% depending on the split. Five-fold stratified cross-validation
        was used as the primary selection criterion ({metrics['selection_criterion']}).
    </div>
    """,
    unsafe_allow_html=True,
)
