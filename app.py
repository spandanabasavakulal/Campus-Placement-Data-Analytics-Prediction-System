"""Main entry point for the Campus Placement Data Analytics & Prediction System."""

from __future__ import annotations

import streamlit as st

from src.data_preprocessing import get_dataset_summary
from src.ui import get_cached_dataset, get_cached_metrics, render_kpi_card, setup_page
from src.visualization import plot_categorical_placement_bar, plot_placement_distribution

setup_page("Home", icon="🎓")

st.title("🎓 Campus Placement Data Analytics & Prediction System")
st.markdown(
    "An end-to-end **Data Science & Machine Learning** platform to analyse historical campus recruitment "
    "trends, evaluate classification models, and estimate student placement outcomes."
)

df = get_cached_dataset()
summary = get_dataset_summary(df)
metrics = get_cached_metrics()
best_model_name = metrics["best_model_name"]
best_row = next(r for r in metrics["results"] if r["model_name"] == best_model_name)

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    render_kpi_card("Total Students", f"{summary['total_records']}", "15 dataset attributes")
with col2:
    render_kpi_card("Placed Students", f"{summary['placed_count']}", f"{summary['placement_rate']:.2f}% of cohort")
with col3:
    render_kpi_card(
        "Not Placed",
        f"{summary['not_placed_count']}",
        f"{100 - summary['placement_rate']:.2f}% of cohort",
    )
with col4:
    render_kpi_card(
        "Avg. Salary (Placed)",
        f"₹{summary['avg_salary']:,.0f}",
        f"Median: ₹{summary['median_salary']:,.0f}",
    )
with col5:
    render_kpi_card(
        "Best ML Model",
        best_model_name,
        f"Test Acc: {best_row['test_accuracy']*100:.1f}% | F1: {best_row['test_f1']:.3f}",
    )

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

left, right = st.columns(2)
with left:
    st.plotly_chart(plot_placement_distribution(df), width="stretch")
with right:
    st.plotly_chart(plot_categorical_placement_bar(df, "workex", "Work Experience vs Placement"), width="stretch")

st.subheader("Navigate the Platform")
st.markdown(
    """
Use the **sidebar navigation** to explore all six modules:
1. **Home Dashboard** — Cohort KPIs, dataset preview, and schema summary.
2. **Exploratory Analysis** — Interactive academic, specialization, work experience, and salary analytics.
3. **Model Performance** — 5-model comparison (Logistic Regression, Decision Tree, Random Forest, SVM, KNN).
4. **Placement Prediction** — Interactive prediction tool powered by the saved Scikit-learn pipeline.
5. **Insights** — Evidence-based findings distinguishing correlation from causation.
6. **About** — Architecture, methodology, and dataset limitations.
"""
)
