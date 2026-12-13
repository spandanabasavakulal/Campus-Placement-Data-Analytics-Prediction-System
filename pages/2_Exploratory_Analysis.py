"""Page 2: Exploratory Data Analysis with interactive Plotly visualizations."""

from __future__ import annotations

import streamlit as st

from src.data_preprocessing import CATEGORICAL_FEATURES, FEATURE_LABELS, NUMERICAL_FEATURES, detect_outliers_iqr
from src.eda import compute_categorical_placement_rates, compute_numerical_by_status, compute_salary_analysis
from src.ui import get_cached_dataset, setup_page
from src.visualization import (
    plot_academic_boxplot,
    plot_academic_mean_std,
    plot_categorical_placement_bar,
    plot_correlation_heatmap,
    plot_numerical_histogram,
    plot_placement_distribution,
    plot_salary_by_category,
    plot_salary_distribution,
)

setup_page("Exploratory Analysis", icon="📊")

st.title("📊 Exploratory Data Analysis (EDA)")
st.markdown(
    "Interactive exploration of academic performance, background attributes, employability test scores, "
    "and salary distributions."
)

df = get_cached_dataset()

with st.sidebar:
    st.subheader("EDA Filters")
    sel_gender = st.multiselect("Gender", sorted(df["gender"].unique()), default=sorted(df["gender"].unique()))
    sel_workex = st.multiselect("Work Experience", sorted(df["workex"].unique()), default=sorted(df["workex"].unique()))
    sel_spec = st.multiselect(
        "MBA Specialization", sorted(df["specialisation"].unique()), default=sorted(df["specialisation"].unique())
    )
    sel_degree = st.multiselect(
        "Degree Type", sorted(df["degree_t"].unique()), default=sorted(df["degree_t"].unique())
    )

filtered = df[
    df["gender"].isin(sel_gender)
    & df["workex"].isin(sel_workex)
    & df["specialisation"].isin(sel_spec)
    & df["degree_t"].isin(sel_degree)
]

if filtered.empty:
    st.warning("No records match the selected sidebar filters.")
    st.stop()

st.caption(f"Showing **{len(filtered)}** of **{len(df)}** student records.")

tab_overview, tab_academic, tab_cat, tab_salary, tab_corr = st.tabs(
    [
        "1. Placement & Distributions",
        "2. Academic & Test Scores",
        "3. Categorical Comparisons",
        "4. Salary Analysis (Placed Only)",
        "5. Correlation & Outliers",
    ]
)

with tab_overview:
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_placement_distribution(filtered), width="stretch")
    with c2:
        chosen_hist = st.selectbox(
            "Select Numerical Feature Distribution",
            NUMERICAL_FEATURES,
            format_func=lambda x: FEATURE_LABELS.get(x, x),
        )
        st.plotly_chart(plot_numerical_histogram(filtered, chosen_hist), width="stretch")

with tab_academic:
    stats_df = compute_numerical_by_status(filtered)
    st.plotly_chart(plot_academic_mean_std(stats_df), width="stretch")

    chosen_num = st.selectbox(
        "Select Academic / Test Metric for Detailed Distribution",
        NUMERICAL_FEATURES,
        format_func=lambda x: FEATURE_LABELS.get(x, x),
        key="acad_metric",
    )
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(plot_academic_boxplot(filtered, chosen_num), width="stretch")
    with c2:
        st.markdown("#### Mean, Median & Std Dev by Status")
        st.dataframe(stats_df[stats_df["feature"] == chosen_num], width="stretch", hide_index=True)

with tab_cat:
    chosen_cat = st.selectbox(
        "Select Categorical Feature",
        CATEGORICAL_FEATURES,
        format_func=lambda x: FEATURE_LABELS.get(x, x),
    )
    c1, c2 = st.columns([3, 2])
    with c1:
        st.plotly_chart(plot_categorical_placement_bar(filtered, chosen_cat), width="stretch")
    with c2:
        st.markdown("#### Placement Rate Table")
        cat_rates = compute_categorical_placement_rates(filtered)
        st.dataframe(cat_rates[chosen_cat], width="stretch", hide_index=True)

with tab_salary:
    placed_only = filtered[filtered["status"] == "Placed"]
    if placed_only.empty:
        st.info("No placed students in the current filter selection.")
    else:
        st.info(
            "Salary is recorded **only for placed students** (`n = 148` in the full dataset; `NaN` for all 67 unplaced students). "
            "All salary charts below exclude unplaced students."
        )
        sal_info = compute_salary_analysis(filtered)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Placed Count", f"{sal_info['count']}")
        m2.metric("Mean Salary", f"₹{sal_info['mean']:,.0f}")
        m3.metric("Median Salary", f"₹{sal_info['median']:,.0f}")
        m4.metric("IQR Outliers", f"{sal_info['outlier_count']}")

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(plot_salary_distribution(filtered), width="stretch")
        with c2:
            sal_cat = st.selectbox(
                "Compare Placed Salary By",
                ["specialisation", "workex", "gender", "degree_t"],
                index=0,
                format_func=lambda x: FEATURE_LABELS.get(x, x),
            )
            st.plotly_chart(plot_salary_by_category(filtered, sal_cat), width="stretch")

        st.markdown("#### Salary Summary by MBA Specialization (Placed Students Only)")
        spec_sal_tbl = sal_info["by_specialisation"].reset_index().rename(
            columns={
                "specialisation": "MBA Specialization",
                "count": "Placed Count",
                "mean": "Mean Salary (INR)",
                "median": "Median Salary (INR)",
                "std": "Std Dev (INR)",
                "min": "Min (INR)",
                "max": "Max (INR)",
            }
        )
        st.dataframe(spec_sal_tbl, width="stretch", hide_index=True)

        if not sal_info["outliers_df"].empty:
            st.markdown(f"#### High-Salary Outliers (> ₹{sal_info['upper_outlier_threshold']:,.0f})")
            st.dataframe(sal_info["outliers_df"], width="stretch", hide_index=True)

with tab_corr:
    st.plotly_chart(plot_correlation_heatmap(filtered), width="stretch")
    st.markdown(
        """
        **Correlation Interpretation:**
        - Earlier academic scores (`ssc_p`, `hsc_p`, `degree_p`) show the strongest positive linear association with placement (`is_placed`).
        - `etest_p` and `mba_p` have weak linear correlation with placement status, meaning they do not separate placed vs. unplaced students linearly on their own.
        - Correlation indicates statistical co-movement in this cohort, **not** direct causation.
        """
    )
    st.markdown("#### IQR Outlier Summary (Full Filtered Cohort)")
    st.dataframe(detect_outliers_iqr(filtered), width="stretch", hide_index=True)
