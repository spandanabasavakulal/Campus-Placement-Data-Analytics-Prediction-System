"""Page 1: Home Dashboard with interactive cohort filters, KPIs, and dataset overview."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data_preprocessing import get_dataset_summary
from src.ui import get_cached_dataset, render_kpi_card, setup_page
from src.visualization import plot_categorical_placement_bar, plot_placement_distribution

setup_page("Home Dashboard", icon="🏠")

st.title("🏠 Home Dashboard")
st.markdown(
    "Executive overview of the **Campus Recruitment Dataset** (`Placement_Data_Full_Class.csv`). "
    "Use the filters below to slice KPIs by gender, work experience, or MBA specialization."
)

df = get_cached_dataset()

with st.expander("Filter Cohort Metrics", expanded=False):
    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        genders = st.multiselect("Gender", sorted(df["gender"].unique()), default=sorted(df["gender"].unique()))
    with f_col2:
        workex_opts = st.multiselect("Work Experience", sorted(df["workex"].unique()), default=sorted(df["workex"].unique()))
    with f_col3:
        specs = st.multiselect(
            "MBA Specialization",
            sorted(df["specialisation"].unique()),
            default=sorted(df["specialisation"].unique()),
        )

filtered_df = df[
    df["gender"].isin(genders) & df["workex"].isin(workex_opts) & df["specialisation"].isin(specs)
]

if filtered_df.empty:
    st.warning("No records match the selected filters. Adjust your filter selection.")
    st.stop()

summary = get_dataset_summary(filtered_df)

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    render_kpi_card("Total Students", f"{summary['total_records']}", "Filtered cohort size")
with col2:
    render_kpi_card("Placed Students", f"{summary['placed_count']}", "Target = Placed")
with col3:
    render_kpi_card("Not Placed", f"{summary['not_placed_count']}", "Target = Not Placed")
with col4:
    render_kpi_card("Placement Rate", f"{summary['placement_rate']:.2f}%", "Cohort placement ratio")
with col5:
    avg_sal_str = f"₹{summary['avg_salary']:,.0f}" if summary["avg_salary"] > 0 else "N/A"
    med_sal_str = f"Median: ₹{summary['median_salary']:,.0f}" if summary["median_salary"] > 0 else "No placed records"
    render_kpi_card("Avg. Salary (Placed)", avg_sal_str, med_sal_str)

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(plot_placement_distribution(filtered_df), width="stretch")
with c2:
    st.plotly_chart(
        plot_categorical_placement_bar(filtered_df, "specialisation", "Placement by MBA Specialization"),
        width="stretch",
    )

st.subheader("Dataset Overview & Sample Records")
tab1, tab2 = st.tabs(["Sample Records", "Column Schema & Missing Values"])
with tab1:
    st.dataframe(filtered_df.head(15), width="stretch")
with tab2:
    schema_df = pd.DataFrame(
        {
            "Column": filtered_df.columns,
            "Data Type": filtered_df.dtypes.astype(str).values,
            "Non-Null Count": filtered_df.notnull().sum().values,
            "Missing Count": filtered_df.isnull().sum().values,
            "Unique Values": filtered_df.nunique().values,
        }
    )
    st.dataframe(schema_df, width="stretch", hide_index=True)
