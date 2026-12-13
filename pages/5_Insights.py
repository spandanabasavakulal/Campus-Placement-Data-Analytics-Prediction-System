"""Page 5: Data-Driven Insights and Recommendations."""

from __future__ import annotations

import streamlit as st

from src.eda import (
    compute_categorical_placement_rates,
    compute_correlation_matrix,
    compute_numerical_by_status,
    compute_salary_analysis,
)
from src.ui import get_cached_dataset, setup_page

setup_page("Insights & Recommendations", icon="💡")

st.title("💡 Insights & Recommendations")
st.markdown(
    "Key patterns derived directly from the **215-record Campus Recruitment Dataset**, "
    "explicitly separating **statistical associations** from **causal claims**."
)

df = get_cached_dataset()
num_stats = compute_numerical_by_status(df)
cat_rates = compute_categorical_placement_rates(df)
corr_mat = compute_correlation_matrix(df)
sal_info = compute_salary_analysis(df)


def _get_mean(feat: str, status: str) -> float:
    return float(num_stats.loc[(num_stats["feature"] == feat) & (num_stats["status"] == status), "mean"].iloc[0])


st.subheader("1. Academic Performance Patterns")
st.markdown(
    f"""
    <div class="insight-box">
        <strong>Prior Academic Consistency Strongly Correlates with Placement:</strong><br>
        • <strong>10th (SSC) Percentage</strong> has the strongest linear correlation with placement (<code>r = {corr_mat.loc['ssc_p', 'is_placed']:.3f}</code>):
          Placed students average <strong>{_get_mean('ssc_p', 'Placed'):.2f}%</strong> vs. <strong>{_get_mean('ssc_p', 'Not Placed'):.2f}%</strong> for unplaced students.<br>
        • <strong>12th (HSC) Percentage</strong> (<code>r = {corr_mat.loc['hsc_p', 'is_placed']:.3f}</code>):
          Placed mean <strong>{_get_mean('hsc_p', 'Placed'):.2f}%</strong> vs. Not Placed <strong>{_get_mean('hsc_p', 'Not Placed'):.2f}%</strong>.<br>
        • <strong>Degree Percentage</strong> (<code>r = {corr_mat.loc['degree_p', 'is_placed']:.3f}</code>):
          Placed mean <strong>{_get_mean('degree_p', 'Placed'):.2f}%</strong> vs. Not Placed <strong>{_get_mean('degree_p', 'Not Placed'):.2f}%</strong>.<br>
        • <strong>MBA Percentage</strong> (<code>r = {corr_mat.loc['mba_p', 'is_placed']:.3f}</code>) and <strong>Employability Test</strong> (<code>r = {corr_mat.loc['etest_p', 'is_placed']:.3f}</code>) show much weaker linear separation between placed and unplaced students.
    </div>
    """,
    unsafe_allow_html=True,
)

workex_tbl = cat_rates["workex"].set_index("workex")["placement_rate_pct"].to_dict()
spec_tbl = cat_rates["specialisation"].set_index("specialisation")["placement_rate_pct"].to_dict()
gender_tbl = cat_rates["gender"].set_index("gender")["placement_rate_pct"].to_dict()

st.subheader("2. Work Experience, Specialization & Background Factors")
st.markdown(
    f"""
    <div class="insight-box">
        <strong>Categorical Associations Observed in the Cohort:</strong><br>
        • <strong>Work Experience (<code>workex</code>):</strong> Students with prior work experience had a <strong>{workex_tbl['Yes']:.2f}%</strong> placement rate
          compared to <strong>{workex_tbl['No']:.2f}%</strong> for students without work experience (+{workex_tbl['Yes'] - workex_tbl['No']:.2f} percentage points).<br>
        • <strong>MBA Specialization (<code>specialisation</code>):</strong> <code>Mkt&Fin</code> achieved a <strong>{spec_tbl['Mkt&Fin']:.2f}%</strong> placement rate
          versus <strong>{spec_tbl['Mkt&HR']:.2f}%</strong> for <code>Mkt&HR</code>.<br>
        • <strong>Gender:</strong> Male students had a <strong>{gender_tbl['M']:.2f}%</strong> placement rate vs. <strong>{gender_tbl['F']:.2f}%</strong> for female students.
    </div>
    """,
    unsafe_allow_html=True,
)

st.subheader("3. Salary Patterns Among Placed Students (n = 148)")
st.markdown(
    f"""
    <div class="insight-box">
        <strong>Right-Skewed Compensation & Weak Linear Score Correlation:</strong><br>
        • Placed salaries range from <strong>₹{df['salary'].min():,.0f}</strong> to <strong>₹{df['salary'].max():,.0f}</strong>
          (Mean: <strong>₹{sal_info['mean']:,.0f}</strong>, Median: <strong>₹{sal_info['median']:,.0f}</strong>, Skewness: <strong>{sal_info['skewness']}</strong>).<br>
        • <strong>{sal_info['outlier_count']} students</strong> received packages above the upper IQR bound (₹{sal_info['upper_outlier_threshold']:,.0f}).<br>
        • Linear correlations between academic/test scores and salary among placed students are weak
          (<code>etest_p</code>: {sal_info['salary_correlations']['etest_p']},
           <code>mba_p</code>: {sal_info['salary_correlations']['mba_p']},
           <code>degree_p</code>: {sal_info['salary_correlations']['degree_p']}),
          suggesting that compensation depends heavily on unmeasured factors (interview performance, company tier, role, and market demand).
    </div>
    """,
    unsafe_allow_html=True,
)

st.subheader("4. Statistical Association vs. Causation")
st.markdown(
    """
    <div class="warning-box">
        <strong>Important Methodological Distinction:</strong><br>
        • All patterns above represent <strong>observational associations</strong> within a single campus cohort (<code>n = 215</code>), not proven causal effects.<br>
        • For example, higher 10th-grade scores (<code>ssc_p</code>) do not <em>cause</em> MBA placement directly; rather, they likely reflect long-term academic discipline, aptitude, or recruiter screening cutoffs.<br>
        • Similarly, specialization or gender differences may reflect cohort composition, recruiter mix, or self-selection rather than intrinsic ability.<br>
        • <strong>Actionable Focus for Students:</strong> While past 10th/12th marks cannot be changed, gaining practical work experience before graduation, maintaining strong undergraduate/MBA standing, and targeted interview preparation remain the most controllable levers.
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
st.subheader("5. Practical Recommendations for Students")
st.caption(
    "Below, recommendations **directly observed in this dataset** are explicitly separated from "
    "**general career best practices** (which involve factors not recorded in the CSV)."
)

rec1, rec2 = st.columns(2)
with rec1:
    st.markdown(
        f"""
        <div class="insight-box">
            <strong>Directly Supported by Dataset Associations</strong><br><br>
            • <strong>Academic Preparation:</strong> Maintain strong undergraduate (<code>degree_p</code>) and MBA academic consistency. While 10th/12th scores are historical, meeting recruiter academic cutoffs remains strongly associated with placement.<br><br>
            • <strong>Practical Work Experience:</strong> Students with prior work experience (<code>workex = Yes</code>) showed a substantially higher placement rate (<strong>{workex_tbl['Yes']:.2f}%</strong> vs. <strong>{workex_tbl['No']:.2f}%</strong>). Internships, co-ops, or pre-MBA work experience help bridge the experience gap.<br><br>
            • <strong>Employability Test Preparation:</strong> Although <code>etest_p</code> alone has a modest linear correlation with placement (<code>r = {corr_mat.loc['etest_p', 'is_placed']:.3f}</code>), aptitude and employability assessments are commonly used as early screening filters.
        </div>
        """,
        unsafe_allow_html=True,
    )

with rec2:
    st.markdown(
        """
        <div class="warning-box">
            <strong>General Career Best Practices (Beyond Dataset Scope)</strong><br><br>
            • <strong>Technical Skill Development:</strong> Domain-relevant tools (SQL, Python, Excel, financial modeling, analytics, or CRM systems) are not captured in this dataset but are critical for role readiness.<br><br>
            • <strong>Interview Preparation:</strong> Structured case practice, behavioral storytelling (STAR method), and mock interviews directly influence final offers and compensation—explaining why academic scores alone correlate weakly with salary.<br><br>
            • <strong>Note:</strong> None of these recommendations guarantee placement, as hiring outcomes also depend on market demand and company-specific criteria.
        </div>
        """,
        unsafe_allow_html=True,
    )
