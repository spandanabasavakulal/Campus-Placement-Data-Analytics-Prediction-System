"""Page 4: Interactive Student Placement Prediction Module."""

from __future__ import annotations

import streamlit as st

from src.prediction import predict_placement
from src.ui import get_cached_dataset, get_cached_metrics, get_cached_model, render_kpi_card, setup_page
from src.visualization import plot_probability_breakdown

setup_page("Placement Prediction", icon="🎯")

st.title("🎯 Student Placement Prediction")
st.markdown(
    "Enter a student's academic scores and background attributes to estimate placement probability "
    "using the saved **Scikit-learn Pipeline** (`models/best_model.pkl`)."
)

df = get_cached_dataset()
model = get_cached_model()
metrics = get_cached_metrics()

st.caption(
    f"Active Model: **{metrics['best_model_name']}** (fitted on {metrics['train_size']} stratified training records)"
)

DEFAULTS = {
    "pred_gender": sorted(df["gender"].unique())[0],
    "pred_ssc_p": 70.0,
    "pred_ssc_b": sorted(df["ssc_b"].unique())[0],
    "pred_hsc_p": 70.0,
    "pred_hsc_b": sorted(df["hsc_b"].unique())[0],
    "pred_hsc_s": sorted(df["hsc_s"].unique())[0],
    "pred_degree_p": 68.0,
    "pred_degree_t": sorted(df["degree_t"].unique())[0],
    "pred_workex": sorted(df["workex"].unique())[0],
    "pred_etest_p": 72.0,
    "pred_specialisation": sorted(df["specialisation"].unique())[0],
    "pred_mba_p": 62.5,
}

for key, val in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val


def _reset_inputs() -> None:
    for key, val in DEFAULTS.items():
        st.session_state[key] = val


with st.form("prediction_form"):
    st.subheader("Student Profile")
    c1, c2, c3 = st.columns(3)

    with c1:
        gender = st.selectbox("Gender", sorted(df["gender"].unique()), key="pred_gender", help="M = Male, F = Female")
        ssc_p = st.number_input(
            "10th (SSC) Percentage", min_value=0.0, max_value=100.0, step=0.5, key="pred_ssc_p"
        )
        ssc_b = st.selectbox("10th (SSC) Board", sorted(df["ssc_b"].unique()), key="pred_ssc_b")
        hsc_p = st.number_input(
            "12th (HSC) Percentage", min_value=0.0, max_value=100.0, step=0.5, key="pred_hsc_p"
        )

    with c2:
        hsc_b = st.selectbox("12th (HSC) Board", sorted(df["hsc_b"].unique()), key="pred_hsc_b")
        hsc_s = st.selectbox("12th (HSC) Stream", sorted(df["hsc_s"].unique()), key="pred_hsc_s")
        degree_p = st.number_input(
            "Degree Percentage", min_value=0.0, max_value=100.0, step=0.5, key="pred_degree_p"
        )
        degree_t = st.selectbox("Degree Type", sorted(df["degree_t"].unique()), key="pred_degree_t")

    with c3:
        workex = st.selectbox("Work Experience", sorted(df["workex"].unique()), key="pred_workex")
        etest_p = st.number_input(
            "Employability Test Percentage", min_value=0.0, max_value=100.0, step=0.5, key="pred_etest_p"
        )
        specialisation = st.selectbox(
            "MBA Specialization", sorted(df["specialisation"].unique()), key="pred_specialisation"
        )
        mba_p = st.number_input(
            "MBA Percentage", min_value=0.0, max_value=100.0, step=0.5, key="pred_mba_p"
        )

    btn_col1, btn_col2 = st.columns([3, 1])
    with btn_col1:
        submitted = st.form_submit_button("Predict Placement Outcome", type="primary", use_container_width=True)
    with btn_col2:
        st.form_submit_button("Reset Inputs", on_click=_reset_inputs, use_container_width=True)

if submitted:
    student_input = {
        "gender": gender,
        "ssc_p": float(ssc_p),
        "ssc_b": ssc_b,
        "hsc_p": float(hsc_p),
        "hsc_b": hsc_b,
        "hsc_s": hsc_s,
        "degree_p": float(degree_p),
        "degree_t": degree_t,
        "workex": workex,
        "etest_p": float(etest_p),
        "specialisation": specialisation,
        "mba_p": float(mba_p),
    }

    result = predict_placement(student_input, model=model, reference_df=df)
    status = result["predicted_status"]
    p_placed = result["placed_probability"]
    p_not_placed = result["not_placed_probability"]

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    st.subheader("Prediction Result")

    r1, r2, r3 = st.columns(3)
    with r1:
        render_kpi_card("Predicted Placement Status", status, f"Model: {metrics['best_model_name']}")
    with r2:
        p_val = f"{p_placed:.2f}%" if p_placed is not None else "N/A"
        render_kpi_card("Probability of Placement", p_val, "Calibrated P(Placed)")
    with r3:
        np_val = f"{p_not_placed:.2f}%" if p_not_placed is not None else "N/A"
        render_kpi_card("Probability of Not Placement", np_val, "Calibrated P(Not Placed)")

    if status == "Placed":
        st.success(f"Predicted Outcome: **{status}** (Calibrated Probability of Placement: **{p_placed:.2f}%**)")
    else:
        st.error(f"Predicted Outcome: **{status}** (Calibrated Probability of Not Placement: **{p_not_placed:.2f}%**)")

    if p_placed is not None and p_not_placed is not None:
        st.plotly_chart(plot_probability_breakdown(p_placed, p_not_placed), width="stretch")

    st.info(
        "**What Predicted Probability Means:** The percentages above come directly from the saved "
        "`CalibratedClassifierCV` pipeline. They represent how frequently students with similar historical profiles "
        "in the training data were placed—not a certainty or guarantee for an individual candidate."
    )

    st.subheader("Profile Interpretation (vs. Historical Cohort)")
    for note in result["interpretation"]:
        st.markdown(f"- {note}")

    st.warning(
        "**Non-Guarantee Disclaimer:** Predictions are statistical estimates derived from 215 historical student records. "
        "They do not guarantee actual campus placement outcomes, and salary is not predicted for unplaced or hypothetical profiles."
    )
