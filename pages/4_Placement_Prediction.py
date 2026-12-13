"""Page 4: Interactive Student Placement Prediction Module."""

from __future__ import annotations

import streamlit as st

from src.prediction import predict_placement
from src.ui import get_cached_dataset, get_cached_metrics, get_cached_model, render_kpi_card, setup_page

setup_page("Placement Prediction", icon="🎯")

st.title("🎯 Student Placement Prediction")
st.markdown(
    "Enter a student's academic scores and background attributes to estimate placement likelihood "
    "using the saved **Scikit-learn Pipeline** (`models/best_model.pkl`)."
)

df = get_cached_dataset()
model = get_cached_model()
metrics = get_cached_metrics()

st.caption(f"Active Model: **{metrics['best_model_name']}** (fitted on {metrics['train_size']} stratified training records)")

with st.form("prediction_form"):
    st.subheader("Student Profile")
    c1, c2, c3 = st.columns(3)

    with c1:
        gender = st.selectbox("Gender", sorted(df["gender"].unique()), help="M = Male, F = Female")
        ssc_p = st.number_input("10th (SSC) Percentage", min_value=0.0, max_value=100.0, value=70.0, step=0.5)
        ssc_b = st.selectbox("10th (SSC) Board", sorted(df["ssc_b"].unique()))
        hsc_p = st.number_input("12th (HSC) Percentage", min_value=0.0, max_value=100.0, value=70.0, step=0.5)

    with c2:
        hsc_b = st.selectbox("12th (HSC) Board", sorted(df["hsc_b"].unique()))
        hsc_s = st.selectbox("12th (HSC) Stream", sorted(df["hsc_s"].unique()))
        degree_p = st.number_input("Degree Percentage", min_value=0.0, max_value=100.0, value=68.0, step=0.5)
        degree_t = st.selectbox("Degree Type", sorted(df["degree_t"].unique()))

    with c3:
        workex = st.selectbox("Work Experience", sorted(df["workex"].unique()))
        etest_p = st.number_input("Employability Test Percentage", min_value=0.0, max_value=100.0, value=72.0, step=0.5)
        specialisation = st.selectbox("MBA Specialization", sorted(df["specialisation"].unique()))
        mba_p = st.number_input("MBA Percentage", min_value=0.0, max_value=100.0, value=62.5, step=0.5)

    submitted = st.form_submit_button("Predict Placement Outcome", type="primary", use_container_width=True)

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

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    st.subheader("Prediction Result")

    r1, r2, r3 = st.columns(3)
    with r1:
        render_kpi_card("Predicted Status", status, f"Model: {metrics['best_model_name']}")
    with r2:
        conf_val = f"{result['confidence']:.2f}%" if result["confidence"] is not None else "N/A"
        render_kpi_card("Prediction Confidence", conf_val, "Calibrated class probability")
    with r3:
        p_prob = f"{result['placed_probability']:.2f}%" if result["placed_probability"] is not None else "N/A"
        render_kpi_card("P(Placed)", p_prob, f"P(Not Placed): {result['not_placed_probability']:.2f}%")

    if status == "Placed":
        st.success(f"The model estimates **Placed** with **{result['confidence']:.2f}%** confidence.")
    else:
        st.error(f"The model estimates **Not Placed** with **{result['confidence']:.2f}%** confidence.")

    if result["placed_probability"] is not None:
        st.progress(int(round(result["placed_probability"])))

    st.subheader("Profile Interpretation (vs. Historical Cohort)")
    for note in result["interpretation"]:
        st.markdown(f"- {note}")

    st.warning(
        "**Disclaimer:** Predictions are statistical estimates based on 215 historical student records. "
        "They do not guarantee actual campus placement outcomes, and salary is not predicted for unplaced or hypothetical profiles."
    )
