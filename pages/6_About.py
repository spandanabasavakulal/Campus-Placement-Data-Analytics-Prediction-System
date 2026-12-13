"""Page 6: About Project, Methodology, and Limitations."""

from __future__ import annotations

import streamlit as st

from src.ui import get_cached_metrics, setup_page

setup_page("About Project", icon="ℹ️")

metrics = get_cached_metrics()

st.title("ℹ️ About the Project")
st.markdown(
    "**Campus Placement Data Analytics and Prediction System** is a production-structured "
    "Data Science & Machine Learning web application built to analyse historical campus recruitment "
    "data and provide transparent, leak-free placement outcome estimates."
)

c1, c2 = st.columns(2)
with c1:
    st.subheader("Project Objectives")
    st.markdown(
        """
        - Inspect and preprocess real-world campus recruitment records without target leakage.
        - Identify academic, experiential, and specialization factors associated with placement and salary.
        - Benchmark five classification algorithms using stratified cross-validation and a held-out test set.
        - Deliver an interactive, executive-grade Streamlit analytics and prediction product.
        """
    )

    st.subheader("Technology Stack")
    st.markdown(
        """
        - **Language:** Python 3.14
        - **Data Processing:** Pandas, NumPy
        - **Visualization:** Plotly, Seaborn, Matplotlib
        - **Machine Learning:** Scikit-learn (`ColumnTransformer`, `Pipeline`, `StratifiedKFold`, `CalibratedClassifierCV`)
        - **Model Persistence:** Joblib (`models/best_model.pkl`)
        - **Dashboard:** Streamlit
        """
    )

with c2:
    st.subheader("Dataset & Methodology")
    st.markdown(
        f"""
        - **Source:** Kaggle Campus Recruitment Dataset (`Placement_Data_Full_Class.csv`, `{metrics['dataset_size']}` records, `15` columns).
        - **Leakage Prevention:** Dropped `sl_no` (identifier) and excluded `salary` (post-placement outcome, `NaN` for all 67 unplaced students).
        - **Split Strategy:** Stratified 80/20 split (`{metrics['train_size']}` train / `{metrics['test_size']}` test, `random_state={metrics['random_state']}`).
        - **Preprocessing:** Median imputation + `StandardScaler` (for linear/distance/margin models) on numerical features; most-frequent imputation + `OneHotEncoder(handle_unknown="ignore", drop="if_binary")` on categorical features.
        - **Models Evaluated:** Logistic Regression, Decision Tree, Random Forest, SVM (calibrated RBF), and K-Nearest Neighbors.
        - **Selected Model:** **{metrics['best_model_name']}** ({metrics['selection_criterion']}).
        """
    )

st.subheader("Project Limitations & Responsible Use")
st.warning(
    """
    1. **Small Sample Size (`n = 215`):** Generalization to other universities, graduating years, or job markets is limited.
    2. **Missing Domain Signals:** The dataset does not include internships, technical/coding skills, communication scores, or company/macroeconomic conditions.
    3. **Probabilistic Estimates Only:** Model outputs reflect historical statistical patterns and **cannot guarantee** actual placement.
    4. **No Salary Prediction for Unplaced/Hypothetical Profiles:** Because `salary` is only observed for the 148 placed students, salary is analysed descriptively rather than predicted for unplaced students.
    """
)
