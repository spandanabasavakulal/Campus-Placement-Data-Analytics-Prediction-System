"""Page 6: About Project, Architecture, Methodology, and Responsible Use."""

from __future__ import annotations

import streamlit as st

from src.ui import get_cached_metrics, setup_page

setup_page("About Project", icon="ℹ️")

metrics = get_cached_metrics()

st.title("ℹ️ About the Project")
st.markdown(
    "**Campus Placement Data Analytics & Prediction System** is a portfolio-grade "
    "Data Science & Machine Learning web application built to analyse historical campus recruitment "
    "data and provide transparent, leak-free placement outcome estimates."
)

st.subheader("System Architecture")
st.markdown(
    """
    ```text
    CSV Dataset (Placement_Data_Full_Class.csv, n=215)
        │
        ▼
    Data Preprocessing (Drop sl_no & salary, IQR Check, Stratified 80/20 Split)
        │
        ├──► Exploratory Data Analysis (Academic, WorkEx, Specialization, Salary [Placed Only])
        │
        ▼
    Feature Engineering (ColumnTransformer: Median/Mode Imputation, StandardScaler, OneHotEncoder)
        │
        ▼
    Model Training (Logistic Regression, Decision Tree, Random Forest, Calibrated SVM, KNN)
        │
        ▼
    5-Fold Stratified Cross-Validation & Held-Out Test Evaluation (Accuracy, F1, ROC-AUC, Brier, Fairness)
        │
        ▼
    Saved ML Pipeline (models/best_model.pkl via Joblib + models/model_comparison.json)
        │
        ▼
    Streamlit Analytics & Prediction Dashboard (6 Interactive Modules)
    ```
    """
)

c1, c2 = st.columns(2)
with c1:
    st.subheader("Project Objectives")
    st.markdown(
        """
        - Inspect and preprocess historical campus recruitment records without target leakage.
        - Identify academic, experiential, and specialization factors associated with placement and salary.
        - Benchmark five classification algorithms using identical stratified cross-validation folds and a held-out test set.
        - Evaluate probability calibration and diagnostic gender-group fairness metrics.
        - Deliver an interactive, executive-grade Streamlit analytics and prediction application.
        """
    )

    st.subheader("Dataset Source & Schema")
    st.markdown(
        f"""
        - **Source:** [Kaggle — Factors Affecting Campus Placement](https://www.kaggle.com/datasets/benroshan/factors-affecting-campus-placement)
        - **Size:** `{metrics['dataset_size']}` student records, `15` columns (`0` duplicates).
        - **Target:** `status` (`Placed`: 148 / `Not Placed`: 67).
        - **Excluded Columns:** `sl_no` (identifier) and `salary` (post-placement outcome, `NaN` for unplaced students).
        """
    )

    st.subheader("Technology Stack")
    st.markdown(
        """
        - **Language:** Python 3.14
        - **Data Processing:** Pandas, NumPy
        - **Visualization:** Plotly, Seaborn, Matplotlib
        - **Machine Learning:** Scikit-learn (`Pipeline`, `ColumnTransformer`, `StratifiedKFold`, `CalibratedClassifierCV`)
        - **Persistence:** Joblib
        - **Dashboard:** Streamlit
        """
    )

with c2:
    st.subheader("ML Workflow & Model Selection Methodology")
    st.markdown(
        f"""
        1. **Leak-Free Split:** Stratified 80/20 split (`{metrics['train_size']}` train / `{metrics['test_size']}` held-out test, `random_state={metrics['random_state']}`).
        2. **Pipeline Isolation:** `ColumnTransformer` (median imputation + `StandardScaler` where required; mode imputation + `OneHotEncoder`) is fitted strictly inside each CV fold and on `X_train`.
        3. **5-Fold Stratified CV:** Evaluates Accuracy, Precision, Recall, F1-Score, ROC-AUC, and out-of-fold Brier Score across all 5 candidate models.
        4. **Selection Criterion:** **{metrics['best_model_name']}** was selected via {metrics['selection_criterion']}.
        5. **Read-Only Test Evaluation:** The held-out test set is used strictly once for final reporting—never for fitting or tuning.
        """
    )

    st.subheader("Repository")
    st.markdown(
        "- **GitHub Repository:** `https://github.com/spandanabasavakulal/Campus-Placement-Data-Analytics-Prediction-System.git`"
    )

st.subheader("Project Limitations & Responsible-Use Statement")
st.warning(
    """
    1. **Small Sample Size (`n = 215`):** Generalization to other universities, graduating cohorts, or hiring markets is limited.
    2. **Missing Domain Signals:** Internships, technical/coding skills, communication skills, and macroeconomic conditions are absent from the dataset.
    3. **Probabilistic Estimates Only:** Model outputs reflect historical statistical patterns and **cannot guarantee** actual placement.
    4. **Responsible Use:** This system is an educational and analytical tool. Predictions—and especially demographic attributes such as `gender`—must **not** be used for automated recruitment screening or hiring decisions.
    5. **No Salary Prediction for Unplaced Profiles:** Because `salary` is only observed for the 148 placed students, compensation is analysed descriptively rather than predicted for unplaced students.
    """
)
