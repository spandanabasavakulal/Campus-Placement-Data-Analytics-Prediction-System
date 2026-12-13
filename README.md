# Campus Placement Data Analytics & Prediction System

An end-to-end **Data Science, Machine Learning, and Interactive Analytics** web application built with Python, Scikit-learn, Plotly, and Streamlit to analyse historical campus recruitment outcomes and estimate student placement probability.

---

## 1. Problem Statement & Objectives

Campus placement cells and students often lack clear, data-backed visibility into which academic and experiential factors correlate with recruitment outcomes. This system:

- Inspects and preprocesses historical campus recruitment records (`n = 215`) without target leakage.
- Performs comprehensive Exploratory Data Analysis (EDA) across academic scores, work experience, specialization, employability test scores, and placed salaries.
- Benchmarks five classification algorithms using **5-fold Stratified Cross-Validation** and a **held-out stratified test set**.
- Persists the winning Scikit-learn `Pipeline` (`ColumnTransformer` + classifier) via `joblib` and serves real-time predictions through a 6-page interactive **Streamlit** dashboard.

---

## 2. Dataset Information

- **Source:** [Kaggle — Factors Affecting Campus Placement](https://www.kaggle.com/datasets/benroshan/factors-affecting-campus-placement)
- **File:** `data/Placement_Data_Full_Class.csv` (`215` rows × `15` columns, `0` duplicate rows)
- **Target Variable:** `status` (`Placed`: `148` / `68.84%`, `Not Placed`: `67` / `31.16%`)
- **Leakage & Identifier Handling:**
  - `sl_no` is dropped (row identifier).
  - `salary` (`67` missing values, 100% corresponding to `Not Placed`) is **excluded** from placement classification because it is a post-placement outcome, and is analysed descriptively only for placed students (`n = 148`).

---

## 3. Technology Stack

- **Language:** Python 3.14
- **Data Processing:** Pandas, NumPy
- **Visualization:** Plotly, Seaborn, Matplotlib
- **Machine Learning:** Scikit-learn (`Pipeline`, `ColumnTransformer`, `OneHotEncoder`, `StandardScaler`, `StratifiedKFold`, `CalibratedClassifierCV`)
- **Persistence:** Joblib
- **Dashboard:** Streamlit
- **Notebook:** Jupyter (`nbformat`, `ipykernel`)

---

## 4. Project Architecture

```text
CAMPUS PLACEMENT DATA ANALYTICS & PREDICTION SYSTEM/
├── app.py                              # Streamlit entry point & executive overview
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── data/
│   └── Placement_Data_Full_Class.csv   # Kaggle Campus Recruitment dataset
├── notebooks/
│   └── eda_and_model_training.ipynb    # Interactive EDA & training notebook
├── models/
│   ├── best_model.pkl                  # Saved Scikit-learn Pipeline (Joblib)
│   └── model_comparison.json           # Saved CV & test evaluation metrics
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py           # Loading, validation, IQR outliers, ColumnTransformer
│   ├── eda.py                          # Statistical summaries & static Seaborn charts
│   ├── model_training.py               # 5-model stratified CV & test evaluation
│   ├── prediction.py                   # Inference & profile interpretation
│   ├── visualization.py                # Interactive Plotly chart builders
│   └── ui.py                           # Shared Streamlit styling & cached loaders
├── pages/
│   ├── 1_Home_Dashboard.py             # KPI cards, cohort filters & schema
│   ├── 2_Exploratory_Analysis.py       # Interactive EDA & salary analysis
│   ├── 3_Model_Performance.py          # Model comparison, confusion matrix & reports
│   ├── 4_Placement_Prediction.py       # Interactive placement prediction form
│   ├── 5_Insights.py                   # Data-driven findings (correlation vs causation)
│   └── 6_About.py                      # Methodology, stack & limitations
└── assets/
    ├── logo.png                        # Dashboard sidebar logo
    └── eda/                            # Saved EDA figures
```

---

## 5. Installation & Execution (Windows PowerShell)

1. **Navigate to the project directory:**
   ```powershell
   cd "c:\Users\HP\Desktop\CAMPUS PLACEMENT DATA ANALYTICS & PREDICTION SYSTEM"
   ```

2. **(Optional) Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Place the dataset:**
   Ensure `Placement_Data_Full_Class.csv` is inside `data/`.

5. **Run preprocessing, EDA, and model training (generates `models/best_model.pkl` and `assets/eda/*.png`):**
   ```powershell
   python -m src.data_preprocessing
   python -m src.eda
   python -m src.model_training
   python -m src.prediction
   ```

6. **Launch the Streamlit dashboard:**
   ```powershell
   streamlit run app.py
   ```

---

## 6. Machine Learning Methodology & Results

- **Split:** Stratified 80/20 split (`172` training / `43` held-out test, `random_state=42`).
- **Cross-Validation:** 5-fold `StratifiedKFold` inside `Pipeline` so imputation, scaling, and encoding are fit strictly on training folds.
- **Model Comparison (Actual Observed Results):**

| Model | CV Accuracy | CV F1 | CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SVM (Calibrated RBF)** | **0.8598** | **0.8960** | 0.9216 | **0.8605** | 0.9000 | 0.9000 | 0.9000 | 0.9077 |
| Logistic Regression | 0.8545 | 0.8933 | **0.9402** | **0.8605** | **0.9286** | 0.8667 | 0.8966 | **0.9410** |
| KNN (`k=7`) | 0.8314 | 0.8857 | 0.8923 | 0.8372 | 0.8710 | 0.9000 | 0.8852 | 0.8936 |
| Random Forest | 0.8081 | 0.8619 | 0.9088 | **0.8605** | 0.8529 | **0.9667** | **0.9062** | 0.9385 |
| Decision Tree | 0.7666 | 0.8333 | 0.7863 | 0.7442 | 0.7714 | 0.9000 | 0.8308 | 0.6987 |

- **Selected Model:** **SVM (Calibrated RBF)** — achieved the highest 5-fold Stratified CV F1-score (`0.8960`) and CV accuracy (`0.8598`), with balanced held-out test performance (`86.05%` accuracy, `0.9000` precision, `0.9000` recall, `0.9000` F1, `0.9077` ROC-AUC).

---

## 7. Limitations & Disclaimer

- The dataset contains only `215` records from a single cohort, limiting generalization to other institutions or hiring cycles.
- Important real-world factors (internships, coding/technical skills, communication, macroeconomic conditions) are absent from the dataset.
- Predictions are statistical estimates and **do not guarantee** actual placement.

---

## 8. Screenshots

*(Run `streamlit run app.py` locally to capture dashboard screenshots for your portfolio.)*

---

## 9. Future Enhancements

- Add SHAP/permutation feature importance explanations per prediction.
- Support batch CSV upload for predicting placement cohorts.
- Incorporate hyperparameter tuning (`GridSearchCV`) when larger multi-year datasets are available.
