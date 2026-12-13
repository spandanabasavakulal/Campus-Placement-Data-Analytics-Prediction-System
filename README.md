# 🎓 Campus Placement Data Analytics & Prediction System

### An End-to-End Data Science and Machine Learning Web Application

<p align="center">

**Analyze Historical Campus Recruitment Data • Evaluate Machine Learning Models • Predict Placement Outcomes**

</p>

---

## 📌 1. Project Overview

The **Campus Placement Data Analytics & Prediction System** is an interactive, end-to-end Data Science and Machine Learning application developed using Python, Scikit-learn, Plotly, and Streamlit.

The project analyzes historical campus recruitment data to identify patterns associated with student placements, explore academic and non-academic factors, evaluate multiple classification algorithms, and estimate the probability of placement for a student based on their academic performance and background attributes.

The application combines Exploratory Data Analysis (EDA), data preprocessing, feature engineering, machine learning, model evaluation, probability calibration, fairness diagnostics, and interactive visualization into a single web-based dashboard.

The primary objective is to transform historical student recruitment records into meaningful analytical insights and provide transparent, data-driven placement outcome estimates.

**Project Type:** Data Science | Machine Learning | Predictive Analytics | Interactive Dashboard

**Application Framework:** Streamlit

**Best Performing Model:** Support Vector Machine (SVM)

---

## 🎯 2. Project Objectives

The major objectives of this project are:

1. Analyze historical campus recruitment data to understand student placement patterns.
2. Perform data cleaning, preprocessing, and exploratory data analysis.
3. Identify relationships between academic performance, work experience, specialization, and placement outcomes.
4. Compare five machine learning classification algorithms using identical stratified training and testing splits.
5. Evaluate model performance using accuracy, precision, recall, F1-score, ROC-AUC, and Brier Score.
6. Apply stratified cross-validation to evaluate model stability.
7. Implement probability calibration to obtain probability estimates.
8. Conduct diagnostic fairness analysis across gender groups.
9. Develop an interactive placement prediction application.
10. Present meaningful insights and practical recommendations through a user-friendly dashboard.

---

## 🗂️ 3. Dataset Information

The project uses the **Campus Recruitment / Factors Affecting Campus Placement dataset** obtained from Kaggle.

**Dataset Source:** [Factors Affecting Campus Placement – Kaggle](https://www.kaggle.com/datasets/benroshan/factors-affecting-campus-placement)

### Dataset Summary

| Attribute | Description |
|---|---|
| Dataset Name | Placement Data Full Class |
| Total Records | 215 |
| Total Columns | 15 |
| Duplicate Records | 0 |
| Target Variable | Status |
| Placed Students | 148 |
| Not Placed Students | 67 |
| Dataset Type | Structured Tabular Data |
| Learning Type | Supervised Machine Learning |
| Problem Type | Binary Classification |

### Dataset Features

The dataset contains academic scores, student background information, and placement outcomes.

| Feature | Description |
|---|---|
| sl_no | Student serial number |
| gender | Student gender |
| ssc_p | 10th standard percentage |
| ssc_b | 10th standard board |
| hsc_p | 12th standard percentage |
| hsc_b | 12th standard board |
| hsc_s | 12th standard stream |
| degree_p | Undergraduate degree percentage |
| degree_t | Undergraduate degree type |
| workex | Previous work experience |
| etest_p | Employability test percentage |
| specialisation | MBA specialization |
| mba_p | MBA percentage |
| status | Placement status |
| salary | Salary offered to placed students |

### Target Variable

The target variable is `status`, which contains two classes:

- **Placed:** Student successfully placed.
- **Not Placed:** Student not placed.

### Dataset Distribution

| Placement Status | Number of Students |
|---|---:|
| Placed | 148 |
| Not Placed | 67 |
| Total | 215 |

The `sl_no` column is excluded because it is only an identifier. The `salary` column is also excluded from model training because it represents a post-placement outcome and is unavailable for students who are not placed.

The remaining 12 student attributes are used as model input features.

---

## ⚙️ 4. Technologies & Tools Used

### Programming Language
- Python

### Data Processing and Analysis
- Pandas
- NumPy

### Data Visualization
- Plotly
- Matplotlib
- Seaborn

### Machine Learning
- Scikit-learn
- Support Vector Machine (SVM)
- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)

### Model Processing and Persistence
- Scikit-learn Pipeline
- ColumnTransformer
- StandardScaler
- OneHotEncoder
- SimpleImputer
- CalibratedClassifierCV
- Joblib

### Web Application
- Streamlit

### Development Tools
- Visual Studio Code
- Jupyter Notebook
- Git
- GitHub

---

## 🏗️ 5. System Architecture

The application follows a structured machine learning workflow, starting from raw data collection and ending with an interactive prediction dashboard.

```text
              DATASET
                 |
                 v
       Data Loading & Inspection
                 |
                 v
        Data Preprocessing
                 |
                 v
       Exploratory Data Analysis
                 |
                 v
          Feature Engineering
                 |
                 v
       Stratified Train-Test Split
             80% / 20%
                 |
                 v
        Machine Learning Models
                 |
       +---------+---------+
       |         |         |
       v         v         v
   Logistic   Decision   Random
  Regression   Tree      Forest
       |         |         |
       +---------+---------+
                 |
        +--------+--------+
        |                 |
        v                 v
       SVM               KNN
        |                 |
        +--------+--------+
                 |
                 v
      5-Fold Stratified CV
                 |
                 v
       Model Evaluation
                 |
                 v
       Probability Calibration
                 |
                 v
        Fairness Diagnostics
                 |
                 v
        Best Model Selection
                 |
                 v
       Saved ML Pipeline
          (Joblib)
                 |
                 v
       Streamlit Dashboard
                 |
                 v
       Student Placement
            Prediction
```

---

## 🔬 6. Data Preprocessing & Feature Engineering

Data preprocessing is an important stage of the machine learning pipeline.

The following operations are implemented:

### 6.1 Data Cleaning

- Load the original CSV dataset.
- Inspect dataset dimensions and column types.
- Check missing values and duplicate records.
- Exclude unnecessary identifier columns.
- Exclude salary to prevent target leakage.
- Validate input features before prediction.

### 6.2 Handling Missing Values

The preprocessing pipeline uses:

- **Numerical Features:** Median imputation.
- **Categorical Features:** Most frequent category imputation.

### 6.3 Feature Scaling

StandardScaler is applied to numerical features to bring them onto a comparable scale.

### 6.4 Categorical Encoding

OneHotEncoder is used to transform categorical variables into numerical representations suitable for machine learning algorithms.

### 6.5 Train-Test Split

The dataset is divided using stratified sampling.

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 172 | 80% |
| Testing | 43 | 20% |
| Total | 215 | 100% |

The split uses `random_state=42` to ensure reproducibility.

**Important:** Preprocessing is integrated into Scikit-learn pipelines. Imputation, scaling, and encoding are fitted using training data within the appropriate cross-validation folds to avoid data leakage.

---

## 🤖 7. Machine Learning Algorithms

Five classification algorithms are trained and evaluated.

### 7.1 Logistic Regression

A linear classification algorithm that estimates the probability of a student belonging to a particular placement category.

### 7.2 Decision Tree

A tree-based classification algorithm that makes predictions using feature-based decision rules.

### 7.3 Random Forest

An ensemble learning algorithm that combines multiple decision trees to improve classification performance.

### 7.4 Support Vector Machine (SVM)

A supervised learning algorithm that identifies an optimal decision boundary between placement classes.

The selected SVM model uses probability calibration for probability estimation.

### 7.5 K-Nearest Neighbors (KNN)

A distance-based classification algorithm that predicts the class of a student based on nearby training samples.

---

## 📊 8. Model Evaluation & Performance

All five algorithms are evaluated using identical stratified training and testing splits.

### 8.1 Evaluation Metrics

| Metric | Description |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of predicted positive cases that are correct |
| Recall | Proportion of actual positive cases correctly identified |
| F1-Score | Harmonic mean of precision and recall |
| ROC-AUC | Measures the model's ability to distinguish between classes |
| Brier Score | Measures the quality of predicted probabilities |

### 8.2 Cross-Validation Results

Five-fold Stratified Cross-Validation is used to evaluate model stability.

| Model | Mean CV Accuracy | Mean CV F1 |
|---|---:|---:|
| SVM | 0.8598 | 0.8960 |
| Logistic Regression | 0.8545 | 0.8933 |
| KNN | 0.8314 | 0.8857 |
| Random Forest | 0.8081 | 0.8619 |
| Decision Tree | 0.7666 | 0.8333 |

**Model Selection:** SVM achieved the highest mean five-fold cross-validation F1-score of 0.8960, with a standard deviation of 0.0640. Therefore, SVM was selected as the final model.

### 8.3 Selected Model: SVM

The selected model's held-out test performance is:

| Evaluation Metric | Score |
|---|---:|
| Test Accuracy | 86.05% |
| Test Precision | 0.9000 |
| Test Recall | 0.9000 |
| Test F1-Score | 0.9000 |
| Test ROC-AUC | 0.9077 |
| Test Brier Score | 0.1123 |

The model also achieved a cross-validation Brier Score of 0.1051.

These results represent performance on a small historical dataset and should not be interpreted as guaranteed performance on future recruitment cohorts.

---

## 📈 9. Probability Calibration

The project implements probability calibration to improve the interpretation of predicted placement probabilities.

The selected model uses a calibrated Scikit-learn classification pipeline.

The calibration analysis includes:

- Five-fold out-of-fold probability estimates on the training dataset.
- Calibration curve visualization.
- Held-out test-set probability evaluation.
- Brier Score comparison.
- Comparison between classification accuracy and probability calibration.

### Why Is Probability Calibration Important?

A classification model can correctly predict a student's placement status without producing reliable probability estimates.

Calibration helps assess whether predicted probabilities correspond to observed placement frequencies.

For example, a predicted placement probability of 80% should ideally correspond to an approximately 80% observed placement frequency among comparable predictions over a sufficiently large sample.

Lower Brier Scores indicate better probabilistic performance.

---

## ⚖️ 10. Fairness & Bias Analysis

The application includes a diagnostic fairness analysis to examine differences in historical placement outcomes across gender groups.

The analysis compares:

- Historical placement rates.
- Predicted placement rates.
- True Positive Rate (TPR).
- False Positive Rate (FPR).
- False Negative Rate (FNR).
- Group-level accuracy.
- Group confusion matrices.

It also compares SVM performance with and without the gender feature.

### Purpose

The objective is to understand whether model predictions and historical recruitment patterns differ across demographic groups.

**Responsible-Use Note:** This analysis is educational and diagnostic only. The dataset contains small gender-specific subgroups, which makes fairness estimates sensitive to individual records. Similar metrics do not establish that a model is unbiased.

Gender must not be used for real recruitment screening or automated hiring decisions.

---

## 🖥️ 11. Application Modules & Features

The project contains six interactive Streamlit modules.

### Module 1: Home Dashboard

Provides an overview of the campus recruitment dataset and key placement statistics.

Features:
- Total student records.
- Placed and not-placed student counts.
- Overall placement rate.
- Dataset overview.
- Key placement indicators.
- Summary visualizations.

### Module 2: Exploratory Analysis

Provides detailed exploratory analysis of historical recruitment data.

Features:
- Placement distribution analysis.
- Academic performance comparison.
- Categorical placement rate analysis.
- Salary distribution and outlier analysis.
- Correlation heatmap.
- Academic score comparisons.
- Salary summaries by MBA specialization.

### Module 3: Model Performance

Displays the evaluation results of all five machine learning algorithms.

Features:
- Model performance comparison.
- Accuracy, precision, recall and F1-score.
- ROC-AUC comparison.
- Cross-validation stability analysis.
- Held-out test evaluation.
- Confusion matrix.
- Classification report.
- Probability calibration curves.
- Brier Score comparison.
- Fairness and bias diagnostics.

### Module 4: Placement Prediction

Allows users to enter student academic and background information to estimate placement outcomes.

Input attributes include:
- Gender.
- 10th standard percentage.
- 10th standard board.
- 12th standard percentage.
- 12th standard board.
- 12th standard stream.
- Degree percentage.
- Degree type.
- Work experience.
- Employability test percentage.
- MBA specialization.
- MBA percentage.

Features:
- Interactive student profile form.
- Placement outcome prediction.
- Estimated probability of placement.
- Estimated probability of not being placed.
- Probability breakdown visualization.
- Historical cohort comparison.
- Reset inputs functionality.
- Prediction disclaimers.

### Module 5: Insights & Recommendations

Presents meaningful patterns identified from the historical dataset.

Features:
- Academic performance patterns.
- Work experience associations.
- Specialization-based placement analysis.
- Gender-based historical placement comparisons.
- Salary distribution insights.
- Statistical association versus causation.
- Practical recommendations for students.

### Module 6: About

Provides project documentation within the application.

Features:
- Project introduction.
- System architecture.
- Project objectives.
- Dataset source and schema.
- ML workflow.
- Model selection methodology.
- Technology stack.
- Project limitations.
- Responsible-use statement.

---

## 📁 12. Project Folder Structure

```text
CAMPUS PLACEMENT DATA ANALYTICS &
PREDICTION SYSTEM/
│
├── app.py
│
├── assets/
│   ├── logo.png
│   └── eda/
│       ├── 01_placement_distribution.png
│       ├── 02_academic_scores_by_status.png
│       ├── 03_categorical_placement_rates.png
│       ├── 04_salary_distribution_outliers.png
│       └── 05_correlation_heatmap.png
│
├── data/
│   └── Placement_Data_Full_Class.csv
│
├── models/
│   ├── best_model.pkl
│   └── model_comparison.json
│
├── notebooks/
│   └── eda_and_model_training.ipynb
│
├── pages/
│   ├── 1_Home_Dashboard.py
│   ├── 2_Exploratory_Analysis.py
│   ├── 3_Model_Performance.py
│   ├── 4_Placement_Prediction.py
│   ├── 5_Insights.py
│   └── 6_About.py
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── model_training.py
│   ├── prediction.py
│   ├── ui.py
│   └── visualization.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 🚀 13. Installation & Setup

Follow these steps to run the project locally.

### Prerequisites

Ensure that the following software is installed:

- Python (the version supported by the project's dependencies).
- Git.
- Visual Studio Code or another Python IDE.

### Step 1: Clone the Repository

Open your terminal or PowerShell and execute:

```bash
git clone https://github.com/spandanabasavakulal/Campus-Placement-Data-Analytics-Prediction-System.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Campus-Placement-Data-Analytics-Prediction-System
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

For Windows Command Prompt:

```cmd
venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
streamlit run app.py
```

The application will start locally. Open the URL displayed in your terminal, usually:

```text
http://localhost:8501
```

---

## 🔄 14. Model Training

The trained machine learning pipeline is stored in the `models/` directory.

To retrain the models using the available dataset, execute:

```bash
python -m src.model_training
```

This process runs the model training workflow and regenerates the saved model and model comparison results.

**Note:** The project already includes a trained model. Retraining is optional when you only want to run the dashboard.

---

## 📦 15. Model Persistence

The project uses Joblib to save the trained Scikit-learn pipeline.

Important files:

**`models/best_model.pkl`**

Contains the saved machine learning pipeline used by the placement prediction module.

**`models/model_comparison.json`**

Contains model comparison and evaluation information generated during model training.

Saving the complete pipeline allows the application to reuse the fitted preprocessing and prediction components without repeating model training every time the dashboard starts.

---

## 🔍 16. Key Findings

The exploratory analysis identifies several patterns in the historical recruitment dataset.

1. Academic performance in 10th standard shows a stronger linear association with placement status than MBA percentage in this cohort.
2. Students with prior work experience show a higher historical placement rate than students without prior work experience.
3. MBA specialization groups show differences in historical placement rates.
4. Salary distribution among placed students is right-skewed.
5. Academic and employability test scores show relatively weak linear relationships with salary among placed students.
6. Historical placement patterns should be interpreted as associations rather than causal relationships.

These findings are specific to the dataset and should not be generalized automatically to other institutions or recruitment markets.

---

## ⚠️ 17. Project Limitations

Although the application provides useful analytical insights, it has several limitations.

### 17.1 Small Dataset

The dataset contains only 215 historical student records. This limits the generalizability of the results.

### 17.2 Missing Recruitment Factors

The dataset does not include several factors that may influence placement outcomes, such as:

- Technical and coding skills.
- Internship experience.
- Communication skills.
- Interview performance.
- Company-specific recruitment requirements.
- Industry and economic conditions.

### 17.3 Probability Estimates

Predicted placement probabilities are statistical estimates based on historical observations. They do not guarantee actual placement.

### 17.4 Fairness Limitations

The small demographic subgroups limit the reliability of group-level fairness measurements.

### 17.5 Salary Prediction

Salary is available only for placed students in this dataset. Therefore, the project analyzes salary patterns descriptively and does not predict salaries for unplaced students.

---

## 🔐 18. Responsible Use & Ethical Considerations

This application is developed for academic learning, data analysis, and educational demonstration.

Important considerations:

- Predictions should not be treated as guaranteed outcomes.
- Historical associations should not be interpreted as causal relationships.
- Demographic attributes such as gender must not be used for real hiring or screening decisions.
- Model performance should be re-evaluated using larger and more representative datasets before any real-world application.
- Human judgment and institutional recruitment policies must not be replaced by automated predictions.

---

## 🔮 19. Future Enhancements

Potential future improvements include:

1. Integrating larger and more diverse campus placement datasets.
2. Adding additional academic and skill-based features.
3. Exploring advanced machine learning and ensemble approaches.
4. Improving probability calibration using larger validation datasets.
5. Expanding fairness evaluation across demographic groups.
6. Adding student performance and placement trend comparisons across multiple academic years.
7. Deploying the application on a public cloud platform.
8. Developing additional interactive reports and downloadable analytical summaries.

These are potential extensions and are not claimed as currently implemented features.

---

## 👩‍💻 20. Author & Project Information

**Project Name:** Campus Placement Data Analytics & Prediction System

**Developer:** Spandana Basava Kulal

**Domain:** Computer Science and Engineering – Artificial Intelligence and Machine Learning

**Project Focus:** Data Analytics, Machine Learning, Predictive Modeling, and Interactive Visualization.

**GitHub Repository:**

[Campus Placement Data Analytics & Prediction System](https://github.com/spandanabasavakulal/Campus-Placement-Data-Analytics-Prediction-System)

---

## ⭐ 21. Acknowledgements

- Kaggle for providing the Campus Recruitment dataset.
- Scikit-learn for machine learning algorithms and evaluation tools.
- Streamlit for the interactive application framework.
- Plotly and other Python visualization libraries for data visualization.

---

## 📄 22. License

This project is developed for educational and portfolio purposes. The dataset is sourced from Kaggle and remains subject to its original licensing and usage terms.

---

<p align="center">

**Built with Python, Machine Learning, and Streamlit.**

*Turning Historical Campus Recruitment Data into Meaningful Analytical Insights.*

</p>
