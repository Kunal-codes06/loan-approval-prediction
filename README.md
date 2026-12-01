# 💳 Automated Loan Approval Prediction System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://loan-approval-prediction-gq6jh7m8avjayypdeh3hby.streamlit.app/)

> **🌐 Live Demo:** [https://loan-approval-prediction-gq6jh7m8avjayypdeh3hby.streamlit.app/](https://loan-approval-prediction-gq6jh7m8avjayypdeh3hby.streamlit.app/)

An end-to-end, reproducible Machine Learning system designed to evaluate loan applicant eligibility based on historical credit underwriting records. Built with a modular software architecture, leak-free Scikit-learn pipelines, cross-validation model benchmarking, post-hoc explainability, and an interactive Streamlit web dashboard.

---

## 📌 Project Overview

In commercial retail lending, manual credit evaluation can be labor-intensive and susceptible to subjective variance. This project demonstrates an **audit-ready machine learning pipeline** that evaluates applicant solvency and creditworthiness.

### Key Highlights
* **Zero Data Leakage:** Preprocessing transformations (median imputation, one-hot encoding, and standard scaling) are encapsulated within Scikit-learn `Pipeline` and `ColumnTransformer` constructs, fitted strictly on training folds.
* **Domain Feature Engineering:** Engineered household-level financial indicators (`TotalIncome` and `Loan_to_Income_Ratio`) with safe division and missing value handling.
* **Cross-Validation Benchmarking:** Evaluated 4 classification algorithms using Stratified 5-Fold Cross-Validation, prioritizing **ROC-AUC** over raw accuracy due to class imbalance.
* **Explainability (MDI & Permutation):** Extracted both Gini importance and out-of-sample Permutation Importance on the held-out test set.
* **Interactive UI:** Streamlit web application providing instant assessment, risk scoring, benchmark comparisons, and model governance disclosures.

---

## 🛠️ Technology Stack

| Layer | Tools & Libraries |
| :--- | :--- |
| **Language** | Python 3.13 |
| **Data Processing & Math** | Pandas, NumPy |
| **Machine Learning** | Scikit-learn, Joblib |
| **Visualization & Reporting** | Matplotlib, Seaborn |
| **Application Layer** | Streamlit |

---

## 📂 Project Structure

```text
loan-approval-prediction/
├── .venv/                              # Python virtual environment (ignored by Git)
├── app/
│   └── app.py                          # Streamlit interactive web application
├── data/
│   └── raw/
│       └── loan_data.csv               # Immutable original dataset (614 rows, 13 cols)
├── models/
│   ├── best_model_pipeline.joblib      # Serialized Scikit-learn pipeline (best model)
│   └── model_metadata.json             # Model metrics, feature names, and parameters
├── notebooks/                          # Scratchpad for exploratory notebooks
├── reports/
│   ├── figures/                        # High-resolution diagnostic charts (.png)
│   │   ├── 01_target_distribution.png
│   │   ├── 02_numeric_distributions.png
│   │   ├── 03_categorical_features.png
│   │   ├── 04_credit_history_impact.png
│   │   ├── 05_correlation_heatmap.png
│   │   ├── 06_confusion_matrix.png
│   │   ├── 07_roc_curve.png
│   │   ├── 08_gini_feature_importance.png
│   │   └── 09_permutation_feature_importance.png
│   ├── eda_summary.txt                 # Dataset hygiene and statistical summary
│   ├── feature_importance.csv          # Gini vs Permutation importance values
│   ├── feature_importance_summary.txt  # Detailed explainability & unit analysis
│   ├── model_comparison.csv            # Stratified 5-Fold CV metrics across models
│   └── test_evaluation_report.txt      # Held-out test set classification report
├── src/
│   ├── __init__.py                     # Package initializer
│   ├── eda.py                          # Reusable exploratory analysis module
│   ├── feature_importance.py           # Feature importance & explainability module
│   ├── preprocessor.py                 # Pipeline construction & feature engineering
│   └── train.py                        # Model training, CV benchmark, and export
├── .gitignore                          # Excludes venv, caches, and temp files
├── requirements.txt                    # Pinned project dependencies
└── README.md                           # Portfolio documentation
```

---

## 🚀 Setup & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Kunal-codes06/loan-approval-prediction.git
cd loan-approval-prediction
```

### 2. Set Up a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 💻 How to Run the Project

### Execute the Modular Pipelines:

1. **Run Exploratory Data Analysis (EDA):**
   ```bash
   python src/eda.py
   ```
2. **Test Data Preprocessing & Validation:**
   ```bash
   python src/preprocessor.py
   ```
3. **Train Models & Run 5-Fold Cross-Validation:**
   ```bash
   python src/train.py
   ```
4. **Compute Feature Importance & Explainability:**
   ```bash
   python src/feature_importance.py
   ```

### Launch the Streamlit Web Application:
```bash
streamlit run app/app.py
```
Then open your browser at `http://localhost:8501`.

---

## 📊 Experimental Results & Model Evaluation

### 1. Stratified 5-Fold Cross-Validation (Training Split: 491 rows)
All models were evaluated using Stratified 5-Fold CV. Preprocessing was fitted strictly inside each fold.

| Model | Accuracy (Mean $\pm$ Std) | Precision (Mean $\pm$ Std) | Recall (Mean $\pm$ Std) | F1-Score (Mean $\pm$ Std) | ROC-AUC (Mean $\pm$ Std) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Selected)** | $0.7962 \pm 0.0446$ | $0.7840 \pm 0.0349$ | $0.9733 \pm 0.0236$ | $0.8680 \pm 0.0265$ | **$0.7727 \pm 0.0817$** |
| **Gradient Boosting** | $0.7983 \pm 0.0496$ | $0.7918 \pm 0.0398$ | $0.9615 \pm 0.0222$ | $0.8679 \pm 0.0294$ | **$0.7477 \pm 0.0780$** |
| **Logistic Regression** | $0.7962 \pm 0.0436$ | $0.7826 \pm 0.0341$ | $0.9763 \pm 0.0178$ | $0.8684 \pm 0.0256$ | **$0.7310 \pm 0.0878$** |
| **Decision Tree** | $0.7779 \pm 0.0437$ | $0.7750 \pm 0.0326$ | $0.9556 \pm 0.0263$ | $0.8555 \pm 0.0264$ | **$0.6959 \pm 0.0849$** |

*Selection Rationale:* While raw accuracy was virtually identical across models due to the ~69:31 majority class, **Random Forest achieved the highest Mean CV ROC-AUC (0.7727)**, indicating superior ranking and probability estimation across varying thresholds.

### 2. Held-Out Test Set Performance (123 Applicants)
The selected Random Forest pipeline was evaluated on the untouched 20% test split:

* **Accuracy:** **85.37%**
* **Precision (Approved):** **83.17%**
* **Recall (Approved):** **98.82%**
* **F1-Score:** **90.32%**
* **ROC-AUC:** **0.8848**

#### Confusion Matrix (Threshold = 0.50):
```text
                  Predicted Rejected (0)    Predicted Approved (1)
Actual Rejected (0)        21 (TN)                   17 (FP)
Actual Approved (1)         1 (FN)                   84 (TP)
```

---

## 🔍 Feature Importance & Key Findings

1. **Credit History is the Primary Predictor:**
   * Accounted for **36.74%** of tree split reduction (Gini MDI).
   * Shuffling this feature caused a **0.2756 drop in test ROC-AUC** (Permutation Importance).
2. **Domain Ratio Validation:**
   * `Loan_to_Income_Ratio` ranked as the **#2 most impactful feature** (Gini = 0.1042, Permutation Drop = 0.0495), proving that leverage relative to household income is far more predictive than nominal loan size alone.
3. **Demographic Influence:**
   * Demographic features (`Gender`, `Dependents`, `Education`) exhibited negligible test set permutation impact ($<0.005$ ROC-AUC drop), indicating the model relies predominantly on financial solvency indicators.

---

## ⚠️ Limitations & Ethical Considerations

* **Educational Prototype:** This system is an academic machine learning prototype built on historical benchmark data. It is not an authorized financial advisory service or credit scoring engine.
* **Uncalibrated Probabilities:** Output probabilities reflect empirical ensemble vote fractions rather than actuarially calibrated default probabilities.
* **Historical Bias:** Historical credit records can embed institutional lending disparities. In commercial production, models must undergo rigorous fairness testing (e.g., disparate impact analysis and demographic parity checks).
* **Correlation vs. Causation:** Feature importance reflects observational statistical association, not causal mechanisms.

---

## 📜 License
This project is open-source and available under the [MIT License](LICENSE).
