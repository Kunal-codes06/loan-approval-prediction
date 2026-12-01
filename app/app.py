"""
Loan Approval Prediction - Interactive Streamlit Dashboard.

This application provides:
1. An interactive applicant input form for loan eligibility assessment.
2. Direct inference through the complete Scikit-learn pipeline (models/best_model_pipeline.joblib).
3. Transparent model predictions and estimated approval probabilities.
4. An Insights dashboard with model benchmarks, evaluation curves, and feature importances.
5. Critical disclosures on model limitations, calibration, and ethical considerations.
"""

import json
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple
import joblib
import pandas as pd
import streamlit as st

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# File paths resolved relative to project root
MODEL_PATH = PROJECT_ROOT / "models" / "best_model_pipeline.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
COMPARISON_CSV = PROJECT_ROOT / "reports" / "model_comparison.csv"
IMPORTANCE_CSV = PROJECT_ROOT / "reports" / "feature_importance.csv"
CONFUSION_MATRIX_IMG = PROJECT_ROOT / "reports" / "figures" / "06_confusion_matrix.png"
ROC_CURVE_IMG = PROJECT_ROOT / "reports" / "figures" / "07_roc_curve.png"
GINI_IMG = PROJECT_ROOT / "reports" / "figures" / "08_gini_feature_importance.png"
PERM_IMG = PROJECT_ROOT / "reports" / "figures" / "09_permutation_feature_importance.png"


@st.cache_resource(show_spinner="Loading machine learning pipeline...")
def load_model_pipeline():
    """Load serialized end-to-end pipeline."""
    if not MODEL_PATH.is_file():
        return None, f"Model file not found at: {MODEL_PATH.resolve()}"
    try:
        pipeline = joblib.load(MODEL_PATH)
        return pipeline, None
    except Exception as e:
        return None, f"Error loading pipeline: {str(e)}"


@st.cache_data(show_spinner=False)
def load_metadata() -> Tuple[Optional[Dict], Optional[str]]:
    """Load model metadata JSON."""
    if not METADATA_PATH.is_file():
        return None, f"Metadata file not found at: {METADATA_PATH.resolve()}"
    try:
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            return json.load(f), None
    except Exception as e:
        return None, f"Error reading metadata: {str(e)}"


@st.cache_data(show_spinner=False)
def load_comparison_data() -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Load cross-validation comparison results."""
    if not COMPARISON_CSV.is_file():
        return None, f"Comparison file not found at: {COMPARISON_CSV.resolve()}"
    try:
        return pd.read_csv(COMPARISON_CSV), None
    except Exception as e:
        return None, f"Error reading comparison CSV: {str(e)}"


@st.cache_data(show_spinner=False)
def load_feature_importance_data() -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Load feature importance results."""
    if not IMPORTANCE_CSV.is_file():
        return None, f"Feature importance file not found at: {IMPORTANCE_CSV.resolve()}"
    try:
        return pd.read_csv(IMPORTANCE_CSV), None
    except Exception as e:
        return None, f"Error reading feature importance CSV: {str(e)}"


def main():
    st.set_page_config(
        page_title="Loan Approval Prediction System",
        page_icon="💳",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Load artifacts
    pipeline, model_err = load_model_pipeline()
    metadata, meta_err = load_metadata()
    comparison_df, comp_err = load_comparison_data()
    importance_df, imp_err = load_feature_importance_data()

    # Sidebar: Model and System Overview
    with st.sidebar:
        st.title("💳 Loan Prediction System")
        st.markdown("**Internship Machine Learning Project**")
        st.divider()

        if metadata:
            st.markdown("### 🤖 Production Model Info")
            st.success(f"**Model:** {metadata.get('model_name', 'Random Forest')}")
            st.info(f"**Selection Metric:** {metadata.get('selection_metric', 'Mean CV ROC-AUC')}")

            test_perf = metadata.get("test_performance", {})
            st.markdown("#### Test Set Performance")
            st.metric("Test ROC-AUC", f"{test_perf.get('roc_auc', 0.0):.4f}")
            st.metric("Test Accuracy", f"{test_perf.get('accuracy', 0.0) * 100:.2f}%")
            st.metric("Test Recall (Approved)", f"{test_perf.get('recall', 0.0) * 100:.2f}%")
        else:
            st.warning("Model metadata is currently unavailable.")

        st.divider()
        st.caption(
            "⚠️ **Disclaimer:** This application is an educational prototype built for "
            "academic demonstration. It does not issue binding financial decisions."
        )

    # Main Header
    st.title("🏦 Automated Loan Approval Risk Assessment")
    st.markdown(
        "Evaluate loan applicant eligibility using an end-to-end Machine Learning pipeline "
        "trained on historical credit underwriting data."
    )

    if model_err:
        st.error(f"❌ {model_err}")
        st.stop()

    # Application Navigation Tabs
    tab_assessment, tab_benchmarks, tab_explainability, tab_limitations = st.tabs([
        "📋 Loan Eligibility Assessment",
        "📊 Model Performance & Benchmarks",
        "🔍 Feature Importance & Explainability",
        "⚠️ System Limitations & Governance",
    ])

    # -------------------------------------------------------------------------
    # TAB 1: APPLICANT ASSESSMENT FORM
    # -------------------------------------------------------------------------
    with tab_assessment:
        st.subheader("Applicant Financial & Demographic Profile")
        st.markdown(
            "Enter the applicant's details below to evaluate the loan request against the trained model."
        )

        with st.form("loan_application_form"):
            col1, col2 = st.columns(2)

            with col1:
                st.markdown("##### 👤 Applicant & Household Demographics")
                gender = st.selectbox("Gender", options=["Male", "Female"], index=0)
                married = st.selectbox("Marital Status", options=["Yes", "No"], index=0)
                dependents = st.selectbox("Number of Dependents", options=["0", "1", "2", "3+"], index=0)
                education = st.selectbox("Education Level", options=["Graduate", "Not Graduate"], index=0)
                self_employed = st.selectbox("Self-Employed Status", options=["No", "Yes"], index=0)
                property_area = st.selectbox("Property Area", options=["Semiurban", "Urban", "Rural"], index=0)

            with col2:
                st.markdown("##### 💵 Financial & Loan Parameters")
                applicant_income = st.number_input(
                    "Applicant Monthly Income ($)",
                    min_value=0.0,
                    max_value=100000.0,
                    value=5000.0,
                    step=250.0,
                    help="Primary applicant's gross monthly income."
                )
                coapplicant_income = st.number_input(
                    "Co-applicant Monthly Income ($)",
                    min_value=0.0,
                    max_value=100000.0,
                    value=1500.0,
                    step=250.0,
                    help="Secondary co-borrower monthly income (enter 0 if none)."
                )
                loan_amount = st.number_input(
                    "Loan Amount Requested (in thousands of $)",
                    min_value=1.0,
                    max_value=1000.0,
                    value=150.0,
                    step=5.0,
                    help="Requested loan principal (e.g., 150 = $150,000)."
                )
                loan_term = st.number_input(
                    "Loan Repayment Term (in months)",
                    min_value=12.0,
                    max_value=480.0,
                    value=360.0,
                    step=12.0,
                    help="Standard tenure: 360 months = 30 years, 180 months = 15 years."
                )
                credit_history_label = st.radio(
                    "Credit History Status",
                    options=[
                        "1.0 - Meets Credit Guidelines (Good Credit)",
                        "0.0 - Fails Credit Guidelines (Poor/No Credit)",
                    ],
                    index=0,
                    help="Whether the borrower meets the lender's credit bureau guidelines."
                )

            st.divider()
            submit_button = st.form_submit_button("🚀 Evaluate Loan Application", use_container_width=True)

        if submit_button:
            # Map credit history selection to float expected by pipeline
            credit_history = 1.0 if "1.0" in credit_history_label else 0.0

            # Construct DataFrame matching the exact feature schema of training data
            input_df = pd.DataFrame([{
                "Gender": gender,
                "Married": married,
                "Dependents": dependents,
                "Education": education,
                "Self_Employed": self_employed,
                "ApplicantIncome": float(applicant_income),
                "CoapplicantIncome": float(coapplicant_income),
                "LoanAmount": float(loan_amount),
                "Loan_Amount_Term": float(loan_term),
                "Credit_History": float(credit_history),
                "Property_Area": property_area,
            }])

            # Calculate helper financial ratios for display
            total_income = applicant_income + coapplicant_income
            lti_ratio = (loan_amount * 1000.0) / total_income if total_income > 0 else 0.0

            # Model Inference
            try:
                prediction = pipeline.predict(input_df)[0]
                probabilities = pipeline.predict_proba(input_df)[0]
                prob_rejected = float(probabilities[0])
                prob_approved = float(probabilities[1])
            except Exception as e:
                st.error(f"Inference error encountered: {str(e)}")
                st.stop()

            st.markdown("### 🎯 Model Assessment Results")

            # Display Decision Card
            res_col1, res_col2 = st.columns([1, 1])

            with res_col1:
                if prediction == 1:
                    st.success("### ✅ Model Prediction: APPROVED")
                    st.markdown(
                        f"The model estimates an **{prob_approved * 100:.1f}% probability of approval** "
                        f"(at the standard 0.50 decision boundary)."
                    )
                else:
                    st.error("### ❌ Model Prediction: REJECTED")
                    st.markdown(
                        f"The model estimates a **{prob_rejected * 100:.1f}% probability of rejection** "
                        f"(at the standard 0.50 decision boundary)."
                    )

                st.progress(prob_approved, text=f"Approval Probability: {prob_approved * 100:.1f}%")

            with res_col2:
                st.markdown("##### 📌 Key Profile Metrics")
                st.write(f"• **Household Monthly Income:** ${total_income:,.2f}")
                st.write(f"• **Requested Principal:** ${loan_amount * 1000:,.2f}")
                st.write(f"• **Loan-to-Monthly-Income:** {lti_ratio:.1f}x monthly income")
                st.write(f"• **Credit History:** {'Qualifying Record (1.0)' if credit_history == 1.0 else 'Non-qualifying / Adverse (0.0)'}")

            st.divider()

            # Important Statistical Disclaimers
            st.info(
                "**Contextual Interpretation:**\n\n"
                "- **Model Output vs. Lending Decision:** This prediction is a probabilistic estimate generated by a "
                "machine learning model. In commercial banking, human underwriters evaluate debt-to-income (DTI), "
                "tax filings, collateral appraisals, and regulatory credit standards before issuing a commitment.\n"
                "- **Uncalibrated Probabilities:** The probability values shown are the empirical vote fractions "
                "from the Random Forest ensemble. They have not undergone post-hoc calibration (such as Platt scaling "
                "or Isotonic regression) and should not be treated as true default risk probabilities.\n"
                "- **Credit History Influence:** EDA and feature importance confirm that credit history is the single "
                "most influential factor in the training data; applicants with non-qualifying credit history have historically "
                "faced over 92% rejection rates."
            )

    # -------------------------------------------------------------------------
    # TAB 2: MODEL PERFORMANCE & BENCHMARKING
    # -------------------------------------------------------------------------
    with tab_benchmarks:
        st.subheader("Model Benchmarking & Test Set Evaluation")
        st.markdown(
            "Evaluation metrics generated from **Stratified 5-Fold Cross-Validation** (training split) "
            "and evaluated on the **untouched held-out test set** (123 applicants)."
        )

        # High-level Metrics Cards
        if metadata:
            test_perf = metadata.get("test_performance", {})
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Test Accuracy", f"{test_perf.get('accuracy', 0.0) * 100:.2f}%")
            m2.metric("Test ROC-AUC", f"{test_perf.get('roc_auc', 0.0):.4f}")
            m3.metric("Test F1-Score", f"{test_perf.get('f1', 0.0):.4f}")
            m4.metric("Test Recall", f"{test_perf.get('recall', 0.0) * 100:.2f}%")
            m5.metric("Test Precision", f"{test_perf.get('precision', 0.0) * 100:.2f}%")

        st.divider()

        # Model Comparison Table
        st.markdown("#### 🏆 Cross-Validation Comparison Across 4 Models")
        st.markdown(
            "Models were benchmarked using identical Stratified 5-Fold CV splits. The entire preprocessing pipeline "
            "was fitted inside each fold to ensure **100% zero data leakage**."
        )

        if comparison_df is not None:
            # Format comparison table cleanly
            disp_df = comparison_df.copy()
            for col in disp_df.columns:
                if col != "Model":
                    disp_df[col] = disp_df[col].apply(lambda x: f"{x:.4f}")
            st.dataframe(disp_df, use_container_width=True)
            st.caption(
                "Sorted by Mean CV ROC-AUC (descending). Random Forest achieved the highest ROC-AUC (0.7727) "
                "and superior discrimination over Logistic Regression and Decision Trees."
            )
        else:
            st.warning(comp_err)

        st.divider()

        # Evaluation Visualizations
        st.markdown("#### 📈 Test Set Diagnostic Curves")
        c1, c2 = st.columns(2)

        with c1:
            if CONFUSION_MATRIX_IMG.is_file():
                st.image(str(CONFUSION_MATRIX_IMG), caption="Test Set Confusion Matrix (Threshold = 0.50)", use_container_width=True)
                st.markdown(
                    "**Confusion Matrix Analysis:**\n"
                    "- **True Positives (84):** 84 out of 85 eligible applicants approved (Recall = 98.8%).\n"
                    "- **False Positives (17):** 17 non-creditworthy applicants approved at default threshold.\n"
                    "- **False Negatives (1):** Only 1 eligible applicant was denied."
                )
            else:
                st.info("Confusion matrix image not found.")

        with c2:
            if ROC_CURVE_IMG.is_file():
                st.image(str(ROC_CURVE_IMG), caption="Test Set Receiver Operating Characteristic (ROC) Curve", use_container_width=True)
                st.markdown(
                    "**ROC Curve Analysis:**\n"
                    "- **AUC = 0.88:** Demonstrates strong discriminative ability across various decision thresholds.\n"
                    "- A commercial lender could raise the decision threshold (e.g., to 0.65) to reduce False Positives."
                )
            else:
                st.info("ROC curve image not found.")

    # -------------------------------------------------------------------------
    # TAB 3: FEATURE IMPORTANCE & EXPLAINABILITY
    # -------------------------------------------------------------------------
    with tab_explainability:
        st.subheader("Model Interpretability & Feature Importance")
        st.markdown(
            "Understanding which applicant features influence the Random Forest decisions using both "
            "**In-Sample Gini Impurity (MDI)** and **Out-of-Sample Permutation Feature Importance**."
        )

        col_imp1, col_imp2 = st.columns(2)

        with col_imp1:
            if GINI_IMG.is_file():
                st.image(str(GINI_IMG), caption="Gini Feature Importance (Training Set)", use_container_width=True)
            else:
                st.info("Gini importance plot not found.")

        with col_imp2:
            if PERM_IMG.is_file():
                st.image(str(PERM_IMG), caption="Permutation Importance (Held-Out Test Set)", use_container_width=True)
            else:
                st.info("Permutation importance plot not found.")

        st.divider()

        st.markdown("#### 📋 Comprehensive Feature Importance Table")
        if importance_df is not None:
            st.dataframe(
                importance_df.style.format({
                    "Gini_Importance": "{:.4f}",
                    "Permutation_Importance_Mean": "{:.4f}",
                    "Permutation_Importance_Std": "{:.4f}",
                }),
                use_container_width=True
            )
        else:
            st.warning(imp_err)

        st.markdown("#### 📐 Unit Consistency & Domain Feature Analysis")
        st.markdown(
            """
            * **`Credit_History` Dominance:** Accounting for ~36.7% of all tree split reductions and a 0.276 drop in test ROC-AUC, 
              meeting credit guidelines is the primary gatekeeper feature in historical lending decisions.
            * **`Loan_to_Income_Ratio` Validation:** The engineered ratio `(LoanAmount * 1000) / TotalIncome` ranks as the **#2 most important feature** 
              in both methods, confirming that relative leverage is far more predictive than nominal loan amount alone.
            * **Unit Note:** `LoanAmount` is multiplied by 1000 to convert thousands into standard currency units. Because income is monthly, 
              the resulting figure represents *Loan Principal to Monthly Household Income*.
            """
        )

    # -------------------------------------------------------------------------
    # TAB 4: SYSTEM LIMITATIONS & GOVERNANCE
    # -------------------------------------------------------------------------
    with tab_limitations:
        st.subheader("System Limitations, Governance & Ethical Disclosures")
        st.markdown(
            "Responsible AI deployment requires candid documentation of dataset boundaries, "
            "algorithmic limitations, and fairness risks."
        )

        st.markdown(
            """
            ##### 1. Historical Dataset Bias & Fairness
            * **Demographic Variables:** The dataset includes attributes like `Gender`, `Married`, and `Dependents`. In regulated lending 
              (e.g., the US Equal Credit Opportunity Act - ECOA), using protected demographic characteristics in credit underwriting is restricted.
            * **Correlation vs. Causation:** High feature importance indicates statistical association in historical data, *not* a causal link. 
              The model does not prove that an applicant was approved *because* of their demographics.

            ##### 2. Probability Calibration
            * **Vote Fraction vs. Calibrated Risk:** Random Forest `predict_proba` returns the percentage of individual decision trees that voted 
              for approval. These empirical scores have not been calibrated against real default incidence using isotonic regression or Platt scaling. 
              They should be interpreted as relative confidence scores rather than actuarial probabilities.

            ##### 3. Out-of-Distribution Inputs
            * The model was trained on 491 loan applications with income and loan values from a specific economic period.
            * Extreme inputs (e.g., monthly income over $100,000 or negative values) or changing macroeconomic interest rate environments 
              represent data distribution shift, where model reliability degrades.

            ##### 4. Production Readiness
            * **Educational Prototype:** This system demonstrates end-to-end machine learning engineering (reproducible pipelines, 
              leakage-free cross-validation, modular architecture, and interpretability). It is **not** a production credit risk engine.
            """
        )


if __name__ == "__main__":
    main()
