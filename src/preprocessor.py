"""
Data Preprocessing and Feature Engineering Module for Loan Approval Prediction.

This module handles:
1. Input data validation (schema, null targets, label consistency).
2. Train/Test splitting with stratification to preserve class balance.
3. Domain-specific feature engineering (TotalIncome, Loan_to_Income_Ratio).
4. Missing value imputation (median for numerical, mode for categorical).
5. Categorical encoding with OneHotEncoder(handle_unknown='ignore').
6. Numerical feature scaling with StandardScaler.
7. End-to-end Scikit-learn Pipeline construction to prevent data leakage.
"""

from pathlib import Path
from typing import Tuple, List
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Expected columns in the raw dataset
EXPECTED_COLUMNS: List[str] = [
    "Loan_ID",
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
    "Property_Area",
    "Loan_Status",
]

# Categorical features requiring mode imputation and One-Hot Encoding
CATEGORICAL_FEATURES: List[str] = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area",
]

# Binary / guideline feature requiring mode imputation (already 0.0 or 1.0)
CREDIT_HISTORY_FEATURE: List[str] = ["Credit_History"]

# Numerical features requiring median imputation and standard scaling
NUMERICAL_FEATURES: List[str] = [
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "TotalIncome",
    "Loan_to_Income_Ratio",
]


class FinancialFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom Scikit-learn Transformer for financial feature engineering.
    
    Engineered Features:
    1. TotalIncome:
       - Formula: ApplicantIncome + CoapplicantIncome
       - Rationale: In retail lending, loan affordability is assessed based on
         the collective household or applicant-coapplicant earning capacity.
    
    2. Loan_to_Income_Ratio:
       - Formula: (LoanAmount * 1000) / TotalIncome
       - Rationale: Ratio of total borrowed principal to monthly household income.
       - Safety: Uses safe division. If TotalIncome is zero or negative, the
         ratio is set to NaN, allowing the downstream SimpleImputer (median)
         to impute the value without throwing ZeroDivisionError or inf.
       - Leakage Prevention: Calculated strictly row-by-row (no cross-sample statistics).
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()
        
        # Calculate Total Household Income
        total_income = X_out["ApplicantIncome"] + X_out["CoapplicantIncome"]

        # Safe division for Loan-to-Income ratio
        # LoanAmount is in thousands of dollars; multiply by 1000 for dollar parity
        safe_income = np.where(total_income > 0, total_income, np.nan)
        loan_to_income = (X_out["LoanAmount"] * 1000.0) / safe_income

        X_out["TotalIncome"] = total_income
        X_out["Loan_to_Income_Ratio"] = loan_to_income
        return X_out

    def get_feature_names_out(self, input_features=None) -> List[str]:
        if input_features is None:
            return None
        return list(input_features) + ["TotalIncome", "Loan_to_Income_Ratio"]


def validate_raw_data(df: pd.DataFrame, is_training: bool = True) -> None:
    """
    Validate dataset schema, missing targets, and invalid labels.

    Args:
        df: Input DataFrame.
        is_training: If True, checks for presence and validity of Loan_Status.

    Raises:
        ValueError: If columns are missing or target labels are invalid.
    """
    if is_training:
        missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing expected columns in raw data: {missing_cols}")

        if df["Loan_Status"].isnull().any():
            raise ValueError("Target variable 'Loan_Status' contains null/NaN values.")

        unique_targets = set(df["Loan_Status"].dropna().unique())
        valid_targets = {"Y", "N"}
        if not unique_targets.issubset(valid_targets):
            raise ValueError(f"Invalid target labels detected: {unique_targets - valid_targets}")
    else:
        feature_cols = [c for c in EXPECTED_COLUMNS if c not in ["Loan_ID", "Loan_Status"]]
        missing_features = [c for c in feature_cols if c not in df.columns]
        if missing_features:
            raise ValueError(f"Inference input missing required features: {missing_features}")


def load_and_prepare_data(
    filepath: Path | str
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load raw CSV data, validate, drop identifier (Loan_ID), and separate X and y.

    Args:
        filepath: Path to raw dataset.

    Returns:
        Tuple[pd.DataFrame, pd.Series]: Features (X) and binary target (y: 1 for 'Y', 0 for 'N').
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path.resolve()}")

    df = pd.read_csv(path)
    validate_raw_data(df, is_training=True)

    # Separate target
    y = df["Loan_Status"].map({"Y": 1, "N": 0}).astype(int)

    # Drop Loan_ID (irrelevant identifier) and Loan_Status (target)
    X = df.drop(columns=["Loan_ID", "Loan_Status"]).copy()

    return X, y


def build_preprocessor_pipeline() -> Pipeline:
    """
    Build an end-to-end Scikit-learn preprocessing pipeline.

    Steps:
    1. FinancialFeatureEngineer: Adds TotalIncome and Loan_to_Income_Ratio.
    2. ColumnTransformer:
       - Categorical: Mode Imputation + OneHotEncoder(handle_unknown='ignore')
       - Credit History: Mode Imputation (binary 0/1)
       - Numerical: Median Imputation + StandardScaler

    Returns:
        Pipeline: Preprocessing pipeline.
    """
    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    credit_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
            ("cred", credit_pipeline, CREDIT_HISTORY_FEATURE),
            ("num", num_pipeline, NUMERICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )

    full_pipeline = Pipeline(
        steps=[
            ("feature_engineer", FinancialFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )

    return full_pipeline


def split_and_preprocess(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, pd.Series, pd.Series, Pipeline, List[str]]:
    """
    Split data into train and test sets, fit preprocessor on train only,
    and transform both sets.

    Args:
        X: Feature DataFrame.
        y: Target Series.
        test_size: Proportion of test split (default 0.2 for 80:20 split).
        random_state: Seed for reproducibility.

    Returns:
        Tuple containing:
        - X_train_trans (np.ndarray)
        - X_test_trans (np.ndarray)
        - y_train (pd.Series)
        - y_test (pd.Series)
        - fitted_preprocessor (Pipeline)
        - feature_names (List[str])
    """
    # Stratified split to ensure train and test have identical class distributions
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    preprocessor = build_preprocessor_pipeline()

    # Crucial: Fit ONLY on training data to avoid data leakage
    X_train_trans = preprocessor.fit_transform(X_train)
    # Transform test data using training statistics
    X_test_trans = preprocessor.transform(X_test)

    # Extract clean feature names
    col_transformer: ColumnTransformer = preprocessor.named_steps["column_transformer"]
    feature_names = list(col_transformer.get_feature_names_out())

    return X_train_trans, X_test_trans, y_train, y_test, preprocessor, feature_names


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "raw" / "loan_data.csv"

    print("=" * 70)
    print("PHASE 3 VERIFICATION: PREPROCESSING & FEATURE ENGINEERING")
    print("=" * 70)

    # 1. Load and validate
    print(f"\n[1] Loading data from: {data_path.resolve()}")
    X, y = load_and_prepare_data(data_path)
    print(f"    - Input Features Shape : {X.shape}")
    print(f"    - Target Series Shape   : {y.shape}")

    # 2. Split and Preprocess
    print("\n[2] Executing Stratified 80:20 Train/Test Split & Pipeline Transformation...")
    (
        X_train_trans,
        X_test_trans,
        y_train,
        y_test,
        preprocessor,
        feature_names,
    ) = split_and_preprocess(X, y, test_size=0.2, random_state=42)

    # 3. Print shapes and distributions
    print(f"    - X_train Transformed Shape: {X_train_trans.shape}")
    print(f"    - X_test Transformed Shape : {X_test_trans.shape}")
    print(f"    - Total Features Created   : {len(feature_names)}")

    print("\n[3] Target Class Distributions:")
    train_dist = y_train.value_counts(normalize=True) * 100
    test_dist = y_test.value_counts(normalize=True) * 100
    dist_df = pd.DataFrame({
        "Train_Count": y_train.value_counts(),
        "Train_Pct": train_dist.round(2),
        "Test_Count": y_test.value_counts(),
        "Test_Pct": test_dist.round(2),
    })
    print(dist_df.to_string())

    # 4. Data Hygiene Checks
    print("\n[4] Data Hygiene Verification:")
    train_nans = int(np.isnan(X_train_trans).sum())
    test_nans = int(np.isnan(X_test_trans).sum())
    dim_match = X_train_trans.shape[1] == X_test_trans.shape[1] == len(feature_names)

    print(f"    - Missing values in Transformed X_train: {train_nans} (Pass: {train_nans == 0})")
    print(f"    - Missing values in Transformed X_test : {test_nans} (Pass: {test_nans == 0})")
    print(f"    - Dimensions Match across Splits      : {dim_match} (Pass: {dim_match})")

    print("\n[5] Transformed Feature Names (22 features):")
    for i, name in enumerate(feature_names, 1):
        print(f"    {i:2d}. {name}")

    print("\n" + "=" * 70)
    print("PREPROCESSING PIPELINE TEST COMPLETED SUCCESSFULLY!")
    print("=" * 70)
