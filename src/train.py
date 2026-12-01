"""
Model Training, Cross-Validation, and Comparison Module.

This module:
1. Reuses the preprocessing pipeline from src.preprocessor.
2. Performs Stratified 5-Fold Cross-Validation on training data across 4 classifiers:
   - Logistic Regression
   - Decision Tree Classifier
   - Random Forest Classifier
   - Gradient Boosting Classifier
3. Evaluates models on Accuracy, Precision, Recall, F1-Score, and ROC-AUC.
4. Selects the best model using Mean Cross-Validation ROC-AUC as primary criterion.
5. Trains the winning full pipeline on all training data and tests on held-out test data.
6. Generates Confusion Matrix and ROC Curve plots in reports/figures/.
7. Saves comparison metrics to reports/model_comparison.csv and metadata to models/.
"""

import json
import sys
from pathlib import Path
from typing import Dict, Any, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessor import build_preprocessor_pipeline, load_and_prepare_data


def get_model_candidates(random_state: int = 42) -> Dict[str, Any]:
    """
    Define the classification model candidates with standard hyperparameters.

    Args:
        random_state: Seed for reproducibility.

    Returns:
        Dict[str, Any]: Mapping of model name to instantiated estimator.
    """
    return {
        "Logistic Regression": LogisticRegression(
            random_state=random_state,
            max_iter=1000,
            C=1.0,
            solver="lbfgs"
        ),
        "Decision Tree": DecisionTreeClassifier(
            random_state=random_state,
            max_depth=5,
            min_samples_split=5,
            criterion="gini"
        ),
        "Random Forest": RandomForestClassifier(
            random_state=random_state,
            n_estimators=100,
            max_depth=6,
            min_samples_split=5,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            random_state=random_state,
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
        ),
    }


def run_cross_validation(
    models: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Perform Stratified K-Fold Cross Validation on full pipelines (preprocessor + model)
    to strictly prevent leakage across CV folds.

    Args:
        models: Dictionary of model candidate instances.
        X_train: Raw training features.
        y_train: Training labels.
        n_splits: Number of folds (default 5).
        random_state: Seed for cross-validation splits.

    Returns:
        pd.DataFrame: Summary table of mean and std for each metric.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    records = []

    print(f"\n--- Running Stratified {n_splits}-Fold Cross-Validation ---")
    for name, clf in models.items():
        print(f"  Evaluating: {name}...")
        # Full pipeline encapsulates feature engineering, column preprocessing, and classifier
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor_pipeline()),
                ("classifier", clf),
            ]
        )

        cv_results = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=skf,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
        )

        record = {"Model": name}
        for metric in scoring:
            record[f"{metric}_mean"] = float(cv_results[f"test_{metric}"].mean())
            record[f"{metric}_std"] = float(cv_results[f"test_{metric}"].std())

        records.append(record)

    comparison_df = pd.DataFrame(records)
    # Sort primarily by ROC-AUC mean, secondarily by F1 mean
    comparison_df.sort_values(
        by=["roc_auc_mean", "f1_mean"], ascending=[False, False], inplace=True
    )
    comparison_df.reset_index(drop=True, inplace=True)
    return comparison_df


def select_best_model(comparison_df: pd.DataFrame) -> str:
    """
    Select the best performing model based on Mean CV ROC-AUC.
    
    Rationale:
    In credit underwriting with class imbalance (~69% approved vs 31% rejected),
    Accuracy is biased by the majority class. ROC-AUC evaluates the classifier's
    ability to distinguish creditworthy vs defaulting applicants across all
    probability thresholds without assuming an arbitrary 0.5 decision boundary.
    """
    best_model_name = comparison_df.iloc[0]["Model"]
    best_roc_auc = comparison_df.iloc[0]["roc_auc_mean"]
    best_f1 = comparison_df.iloc[0]["f1_mean"]
    print(f"\n[Selection] Best Model: '{best_model_name}'")
    print(f"            Criterion : Mean CV ROC-AUC = {best_roc_auc:.4f} (CV F1 = {best_f1:.4f})")
    return best_model_name


def evaluate_on_test_set(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_fig_dir: Path,
) -> Tuple[Dict[str, float], str]:
    """
    Evaluate fitted pipeline on held-out test data and save evaluation charts.

    Args:
        pipeline: Fitted full pipeline (preprocessor + model).
        X_test: Test features (raw).
        y_test: Test labels.
        output_fig_dir: Destination directory for figures.

    Returns:
        Tuple[Dict[str, float], str]: Test metrics dictionary and formatted classification report.
    """
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
    }

    report = classification_report(
        y_test, y_pred, target_names=["Rejected (0)", "Approved (1)"], digits=4
    )

    # 1. Confusion Matrix Chart
    output_fig_dir.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Rejected (0)", "Approved (1)"]
    )
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    disp.plot(cmap="Blues", ax=ax, values_format="d")
    ax.set_title("Test Confusion Matrix", fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_fig_dir / "06_confusion_matrix.png", dpi=200)
    plt.close()

    # 2. ROC Curve Chart
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(
        fpr,
        tpr,
        color="#2b5c8f",
        linewidth=2,
        label=f"Best Model (AUC = {metrics['roc_auc']:.2f})",
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance (AUC = 0.50)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("Test ROC Curve", fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_fig_dir / "07_roc_curve.png", dpi=200)
    plt.close()

    return metrics, report


def train_and_compare(
    data_path: Path | str,
    models_dir: Path | str,
    reports_dir: Path | str,
    random_state: int = 42,
) -> None:
    """
    Execute end-to-end model comparison, selection, test evaluation, and artifact saving.
    """
    data_file = Path(data_path)
    models_folder = Path(models_dir)
    reports_folder = Path(reports_dir)
    figures_folder = reports_folder / "figures"

    models_folder.mkdir(parents=True, exist_ok=True)
    reports_folder.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PHASE 4: MODEL TRAINING, CROSS-VALIDATION & COMPARISON")
    print("=" * 70)

    # 1. Load data
    print(f"\n[1] Loading dataset from: {data_file.resolve()}")
    X, y = load_and_prepare_data(data_file)

    # 2. Split train/test (80:20 stratified)
    print("[2] Splitting into 80% Train and 20% Test (Stratified, random_state=42)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )
    print(f"    Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

    # 3. Model Candidates
    candidates = get_model_candidates(random_state=random_state)

    # 4. Stratified 5-Fold Cross Validation
    comparison_df = run_cross_validation(
        candidates, X_train, y_train, n_splits=5, random_state=random_state
    )

    # 5. Save CV Results
    comparison_csv = reports_folder / "model_comparison.csv"
    comparison_df.to_csv(comparison_csv, index=False)
    print(f"\n[3] Saved cross-validation comparison to: {comparison_csv.resolve()}")

    # Display comparison table
    display_cols = [
        "Model",
        "accuracy_mean",
        "precision_mean",
        "recall_mean",
        "f1_mean",
        "roc_auc_mean",
    ]
    formatted_table = comparison_df[display_cols].copy()
    for col in display_cols[1:]:
        formatted_table[col] = formatted_table[col].apply(lambda v: f"{v:.4f}")
    print("\n" + formatted_table.to_string(index=False))

    # 6. Select Best Model
    best_name = select_best_model(comparison_df)
    best_estimator = candidates[best_name]

    # 7. Fit Best Model on Full Training Set
    print(f"\n[4] Fitting full winning pipeline ({best_name}) on all 491 training rows...")
    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor_pipeline()),
            ("classifier", best_estimator),
        ]
    )
    final_pipeline.fit(X_train, y_train)

    # 8. Evaluate on Untouched Test Set
    print("\n[5] Evaluating winning pipeline on untouched 123 test rows...")
    test_metrics, test_report = evaluate_on_test_set(
        final_pipeline, X_test, y_test, figures_folder
    )

    print("\n--- TEST SET EVALUATION REPORT ---")
    print(test_report)
    print("Test Set Summary Metrics:")
    for k, v in test_metrics.items():
        print(f"  - {k:<10}: {v:.4f}")

    # 9. Extract feature names from fitted preprocessor
    col_trans = final_pipeline.named_steps["preprocessor"].named_steps["column_transformer"]
    feature_names = list(col_trans.get_feature_names_out())

    # 10. Save Final Pipeline Artifact (.joblib)
    pipeline_file = models_folder / "best_model_pipeline.joblib"
    joblib.dump(final_pipeline, pipeline_file)
    print(f"\n[6] Saved best pipeline artifact to: {pipeline_file.resolve()}")

    # 11. Save Metadata for Streamlit
    metadata = {
        "model_name": best_name,
        "selection_metric": "Mean CV ROC-AUC",
        "cv_performance": comparison_df[comparison_df["Model"] == best_name].to_dict(
            orient="records"
        )[0],
        "test_performance": test_metrics,
        "feature_names": feature_names,
        "target_mapping": {"0": "Rejected", "1": "Approved"},
        "random_state": random_state,
    }
    metadata_file = models_folder / "model_metadata.json"
    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    print(f"[7] Saved model metadata to: {metadata_file.resolve()}")

    # 12. Save text evaluation report in reports/
    test_eval_file = reports_folder / "test_evaluation_report.txt"
    with open(test_eval_file, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("LOAN APPROVAL PREDICTION - TEST SET EVALUATION REPORT\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Selected Model: {best_name}\n")
        f.write(f"Selection Criterion: Highest Mean CV ROC-AUC\n\n")
        f.write("Test Set Classification Report:\n")
        f.write(test_report + "\n")
        f.write("Test Set Summary Metrics:\n")
        for k, v in test_metrics.items():
            f.write(f"  - {k:<10}: {v:.4f}\n")
        f.write("\n" + "=" * 70 + "\n")
    print(f"[8] Saved test evaluation report to: {test_eval_file.resolve()}")

    print("\n" + "=" * 70)
    print("PHASE 4 COMPLETED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "raw" / "loan_data.csv"
    models_dir = project_root / "models"
    reports_dir = project_root / "reports"

    train_and_compare(data_path, models_dir, reports_dir)
