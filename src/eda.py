"""
Exploratory Data Analysis (EDA) Module for Loan Approval Prediction.

This module inspects dataset dimensions, data types, missing values,
distribution of numerical and categorical variables, class balance,
and outputs both visual plots and a structured textual report.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def load_data(filepath: Path | str) -> pd.DataFrame:
    """Load the raw dataset from a CSV file.

    Args:
        filepath: Path to the CSV file.

    Returns:
        pd.DataFrame: Loaded dataset.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found at: {path.resolve()}")
    return pd.read_csv(path)


def compute_dataset_summary(df: pd.DataFrame) -> dict:
    """Compute structural and statistical summaries of the dataset.

    Args:
        df: Input DataFrame.

    Returns:
        dict: Summary statistics including shapes, nulls, duplicates, and distributions.
    """
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_table = pd.DataFrame({
        "Missing_Count": missing,
        "Percentage": missing_pct.round(2)
    })
    missing_table = missing_table[missing_table["Missing_Count"] > 0].sort_values(
        by="Missing_Count", ascending=False
    )

    target_counts = df["Loan_Status"].value_counts()
    target_pct = df["Loan_Status"].value_counts(normalize=True) * 100
    target_summary = pd.DataFrame({
        "Count": target_counts,
        "Percentage": target_pct.round(2)
    })

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_stats = df[numeric_cols].describe().T
    numeric_stats["skew"] = df[numeric_cols].skew().round(2)

    return {
        "shape": df.shape,
        "duplicates": int(df.duplicated().sum()),
        "columns": df.dtypes.astype(str).to_dict(),
        "missing_table": missing_table,
        "target_summary": target_summary,
        "numeric_stats": numeric_stats,
    }


def save_text_report(summary: dict, output_file: Path | str) -> None:
    """Write the structured summary results into a clean text report.

    Args:
        summary: Dictionary returned by compute_dataset_summary.
        output_file: Destination file path.
    """
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("=" * 70 + "\n")
        f.write("LOAN APPROVAL PREDICTION - EXPLORATORY DATA ANALYSIS REPORT\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"1. DATASET DIMENSIONS\n")
        f.write(f"   - Total Observations (Rows): {summary['shape'][0]}\n")
        f.write(f"   - Total Features (Columns) : {summary['shape'][1]}\n")
        f.write(f"   - Duplicate Rows           : {summary['duplicates']}\n\n")

        f.write(f"2. COLUMN DATA TYPES\n")
        for col, dtype in summary["columns"].items():
            f.write(f"   - {col:<20}: {dtype}\n")
        f.write("\n")

        f.write(f"3. MISSING VALUE ANALYSIS\n")
        if summary["missing_table"].empty:
            f.write("   No missing values detected.\n\n")
        else:
            f.write(summary["missing_table"].to_string())
            f.write("\n\n")

        f.write(f"4. TARGET VARIABLE DISTRIBUTION (Loan_Status)\n")
        f.write(summary["target_summary"].to_string())
        f.write("\n\n")

        f.write(f"5. NUMERICAL FEATURES SUMMARY (with Skewness)\n")
        f.write(summary["numeric_stats"].to_string())
        f.write("\n\n")
        f.write("=" * 70 + "\n")


def plot_target_distribution(df: pd.DataFrame, output_path: Path | str) -> None:
    """Plot target class distribution (count and percentage)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    # Bar chart
    counts = df["Loan_Status"].value_counts()
    sns.barplot(
        x=counts.index,
        y=counts.values,
        hue=counts.index,
        palette=["#2b5c8f", "#d95f02"],
        legend=False,
        ax=axes[0]
    )
    axes[0].set_title("Loan Status Counts", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Loan Status (Y = Approved, N = Rejected)")
    axes[0].set_ylabel("Applicant Count")
    for p in axes[0].patches:
        height = p.get_height()
        axes[0].annotate(f"{int(height)}", (p.get_x() + p.get_width() / 2.0, height / 2),
                         ha="center", va="center", color="white", fontweight="bold")

    # Donut / Pie chart
    axes[1].pie(
        counts.values,
        labels=[f"Approved ({counts['Y']})", f"Rejected ({counts['N']})"],
        autopct="%1.1f%%",
        startangle=140,
        colors=["#2b5c8f", "#d95f02"],
        wedgeprops=dict(width=0.6, edgecolor="white")
    )
    axes[1].set_title("Class Ratio", fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_numeric_distributions(df: pd.DataFrame, output_path: Path | str) -> None:
    """Plot distribution and outliers for ApplicantIncome, CoapplicantIncome, and LoanAmount."""
    features = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]
    fig, axes = plt.subplots(len(features), 2, figsize=(12, 10))

    for i, col in enumerate(features):
        clean_series = df[col].dropna()
        # Histogram with KDE
        sns.histplot(clean_series, kde=True, ax=axes[i, 0], color="#2b5c8f", bins=30)
        axes[i, 0].set_title(f"{col} - Distribution (Skew: {clean_series.skew():.2f})", fontweight="bold")
        axes[i, 0].set_ylabel("Count")

        # Boxplot to inspect outliers
        sns.boxplot(x=df["Loan_Status"], y=df[col], ax=axes[i, 1], hue=df["Loan_Status"], palette=["#2b5c8f", "#d95f02"], legend=False)
        axes[i, 1].set_title(f"{col} by Loan Status", fontweight="bold")
        axes[i, 1].set_xlabel("Loan Status")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_categorical_features(df: pd.DataFrame, output_path: Path | str) -> None:
    """Plot loan approval proportions across major categorical features."""
    cat_cols = ["Gender", "Married", "Education", "Self_Employed", "Property_Area", "Dependents"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for i, col in enumerate(cat_cols):
        cross_tab = pd.crosstab(df[col], df["Loan_Status"], normalize="index") * 100
        cross_tab.plot(
            kind="bar",
            stacked=True,
            color=["#d95f02", "#2b5c8f"],
            ax=axes[i],
            edgecolor="none"
        )
        axes[i].set_title(f"Approval Rate by {col}", fontweight="bold", fontsize=11)
        axes[i].set_xlabel(col)
        axes[i].set_ylabel("Percentage (%)")
        axes[i].legend(["Rejected (N)", "Approved (Y)"], loc="lower right", fontsize=8)
        axes[i].tick_params(axis="x", rotation=0)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_credit_history_impact(df: pd.DataFrame, output_path: Path | str) -> None:
    """Plot relationship between Credit_History and Loan_Status."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    clean_df = df.dropna(subset=["Credit_History"]).copy()
    clean_df["Credit_History_Label"] = clean_df["Credit_History"].map({1.0: "Passes Guidelines (1)", 0.0: "Fails Guidelines (0)"})

    # Counts
    sns.countplot(
        data=clean_df,
        x="Credit_History_Label",
        hue="Loan_Status",
        palette=["#2b5c8f", "#d95f02"],
        ax=axes[0]
    )
    axes[0].set_title("Applicant Count by Credit History", fontweight="bold")
    axes[0].set_xlabel("Credit History")
    axes[0].set_ylabel("Count")

    # Percentages
    rate_tab = pd.crosstab(clean_df["Credit_History_Label"], clean_df["Loan_Status"], normalize="index") * 100
    rate_tab.plot(
        kind="bar",
        stacked=True,
        color=["#d95f02", "#2b5c8f"],
        ax=axes[1],
        rot=0
    )
    axes[1].set_title("Approval Proportions (%) by Credit History", fontweight="bold")
    axes[1].set_xlabel("Credit History")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].legend(["Rejected (N)", "Approved (Y)"], loc="upper left")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_correlation_heatmap(df: pd.DataFrame, output_path: Path | str) -> None:
    """Plot correlation matrix among numeric features."""
    num_df = df.select_dtypes(include=[np.number]).copy()
    corr = num_df.corr()

    plt.figure(figsize=(7, 5))
    sns.heatmap(corr, annot=True, cmap="Blues", fmt=".2f", linewidths=0.5, cbar=True)
    plt.title("Correlation Matrix of Numerical Features", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def run_eda(raw_data_path: Path | str, reports_dir: Path | str) -> None:
    """Run full EDA pipeline and output reports and figures."""
    raw_path = Path(raw_data_path)
    rep_dir = Path(reports_dir)
    fig_dir = rep_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/7] Loading dataset from: {raw_path.resolve()}")
    df = load_data(raw_path)

    print("[2/7] Computing dataset summaries and statistics...")
    summary = compute_dataset_summary(df)

    summary_file = rep_dir / "eda_summary.txt"
    print(f"[3/7] Writing summary report to: {summary_file.resolve()}")
    save_text_report(summary, summary_file)

    print("[4/7] Generating Target Distribution chart...")
    plot_target_distribution(df, fig_dir / "01_target_distribution.png")

    print("[5/7] Generating Numeric Distributions & Outlier charts...")
    plot_numeric_distributions(df, fig_dir / "02_numeric_distributions.png")

    print("[6/7] Generating Categorical Approval Rate charts...")
    plot_categorical_features(df, fig_dir / "03_categorical_features.png")

    print("[7/7] Generating Credit History Impact and Correlation charts...")
    plot_credit_history_impact(df, fig_dir / "04_credit_history_impact.png")
    plot_correlation_heatmap(df, fig_dir / "05_correlation_heatmap.png")

    print("\nEDA completed successfully! All artifacts saved in:", rep_dir.resolve())


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    data_file = project_root / "data" / "raw" / "loan_data.csv"
    reports_folder = project_root / "reports"
    run_eda(data_file, reports_folder)
