"""
Descriptive Statistics and Exploratory Data Analysis Engine
============================================================
Computes all basic and descriptive statistical metrics for fraud detection datasets:
- Mean, Median, Mode, Standard Deviation, Variance, Range (Min, Max, Max - Min),
  Interquartile Range (IQR = Q3 - Q1), Skewness, Kurtosis.
- Stratified statistical comparisons (Fraud vs Normal/Licit).
- Generates high-resolution Boxplots and Correlation Matrix Heatmaps.
- Exports structured CSV tables and JSON summaries.
"""

import os
import json
import tempfile

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_cache")
    os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def compute_detailed_descriptive_stats(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """
    Computes comprehensive descriptive metrics for given numerical columns:
    Mean, Median, Mode, Stdev, Variance, Min, Max, Range, IQR, Skewness, Kurtosis.
    """
    records = []
    for col in feature_cols:
        series = df[col].dropna()
        if len(series) == 0:
            continue
        val_mean = float(series.mean())
        val_median = float(series.median())
        mode_res = series.mode()
        val_mode = float(mode_res.iloc[0]) if len(mode_res) > 0 else val_median
        val_std = float(series.std())
        val_var = float(series.var())
        val_min = float(series.min())
        val_max = float(series.max())
        val_range = val_max - val_min
        q25 = float(series.quantile(0.25))
        q75 = float(series.quantile(0.75))
        val_iqr = q75 - q25
        val_skew = float(series.skew())
        val_kurt = float(series.kurtosis())

        records.append({
            "Feature": col,
            "Count": len(series),
            "Mean": round(val_mean, 5),
            "Median": round(val_median, 5),
            "Mode": round(val_mode, 5),
            "StdDev": round(val_std, 5),
            "Variance": round(val_var, 5),
            "Min": round(val_min, 5),
            "Max": round(val_max, 5),
            "Range": round(val_range, 5),
            "IQR": round(val_iqr, 5),
            "Skewness": round(val_skew, 5),
            "Kurtosis": round(val_kurt, 5)
        })
    return pd.DataFrame(records)

def generate_boxplots(df: pd.DataFrame, feature_cols: list, target_col: str, 
                      target_labels: dict, title: str, output_path: str):
    """
    Generates multi-panel boxplots comparing feature distributions stratified by class.
    """
    n_feats = len(feature_cols)
    cols = 3
    rows = (n_feats + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    unique_targets = sorted(df[target_col].unique())
    colors = ['#2b5c8f', '#d9534f', '#5cb85c']

    for i, col in enumerate(feature_cols):
        ax = axes[i]
        data_to_plot = [df[df[target_col] == val][col].dropna() for val in unique_targets]
        labels = [target_labels.get(val, str(val)) for val in unique_targets]
        
        bplot = ax.boxplot(
            data_to_plot, 
            tick_labels=labels, 
            patch_artist=True, 
            showmeans=True,
            meanprops={"marker": "o", "markerfacecolor": "yellow", "markeredgecolor": "black", "markersize": 6},
            medianprops={"color": "white", "linewidth": 2},
            flierprops={"marker": ".", "markersize": 3, "alpha": 0.3}
        )
        for patch, color in zip(bplot['boxes'], colors[:len(unique_targets)]):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)

        ax.set_title(f"{col} by Class", fontsize=11, fontweight='bold')
        ax.grid(True, linestyle='--', alpha=0.5)

    # Hide unused subplots
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"      Saved boxplot figure: {output_path}")

def generate_correlation_matrix(df: pd.DataFrame, feature_cols: list, title: str, output_path: str):
    """
    Computes Pearson correlation matrix and generates an annotated heatmap.
    """
    corr = df[feature_cols].corr()
    fig, ax = plt.subplots(figsize=(max(10, len(feature_cols) * 0.7), max(8, len(feature_cols) * 0.6)))
    
    cax = ax.matshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    fig.colorbar(cax, shrink=0.8, pad=0.04)

    ax.set_xticks(range(len(feature_cols)))
    ax.set_yticks(range(len(feature_cols)))
    ax.set_xticklabels(feature_cols, rotation=45, ha='left', fontsize=9)
    ax.set_yticklabels(feature_cols, fontsize=9)

    # Print correlation values on cells if feature count <= 15
    if len(feature_cols) <= 15:
        for i in range(len(feature_cols)):
            for j in range(len(feature_cols)):
                val = corr.iloc[i, j]
                ax.text(j, i, f"{val:.2f}", ha='center', va='center',
                        color='white' if abs(val) > 0.5 else 'black', fontsize=8)

    plt.title(title, fontsize=13, fontweight='bold', pad=25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"      Saved correlation matrix figure: {output_path}")

def analyze_dataset_descriptives(dataset_name: str, df: pd.DataFrame, feature_cols: list, 
                                 target_col: str, target_labels: dict, 
                                 fig_dir: str, rep_dir: str) -> dict:
    """
    Performs complete descriptive analysis for one dataset:
    1. Overall descriptive stats table
    2. Stratified stats table (per class)
    3. Boxplot visualization
    4. Correlation matrix heatmap
    """
    print(f"\n[Descriptive Stats] Processing: {dataset_name} ({len(df):,} samples)...")
    
    # 1. Overall stats
    df_overall = compute_detailed_descriptive_stats(df, feature_cols)
    overall_csv = os.path.join(rep_dir, f"{dataset_name.lower().replace(' ', '_')}_descriptive_stats.csv")
    df_overall.to_csv(overall_csv, index=False)

    # 2. Stratified stats
    stratified_records = []
    for cls_val in sorted(df[target_col].unique()):
        cls_name = target_labels.get(cls_val, f"Class_{cls_val}")
        sub_df = df[df[target_col] == cls_val]
        cls_stats = compute_detailed_descriptive_stats(sub_df, feature_cols)
        cls_stats["Class"] = cls_name
        cls_stats["Class_Value"] = cls_val
        stratified_records.append(cls_stats)
    df_stratified = pd.concat(stratified_records, ignore_index=True)
    strat_csv = os.path.join(rep_dir, f"{dataset_name.lower().replace(' ', '_')}_descriptive_stats_by_class.csv")
    df_stratified.to_csv(strat_csv, index=False)

    # 3. Boxplot visualization for top features
    boxplot_features = feature_cols[:min(12, len(feature_cols))]
    boxplot_path = os.path.join(fig_dir, f"{dataset_name.lower().replace(' ', '_')}_boxplots.png")
    generate_boxplots(df, boxplot_features, target_col, target_labels,
                      f"{dataset_name}: Feature Distributions by Fraud Class", boxplot_path)

    # 4. Correlation matrix
    corr_features = feature_cols[:min(15, len(feature_cols))]
    if target_col not in corr_features:
        corr_features = corr_features + [target_col]
    corr_path = os.path.join(fig_dir, f"{dataset_name.lower().replace(' ', '_')}_correlation_matrix.png")
    generate_correlation_matrix(df, corr_features, 
                                f"{dataset_name}: Feature Correlation Matrix", corr_path)

    return {
        "dataset_name": dataset_name,
        "sample_count": len(df),
        "feature_count": len(feature_cols),
        "overall_stats_csv": overall_csv,
        "stratified_stats_csv": strat_csv,
        "boxplot_figure": boxplot_path,
        "correlation_figure": corr_path,
        "top_features_summary": df_overall.head(5).to_dict(orient="records")
    }

if __name__ == "__main__":
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    rep_dir = os.path.join(BASE_DIR, "analysis", "reports")
    fig_dir = os.path.join(BASE_DIR, "analysis", "figures")
    os.makedirs(rep_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # Quick test with Credit Card
    cc_path = os.path.join(BASE_DIR, "processed_datasets", "Credit_Card_Fraud", "creditcard_train.parquet")
    if os.path.exists(cc_path):
        df_cc = pd.read_parquet(cc_path).sample(n=20000, random_state=42)
        feats = ["V14", "V12", "V10", "V17", "V4", "V11", "scaled_amount", "scaled_time"]
        res = analyze_dataset_descriptives("Credit Card Fraud", df_cc, feats, "Class", {0: "Legit", 1: "Fraud"}, fig_dir, rep_dir)
        print("Completed test:", res["dataset_name"])
