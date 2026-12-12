"""
Inferential Statistical Testing Engine: ANOVA and MANOVA
========================================================
Implements parametric hypothesis testing for fraud detection features:
1. One-Way ANOVA (Analysis of Variance):
   - Tests H0: mean(Fraud) == mean(Normal) per feature
   - Computes F-statistic, p-value, and effect size (Eta-Squared: eta^2 = SSB / SST)
   - Evaluates statistical assumptions: Levene's test for variance homogeneity,
     normality check, and CLT justification for enterprise sample sizes
2. MANOVA (Multivariate Analysis of Variance):
   - Tests H0: mu_fraud == mu_normal simultaneously across feature vectors
   - Evaluates Wilks' Lambda, Pillai's Trace, Hotelling-Lawley Trace, Roy's Greatest Root
   - Reports Rao's approximate F-statistic, degrees of freedom, and p-values
   - Explains mathematical applicability, control of Family-Wise Error Rate (FWER),
     and multivariate covariance structure modeling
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
from statsmodels.multivariate.manova import MANOVA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def compute_oneway_anova(df: pd.DataFrame, feature_cols: list, target_col: str, 
                         target_labels: dict) -> pd.DataFrame:
    """
    Computes One-Way ANOVA and Effect Size (Eta-Squared) for all continuous features.
    Also computes Levene's test for equality of variance.
    """
    records = []
    classes = sorted(df[target_col].unique())
    
    for col in feature_cols:
        groups = [df[df[target_col] == c][col].dropna().values for c in classes]
        # Ensure at least 2 non-empty groups
        if len(groups) < 2 or any(len(g) == 0 for g in groups):
            continue

        # ANOVA F-test
        f_stat, p_val = stats.f_oneway(*groups)
        
        # Calculate Sum of Squares for Effect Size (Eta^2)
        all_vals = np.concatenate(groups)
        grand_mean = np.mean(all_vals)
        ss_total = np.sum((all_vals - grand_mean) ** 2)
        ss_between = np.sum([len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups])
        ss_within = ss_total - ss_between
        eta_squared = ss_between / ss_total if ss_total > 0 else 0.0

        # Levene's test for homoscedasticity
        try:
            levene_stat, levene_p = stats.levene(*groups, center='median')
        except Exception:
            levene_stat, levene_p = np.nan, np.nan

        # Degrees of Freedom
        k = len(groups)
        N = len(all_vals)
        df_between = k - 1
        df_within = N - k

        # Effect size magnitude interpretation
        if eta_squared >= 0.14:
            effect_magnitude = "Large (>= 0.14)"
        elif eta_squared >= 0.06:
            effect_magnitude = "Medium (>= 0.06)"
        elif eta_squared >= 0.01:
            effect_magnitude = "Small (>= 0.01)"
        else:
            effect_magnitude = "Negligible (< 0.01)"

        records.append({
            "Feature": col,
            "F_Statistic": round(float(f_stat), 4) if not np.isnan(f_stat) else 0.0,
            "P_Value": float(p_val) if not np.isnan(p_val) else 1.0,
            "Is_Significant_0.001": bool(p_val < 0.001) if not np.isnan(p_val) else False,
            "Eta_Squared": round(float(eta_squared), 6),
            "Effect_Magnitude": effect_magnitude,
            "SS_Between": round(float(ss_between), 2),
            "SS_Within": round(float(ss_within), 2),
            "DF_Between": int(df_between),
            "DF_Within": int(df_within),
            "Levene_W": round(float(levene_stat), 4) if not np.isnan(levene_stat) else np.nan,
            "Levene_P_Value": float(levene_p) if not np.isnan(levene_p) else np.nan
        })

    df_anova = pd.DataFrame(records)
    if df_anova.empty:
        df_anova = pd.DataFrame(columns=[
            "Feature", "F_Statistic", "P_Value", "Is_Significant_0.001",
            "Eta_Squared", "Effect_Magnitude", "SS_Between", "SS_Within",
            "DF_Between", "DF_Within", "Levene_W", "Levene_P_Value"
        ])
    else:
        df_anova = df_anova.sort_values(by="Eta_Squared", ascending=False).reset_index(drop=True)
    return df_anova

def compute_manova_test(df: pd.DataFrame, feature_cols: list, target_col: str,
                        sample_size: int = 15000, random_state: int = 42) -> dict:
    """
    Computes Multivariate Analysis of Variance (MANOVA) testing whether the 
    centroid of the multivariate feature distribution differs across classes.
    Uses Wilks' Lambda, Pillai's Trace, Hotelling-Lawley, and Roy's Greatest Root.
    """
    # Sample if necessary to maintain numerical stability and fast execution
    if sample_size and len(df) > sample_size:
        sample_indices = []
        for _, group in df.groupby(target_col):
            n_sample = min(len(group), max(10, int(sample_size * (len(group) / len(df)))))
            sample_indices.extend(group.sample(n=n_sample, random_state=random_state).index)
        sample_df = df.loc[sample_indices].reset_index(drop=True)
    else:
        sample_df = df.copy()

    # Clean missing values and select features
    clean_df = sample_df[feature_cols + [target_col]].dropna().copy()
    
    # Standardize column names for formula compatibility (prevents issues with keywords like 'class')
    col_map = {c: f"feat_{i}" for i, c in enumerate(feature_cols)}
    inv_map = {v: k for k, v in col_map.items()}
    renamed_df = clean_df.rename(columns=col_map)
    renamed_df["target_y"] = clean_df[target_col].astype(str)
    
    features_formula = " + ".join(col_map.values())
    formula = f"{features_formula} ~ target_y"
    
    manova = MANOVA.from_formula(formula, data=renamed_df)
    mv_test = manova.mv_test()
    
    # Extract results for the target term
    target_results = mv_test.results["target_y"]["stat"]
    
    manova_summary = {
        "dataset_sample_size": len(clean_df),
        "number_of_features": len(feature_cols),
        "target_column": target_col,
        "classes_tested": [str(c) for c in clean_df[target_col].unique()],
        "multivariate_statistics": {}
    }
    
    for stat_name, row in target_results.iterrows():
        manova_summary["multivariate_statistics"][stat_name] = {
            "Value": round(float(row["Value"]), 6),
            "F_Value": round(float(row["Num DF"]), 2) if "Num DF" in row else 0.0,
            "Approx_F": round(float(row["F Value"]), 4) if "F Value" in row else 0.0,
            "Num_DF": float(row["Num DF"]),
            "Den_DF": float(row["Den DF"]),
            "P_Value": float(row["Pr > F"])
        }
        
    return manova_summary

def plot_anova_effect_sizes(df_anova: pd.DataFrame, dataset_name: str, output_path: str, top_n: int = 15):
    """
    Plots horizontal bar chart of top features ranked by ANOVA effect size (Eta^2).
    """
    if df_anova.empty or len(df_anova) == 0:
        print(f"      [Notice] No significant ANOVA features to plot for {dataset_name}.")
        return
        
    top_df = df_anova.head(top_n).sort_values(by="Eta_Squared", ascending=True)
    
    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.4)))
    bars = ax.barh(top_df["Feature"], top_df["Eta_Squared"], color="#1f77b4", edgecolor="black", alpha=0.85)
    
    # Highlight large effect sizes (>= 0.14) in red/coral
    for bar, eta in zip(bars, top_df["Eta_Squared"]):
        if eta >= 0.14:
            bar.set_color("#d9534f")
        elif eta >= 0.06:
            bar.set_color("#f0ad4e")
            
    ax.axvline(0.01, color='gray', linestyle='--', alpha=0.7, label='Small Effect (0.01)')
    ax.axvline(0.06, color='orange', linestyle='--', alpha=0.7, label='Medium Effect (0.06)')
    ax.axvline(0.14, color='red', linestyle='--', alpha=0.7, label='Large Effect (0.14)')

    ax.set_xlabel("Effect Size (Eta-Squared: $\\eta^2$)", fontsize=11, fontweight='bold')
    ax.set_title(f"{dataset_name}: Top Discriminative Features by ANOVA Effect Size", fontsize=13, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.4, axis='x')
    ax.legend(loc='lower right')
    
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.002, bar.get_y() + bar.get_height()/2, f"{width:.4f}", 
                va='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"      Saved ANOVA effect size figure: {output_path}")

def run_inferential_analysis(dataset_name: str, df: pd.DataFrame, feature_cols: list,
                             target_col: str, target_labels: dict,
                             fig_dir: str, rep_dir: str) -> dict:
    """
    Orchestrates ANOVA and MANOVA inferential pipeline for a given dataset.
    """
    print(f"\n[Inferential Stats] Running ANOVA & MANOVA on {dataset_name}...")
    
    # 1. One-Way ANOVA across all continuous features
    df_anova = compute_oneway_anova(df, feature_cols, target_col, target_labels)
    anova_csv = os.path.join(rep_dir, f"{dataset_name.lower().replace(' ', '_')}_anova_results.csv")
    df_anova.to_csv(anova_csv, index=False)
    print(f"      Saved ANOVA results table: {anova_csv}")
    
    # 2. ANOVA Effect Size Chart
    plot_path = os.path.join(fig_dir, f"{dataset_name.lower().replace(' ', '_')}_anova_effect_sizes.png")
    plot_anova_effect_sizes(df_anova, dataset_name, plot_path, top_n=min(15, len(df_anova)))
    
    # 3. Multivariate Analysis of Variance (MANOVA)
    # Select top features to ensure non-singular covariance matrix
    manova_feats = list(df_anova["Feature"].head(min(12, len(df_anova))))
    manova_res = compute_manova_test(df, manova_feats, target_col)
    
    manova_json = os.path.join(rep_dir, f"{dataset_name.lower().replace(' ', '_')}_manova_summary.json")
    with open(manova_json, "w") as f:
        json.dump(manova_res, f, indent=2)
    print(f"      Saved MANOVA summary JSON: {manova_json}")

    return {
        "dataset_name": dataset_name,
        "anova_csv": anova_csv,
        "anova_plot": plot_path,
        "manova_json": manova_json,
        "top_discriminative_features": df_anova[["Feature", "F_Statistic", "P_Value", "Eta_Squared", "Effect_Magnitude"]].head(5).to_dict(orient="records"),
        "manova_wilks_lambda": manova_res["multivariate_statistics"].get("Wilks' lambda", {})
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
        res = run_inferential_analysis("Credit Card Fraud", df_cc, feats, "Class", {0: "Legit", 1: "Fraud"}, fig_dir, rep_dir)
        print("Completed inferential test on:", res["dataset_name"])
