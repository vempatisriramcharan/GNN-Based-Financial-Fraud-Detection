"""
Principal Component Analysis (PCA) Feature Extraction Engine
=============================================================
Implements dimensionality reduction and feature extraction via PCA:
1. Standardizes numerical feature representations.
2. Fits PCA and calculates:
   - Eigenvalues, Individual Explained Variance Ratio, Cumulative Explained Variance.
   - Component retention thresholds (80%, 90%, 95%, 99% explained variance).
3. Generates visualizations:
   - Scree Plot & Cumulative Explained Variance Curve
   - 2D and 3D Latent Space Projection Scatter Plots (Fraud vs Normal separation)
   - Component Loadings Heatmap (Biplot feature attribution)
4. Exports transformed PCA feature matrices and summary metadata.
"""

import os
import json
import tempfile

if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_cache")
    os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def fit_pca_pipeline(df: pd.DataFrame, feature_cols: list, target_col: str, 
                     n_components: int = None, variance_threshold: float = 0.95) -> tuple:
    """
    Fits PCA on standardized continuous features.
    Returns (pca_model, scaler, X_pca_df, pca_metadata).
    """
    clean_df = df[feature_cols + [target_col]].dropna().copy()
    X = clean_df[feature_cols].values
    y = clean_df[target_col].values
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Fit full PCA to assess variance profile
    max_comp = min(len(feature_cols), len(X_scaled), 50)
    pca_full = PCA(n_components=max_comp, random_state=42)
    X_pca_full = pca_full.fit_transform(X_scaled)
    
    exp_var = pca_full.explained_variance_ratio_
    cum_var = np.cumsum(exp_var)
    
    # Determine thresholds
    n_80 = int(np.argmax(cum_var >= 0.80) + 1)
    n_90 = int(np.argmax(cum_var >= 0.90) + 1)
    n_95 = int(np.argmax(cum_var >= 0.95) + 1)
    n_99 = int(np.argmax(cum_var >= 0.99) + 1) if any(cum_var >= 0.99) else len(exp_var)
    
    # Select components for output
    k_selected = n_components if n_components else n_95
    k_selected = min(max_comp, max(min(2, max_comp), k_selected))
    
    # Create transformed dataframe
    pca_cols = [f"PC_{i+1}" for i in range(k_selected)]
    X_pca_df = pd.DataFrame(X_pca_full[:, :k_selected], columns=pca_cols)
    X_pca_df[target_col] = y
    
    # Component loadings (Eigenvectors * sqrt(Eigenvalues))
    loadings = pca_full.components_[:min(5, k_selected), :]
    loadings_df = pd.DataFrame(
        loadings, 
        index=[f"PC_{i+1}" for i in range(min(5, k_selected))],
        columns=feature_cols
    )
    
    metadata = {
        "n_original_features": len(feature_cols),
        "n_samples": len(clean_df),
        "selected_components_k": k_selected,
        "variance_threshold": variance_threshold,
        "components_for_80_pct": n_80,
        "components_for_90_pct": n_90,
        "components_for_95_pct": n_95,
        "components_for_99_pct": n_99,
        "pc1_explained_variance": round(float(exp_var[0]), 4),
        "pc2_explained_variance": round(float(exp_var[1]), 4) if len(exp_var) > 1 else 0.0,
        "pc3_explained_variance": round(float(exp_var[2]), 4) if len(exp_var) > 2 else 0.0,
        "cumulative_variance_selected_k": round(float(cum_var[k_selected - 1]), 4),
        "all_explained_variance_ratios": [round(float(v), 5) for v in exp_var[:min(20, len(exp_var))]]
    }
    
    return pca_full, scaler, X_pca_df, loadings_df, metadata

def plot_scree_and_cumulative_variance(pca_model, metadata: dict, dataset_name: str, output_path: str):
    """
    Plots the Scree Plot (Individual Variance) alongside the Cumulative Variance curve.
    """
    exp_var = pca_model.explained_variance_ratio_[:min(25, len(pca_model.explained_variance_ratio_))]
    cum_var = np.cumsum(exp_var)
    comps = np.arange(1, len(exp_var) + 1)
    
    fig, ax1 = plt.subplots(figsize=(11, 6))
    
    # Scree bar plot
    bars = ax1.bar(comps, exp_var * 100, color='#2b5c8f', alpha=0.75, width=0.6, label='Individual Explained Variance (%)')
    ax1.set_xlabel('Principal Component Number', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Individual Explained Variance (%)', fontsize=11, fontweight='bold', color='#2b5c8f')
    ax1.tick_params(axis='y', labelcolor='#2b5c8f')
    ax1.set_xticks(comps)
    ax1.grid(True, linestyle='--', alpha=0.3)
    
    # Cumulative line plot
    ax2 = ax1.twinx()
    ax2.plot(comps, cum_var * 100, color='#d9534f', marker='o', linewidth=2.5, label='Cumulative Explained Variance (%)')
    ax2.set_ylabel('Cumulative Explained Variance (%)', fontsize=11, fontweight='bold', color='#d9534f')
    ax2.tick_params(axis='y', labelcolor='#d9534f')
    ax2.set_ylim([0, 105])
    
    # Reference thresholds
    ax2.axhline(90, color='orange', linestyle=':', linewidth=1.5, label='90% Threshold')
    ax2.axhline(95, color='darkgreen', linestyle='--', linewidth=1.5, label='95% Threshold')
    
    plt.title(f"{dataset_name}: PCA Scree Plot & Cumulative Explained Variance", fontsize=13, fontweight='bold', pad=15)
    
    # Combine legends
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='center right')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"      Saved scree plot figure: {output_path}")

def plot_pca_latent_projections(X_pca_df: pd.DataFrame, target_col: str, 
                                target_labels: dict, dataset_name: str, output_path: str):
    """
    Plots 2D (PC1 vs PC2) and 3D (PC1 vs PC2 vs PC3) projections colored by fraud target.
    """
    fig = plt.figure(figsize=(15, 6))
    
    # 2D projection
    ax1 = fig.add_subplot(1, 2, 1)
    unique_classes = sorted(X_pca_df[target_col].unique())
    colors = {0: '#2b5c8f', 1: '#d9534f', 2: '#2ca02c'}
    
    # Plot normal/licit first (background), fraud on top
    for cls in unique_classes:
        sub = X_pca_df[X_pca_df[target_col] == cls]
        # sample if too large for clean scatter
        if len(sub) > 5000 and cls == 0:
            sub = sub.sample(5000, random_state=42)
        lbl = target_labels.get(cls, f"Class {cls}")
        alpha = 0.4 if cls == 0 else 0.85
        s = 15 if cls == 0 else 35
        if "PC_2" in sub.columns:
            ax1.scatter(sub["PC_1"], sub["PC_2"], label=f"{lbl} (N={len(sub):,})", 
                        color=colors.get(cls, 'gray'), alpha=alpha, s=s, edgecolors='none' if cls == 0 else 'black', linewidth=0.5)
        else:
            ax1.scatter(sub["PC_1"], np.zeros_like(sub["PC_1"]), label=f"{lbl} (N={len(sub):,})", 
                        color=colors.get(cls, 'gray'), alpha=alpha, s=s)
        
    ax1.set_xlabel("Principal Component 1 (PC1)", fontsize=11, fontweight='bold')
    ax1.set_ylabel("Principal Component 2 (PC2)", fontsize=11, fontweight='bold')
    ax1.set_title("2D Latent Space Projection (PC1 vs PC2)", fontsize=12, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.4)
    ax1.legend(loc='best')
    
    # 3D projection (or 2D density if < 3 components)
    if "PC_3" in X_pca_df.columns:
        ax2 = fig.add_subplot(1, 2, 2, projection='3d')
        for cls in unique_classes:
            sub = X_pca_df[X_pca_df[target_col] == cls]
            if len(sub) > 3000 and cls == 0:
                sub = sub.sample(3000, random_state=42)
            lbl = target_labels.get(cls, f"Class {cls}")
            alpha = 0.35 if cls == 0 else 0.85
            s = 12 if cls == 0 else 30
            ax2.scatter(sub["PC_1"], sub["PC_2"], sub["PC_3"], label=lbl,
                        color=colors.get(cls, 'gray'), alpha=alpha, s=s, depthshade=True)
            
        ax2.set_xlabel("PC1", fontsize=9, fontweight='bold')
        ax2.set_ylabel("PC2", fontsize=9, fontweight='bold')
        ax2.set_zlabel("PC3", fontsize=9, fontweight='bold')
        ax2.set_title("3D Latent Space Projection (PC1 vs PC2 vs PC3)", fontsize=12, fontweight='bold')
        ax2.legend(loc='best')
    else:
        ax2 = fig.add_subplot(1, 2, 2)
        for cls in unique_classes:
            sub = X_pca_df[X_pca_df[target_col] == cls]
            lbl = target_labels.get(cls, f"Class {cls}")
            ax2.hist(sub["PC_1"], bins=30, alpha=0.5, label=lbl, color=colors.get(cls, 'gray'), density=True)
        ax2.set_xlabel("PC1", fontsize=11, fontweight='bold')
        ax2.set_ylabel("Density", fontsize=11, fontweight='bold')
        ax2.set_title("PC1 Latent Distribution", fontsize=12, fontweight='bold')
        ax2.legend(loc='best')
    
    plt.suptitle(f"{dataset_name}: PCA Latent Space Separation", fontsize=14, fontweight='bold', y=0.99)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"      Saved PCA latent projection figure: {output_path}")

def plot_pca_loadings_heatmap(loadings_df: pd.DataFrame, dataset_name: str, output_path: str, top_n_features: int = 15):
    """
    Plots heatmap of component loadings showing feature contributions to top principal components.
    """
    # Select top features with highest variance across top 3 PCs
    pc_subset = loadings_df.iloc[:min(3, len(loadings_df))]
    feature_importance = (pc_subset ** 2).sum(axis=0).sort_values(ascending=False)
    top_cols = list(feature_importance.head(top_n_features).index)
    
    plot_df = loadings_df[top_cols]
    
    fig, ax = plt.subplots(figsize=(max(10, len(top_cols) * 0.7), 4.5))
    cax = ax.matshow(plot_df, cmap='coolwarm', vmin=-0.6, vmax=0.6)
    fig.colorbar(cax, shrink=0.8, pad=0.04)
    
    ax.set_xticks(range(len(top_cols)))
    ax.set_yticks(range(len(plot_df)))
    ax.set_xticklabels(top_cols, rotation=45, ha='left', fontsize=9)
    ax.set_yticklabels(plot_df.index, fontsize=10, fontweight='bold')
    
    for i in range(len(plot_df)):
        for j in range(len(top_cols)):
            val = plot_df.iloc[i, j]
            ax.text(j, i, f"{val:.2f}", ha='center', va='center',
                    color='white' if abs(val) > 0.3 else 'black', fontsize=8)
            
    plt.title(f"{dataset_name}: PCA Component Loadings (Top Contributing Features)", fontsize=12, fontweight='bold', pad=25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"      Saved PCA loadings figure: {output_path}")

def run_pca_feature_extraction(dataset_name: str, df: pd.DataFrame, feature_cols: list,
                               target_col: str, target_labels: dict,
                               fig_dir: str, rep_dir: str, n_components: int = None) -> dict:
    """
    Executes end-to-end PCA feature extraction pipeline for a dataset.
    """
    print(f"\n[PCA Extraction] Running PCA Feature Extraction on {dataset_name}...")
    
    # 1. Fit PCA
    pca_model, scaler, X_pca_df, loadings_df, metadata = fit_pca_pipeline(
        df, feature_cols, target_col, n_components=n_components
    )
    
    # 2. Scree Plot
    scree_path = os.path.join(fig_dir, f"{dataset_name.lower().replace(' ', '_')}_pca_scree_plot.png")
    plot_scree_and_cumulative_variance(pca_model, metadata, dataset_name, scree_path)
    
    # 3. 2D & 3D Projections
    proj_path = os.path.join(fig_dir, f"{dataset_name.lower().replace(' ', '_')}_pca_projection_2d_3d.png")
    plot_pca_latent_projections(X_pca_df, target_col, target_labels, dataset_name, proj_path)
    
    # 4. Loadings Heatmap
    loadings_path = os.path.join(fig_dir, f"{dataset_name.lower().replace(' ', '_')}_pca_loadings.png")
    plot_pca_loadings_heatmap(loadings_df, dataset_name, loadings_path)
    
    # 5. Export Transformed Features Sample & Metadata
    pca_csv = os.path.join(rep_dir, f"{dataset_name.lower().replace(' ', '_')}_pca_features_sample.csv")
    X_pca_df.head(1000).to_csv(pca_csv, index=False)
    
    loadings_csv = os.path.join(rep_dir, f"{dataset_name.lower().replace(' ', '_')}_pca_loadings.csv")
    loadings_df.to_csv(loadings_csv)
    
    meta_json = os.path.join(rep_dir, f"{dataset_name.lower().replace(' ', '_')}_pca_metadata.json")
    with open(meta_json, "w") as f:
        json.dump(metadata, f, indent=2)
        
    print(f"      Saved PCA extracted features metadata: {meta_json}")
    
    return {
        "dataset_name": dataset_name,
        "selected_k": metadata["selected_components_k"],
        "pc1_var": metadata["pc1_explained_variance"],
        "pc2_var": metadata["pc2_explained_variance"],
        "cum_var": metadata["cumulative_variance_selected_k"],
        "scree_plot": scree_path,
        "projection_plot": proj_path,
        "loadings_plot": loadings_path,
        "metadata_json": meta_json,
        "X_pca_df": X_pca_df
    }

if __name__ == "__main__":
    BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    rep_dir = os.path.join(BASE_DIR, "analysis", "reports")
    fig_dir = os.path.join(BASE_DIR, "analysis", "figures")
    os.makedirs(rep_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)

    # Quick test with PaySim (raw tabular features before PCA)
    ps_path = os.path.join(BASE_DIR, "processed_datasets", "PaySim_Mobile_Money", "paysim_transfer_cashout_train_sample_100k.csv")
    if os.path.exists(ps_path):
        df_ps = pd.read_csv(ps_path).sample(n=10000, random_state=42)
        feats = [
            "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
            "errorBalanceOrig", "errorBalanceDest", "amount_to_oldbalance_ratio", "hour_of_day"
        ]
        res = run_pca_feature_extraction("PaySim Mobile Money", df_ps, feats, "isFraud", {0: "Legit", 1: "Fraud"}, fig_dir, rep_dir)
        print("Completed PCA test on:", res["dataset_name"], "k components:", res["selected_k"])
