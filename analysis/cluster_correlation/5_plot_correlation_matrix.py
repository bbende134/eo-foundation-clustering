"""
5_plot_correlation_matrix.py - Visualize correlation results.

This script:
1. Loads correlation data from step 4
2. Creates within-dataset correlation heatmaps
3. Creates cross-dataset correlation matrix
4. Generates hierarchical clustering dendrogram

Usage:
    uv run python analysis/cluster_correlation/5_plot_correlation_matrix.py
"""

import os
import sys
import pickle
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

# Directories
CORR_DIR = os.path.join(os.path.dirname(__file__), 'correlation')
PLOTS_DIR = os.path.join(os.path.dirname(__file__), 'plots')


def plot_within_dataset_matrices(within_corr, save_path):
    """Plot correlation matrices for each dataset."""
    n_datasets = len(within_corr)
    
    fig, axes = plt.subplots(1, n_datasets, figsize=(6 * n_datasets, 5))
    if n_datasets == 1:
        axes = [axes]
    
    for idx, (ds, corr) in enumerate(within_corr.items()):
        ax = axes[idx]
        
        # Mask diagonal for better visualization
        mask = np.eye(len(corr), dtype=bool)
        
        sns.heatmap(corr, ax=ax, cmap='RdYlGn', vmin=0, vmax=1,
                    mask=mask, square=True, cbar_kws={'label': 'Correlation'})
        
        ax.set_title(f"{ds.upper()}\nWithin-Dataset Cluster Correlation")
        ax.set_xlabel("Cluster ID")
        ax.set_ylabel("Cluster ID")
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_cross_dataset_matrix(cross_corr, datasets, save_path):
    """Plot large heatmap of all cross-dataset correlations."""
    # Build combined matrix
    # Each dataset has N clusters, so total is 4*N x 4*N for full view
    # But we'll show only cross-dataset pairs (off-diagonal blocks)
    
    # Get cluster counts
    n_datasets = len(datasets)
    n_clusters_per = None
    for key, corr in cross_corr.items():
        n_clusters_per = corr.shape[0]
        break
    
    if n_clusters_per is None:
        print("No cross-dataset correlations found")
        return
    
    fig, axes = plt.subplots(n_datasets - 1, n_datasets - 1, 
                              figsize=(4 * (n_datasets - 1), 4 * (n_datasets - 1)))
    
    if n_datasets == 2:
        axes = np.array([[axes]])
    
    # Fill in cross-correlation matrices
    for i, ds1 in enumerate(datasets[:-1]):
        for j, ds2 in enumerate(datasets[1:]):
            ax = axes[i, j] if n_datasets > 2 else axes[0, 0]
            
            key = (ds1, ds2) if (ds1, ds2) in cross_corr else (ds2, ds1)
            if key in cross_corr:
                corr = cross_corr[key]
                if key[0] != ds1:
                    corr = corr.T  # Transpose if order was reversed
                
                sns.heatmap(corr, ax=ax, cmap='RdYlGn', vmin=0, vmax=1,
                           cbar=True, cbar_kws={'shrink': 0.5})
                ax.set_xlabel(f"{ds2.upper()} clusters")
                ax.set_ylabel(f"{ds1.upper()} clusters")
                ax.set_title(f"{ds1.upper()} vs {ds2.upper()}")
            else:
                ax.set_visible(False)
    
    fig.suptitle("Cross-Dataset Cluster Correlations", fontsize=14)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_summary_matrix(within_corr, cross_corr, datasets, save_path):
    """Plot a summary matrix showing mean correlations between datasets."""
    n = len(datasets)
    summary = np.zeros((n, n))
    
    # Fill diagonal with mean within-dataset correlation
    for i, ds in enumerate(datasets):
        if ds in within_corr:
            corr = within_corr[ds]
            # Exclude diagonal (self-correlation = 1)
            mask = ~np.eye(len(corr), dtype=bool)
            summary[i, i] = corr[mask].mean()
    
    # Fill off-diagonal with mean cross-dataset correlation
    for i, ds1 in enumerate(datasets):
        for j, ds2 in enumerate(datasets):
            if i != j:
                key = (ds1, ds2) if (ds1, ds2) in cross_corr else (ds2, ds1)
                if key in cross_corr:
                    summary[i, j] = cross_corr[key].mean()
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    sns.heatmap(summary, ax=ax, cmap='RdYlGn', vmin=0, vmax=1,
                annot=True, fmt='.3f', square=True,
                xticklabels=[ds.upper() for ds in datasets],
                yticklabels=[ds.upper() for ds in datasets],
                cbar_kws={'label': 'Mean Correlation'})
    
    ax.set_title("Dataset-Level Correlation Summary\n(Mean cluster-pair correlation)")
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_dendrogram(within_corr, datasets, save_path):
    """Plot hierarchical clustering of all clusters based on correlation."""
    # Build combined distance matrix from within-dataset correlations
    # Distance = 1 - correlation
    
    all_labels = []
    all_distances = []
    
    for ds in datasets:
        if ds in within_corr:
            corr = within_corr[ds]
            n = len(corr)
            for i in range(n):
                all_labels.append(f"{ds.upper()}-C{i}")
    
    # For dendrogram, we need a distance matrix across all clusters
    # This is complex - simplified version using within-dataset only
    
    fig, axes = plt.subplots(1, len(within_corr), figsize=(6 * len(within_corr), 6))
    if len(within_corr) == 1:
        axes = [axes]
    
    for idx, (ds, corr) in enumerate(within_corr.items()):
        ax = axes[idx]
        
        # Convert correlation to distance
        dist = 1 - corr
        np.fill_diagonal(dist, 0)
        
        # Make symmetric and convert to condensed form
        dist = (dist + dist.T) / 2
        condensed = squareform(dist)
        
        # Hierarchical clustering
        Z = linkage(condensed, method='average')
        
        dendrogram(Z, ax=ax, labels=[f"C{i}" for i in range(len(corr))],
                   leaf_rotation=90, leaf_font_size=8)
        ax.set_title(f"{ds.upper()} Cluster Hierarchy")
        ax.set_ylabel("Distance (1 - correlation)")
    
    fig.suptitle("Cluster Dendrograms (by spatial correlation)", fontsize=14)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot correlation matrices")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Input/output directory (defaults to script directory)")
    args = parser.parse_args()
    
    # Use custom output dir or defaults
    if args.output_dir:
        corr_dir = os.path.join(args.output_dir, 'correlation')
        plots_dir = os.path.join(args.output_dir, 'plots')
    else:
        corr_dir = CORR_DIR
        plots_dir = PLOTS_DIR
    
    # Load correlation data
    pkl_file = os.path.join(corr_dir, "correlation_data.pkl")
    if not os.path.exists(pkl_file):
        print(f"ERROR: Correlation data not found: {pkl_file}")
        print("Run 4_calculate_correlation.py first.")
        return
    
    with open(pkl_file, 'rb') as f:
        data = pickle.load(f)
    
    within_corr = data['within_corr']
    cross_corr = data['cross_corr']
    datasets = data['datasets']
    
    print(f"Loaded correlation data for {len(datasets)} datasets")
    
    os.makedirs(plots_dir, exist_ok=True)
    
    # Generate visualizations
    print("\nGenerating correlation visualizations...")
    
    # 1. Within-dataset matrices
    plot_within_dataset_matrices(
        within_corr,
        os.path.join(plots_dir, "within_dataset_matrices.png")
    )
    
    # 2. Cross-dataset matrix
    plot_cross_dataset_matrix(
        cross_corr, datasets,
        os.path.join(plots_dir, "cross_dataset_matrix.png")
    )
    
    # 3. Summary matrix
    plot_summary_matrix(
        within_corr, cross_corr, datasets,
        os.path.join(plots_dir, "summary_matrix.png")
    )
    
    # 4. Dendrograms
    plot_dendrogram(
        within_corr, datasets,
        os.path.join(plots_dir, "cluster_dendrograms.png")
    )
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)
    print(f"\nOutput files in: {plots_dir}/")
    print("  - within_dataset_matrices.png")
    print("  - cross_dataset_matrix.png") 
    print("  - summary_matrix.png")
    print("  - cluster_dendrograms.png")


if __name__ == "__main__":
    main()
