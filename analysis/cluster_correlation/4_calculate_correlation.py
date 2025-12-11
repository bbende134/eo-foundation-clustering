"""
4_calculate_correlation.py - Compute pairwise cluster correlations via KDE intersection.

This script:
1. Loads KDE data from all datasets
2. Computes pairwise correlation using KDE intersection volume
3. Correlation = intersection / union (Jaccard-like metric)
4. Saves correlation matrices with visualization

Usage:
    uv run python analysis/cluster_correlation/4_calculate_correlation.py
"""

import os
import sys
import pickle
import argparse
import numpy as np
import matplotlib.pyplot as plt
from itertools import product, combinations
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

# Directories
KDE_DIR = os.path.join(os.path.dirname(__file__), 'kde_data')
CORR_DIR = os.path.join(os.path.dirname(__file__), 'correlation')
PLOTS_DIR = os.path.join(os.path.dirname(__file__), 'plots', 'supervision')

DATASETS = ['s2l2a', 's1rtc', 'nn', 'agg']


def load_kde_data(dataset_name, kde_dir=None):
    """Load KDE data for a dataset."""
    base_dir = kde_dir if kde_dir else KDE_DIR
    kde_file = os.path.join(base_dir, f"{dataset_name}_kde.pkl")
    if not os.path.exists(kde_file):
        return None
    
    with open(kde_file, 'rb') as f:
        return pickle.load(f)


def compute_kde_correlation(kde1, kde2):
    """
    Compute correlation between two KDE distributions.
    
    Correlation = intersection_volume / union_volume
    Where:
        intersection = sum(min(kde1, kde2))
        union = sum(max(kde1, kde2))
    
    Returns value in [0, 1] where 1 = identical distributions.
    """
    if kde1 is None or kde2 is None:
        return 0.0
    
    # Element-wise min and max
    intersection = np.minimum(kde1, kde2)
    union = np.maximum(kde1, kde2)
    
    intersection_vol = np.sum(intersection)
    union_vol = np.sum(union)
    
    if union_vol == 0:
        return 0.0
    
    return intersection_vol / union_vol


def compute_within_dataset_correlation(kde_results):
    """Compute correlation matrix for clusters within a single dataset."""
    clusters = kde_results['clusters']
    n_clusters = len(clusters)
    
    corr_matrix = np.zeros((n_clusters, n_clusters))
    
    for i in range(n_clusters):
        kde_i = clusters.get(i, {}).get('kde_values')
        for j in range(i, n_clusters):
            kde_j = clusters.get(j, {}).get('kde_values')
            
            corr = compute_kde_correlation(kde_i, kde_j)
            corr_matrix[i, j] = corr
            corr_matrix[j, i] = corr
    
    return corr_matrix


def compute_cross_dataset_correlation(kde_results1, kde_results2):
    """Compute correlation matrix between clusters of two datasets."""
    clusters1 = kde_results1['clusters']
    clusters2 = kde_results2['clusters']
    
    n1, n2 = len(clusters1), len(clusters2)
    corr_matrix = np.zeros((n1, n2))
    
    for i in range(n1):
        kde_i = clusters1.get(i, {}).get('kde_values')
        for j in range(n2):
            kde_j = clusters2.get(j, {}).get('kde_values')
            corr_matrix[i, j] = compute_kde_correlation(kde_i, kde_j)
    
    return corr_matrix


def find_extreme_pairs(corr_matrix, dataset1, dataset2, top_k=5):
    """Find top-k most and least correlated cluster pairs."""
    rows, cols = np.indices(corr_matrix.shape)
    flat_idx = np.argsort(corr_matrix.ravel())
    
    # Top k (most correlated)
    top_pairs = []
    for idx in flat_idx[-top_k:][::-1]:
        i, j = rows.ravel()[idx], cols.ravel()[idx]
        top_pairs.append({
            'cluster1': (dataset1, i),
            'cluster2': (dataset2, j),
            'correlation': corr_matrix[i, j]
        })
    
    # Bottom k (least correlated, excluding zeros)
    bottom_pairs = []
    for idx in flat_idx[:top_k]:
        i, j = rows.ravel()[idx], cols.ravel()[idx]
        if corr_matrix[i, j] > 0:  # Exclude zero correlations
            bottom_pairs.append({
                'cluster1': (dataset1, i),
                'cluster2': (dataset2, j),
                'correlation': corr_matrix[i, j]
            })
    
    return top_pairs, bottom_pairs


def plot_kde_comparison(kde_results1, kde_results2, cluster1, cluster2, 
                        dataset1, dataset2, correlation, save_path, title_suffix=""):
    """Plot KDE comparison with faded color scales for each distribution."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    X = kde_results1['grid_X']
    Y = kde_results1['grid_Y']
    
    kde1 = kde_results1['clusters'].get(cluster1, {}).get('kde_values')
    kde2 = kde_results2['clusters'].get(cluster2, {}).get('kde_values')
    
    # Plot KDE1 (viridis)
    if kde1 is not None:
        axes[0].contourf(X, Y, kde1, levels=20, cmap='viridis', alpha=0.8)
    axes[0].set_title(f"{dataset1.upper()} Cluster {cluster1}")
    axes[0].set_xlim(16, 23)
    axes[0].set_ylim(45.5, 49)
    
    # Plot KDE2 (plasma)
    if kde2 is not None:
        axes[1].contourf(X, Y, kde2, levels=20, cmap='plasma', alpha=0.8)
    axes[1].set_title(f"{dataset2.upper()} Cluster {cluster2}")
    axes[1].set_xlim(16, 23)
    axes[1].set_ylim(45.5, 49)
    
    # Plot BOTH overlaid with faded colors
    if kde1 is not None:
        axes[2].contourf(X, Y, kde1, levels=15, cmap='viridis', alpha=0.4)
    if kde2 is not None:
        axes[2].contourf(X, Y, kde2, levels=15, cmap='plasma', alpha=0.4)
    axes[2].set_title(f"Overlay (corr={correlation:.3f})\nViridis={dataset1.upper()}, Plasma={dataset2.upper()}")
    axes[2].set_xlim(16, 23)
    axes[2].set_ylim(45.5, 49)
    
    for ax in axes:
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.grid(True, linestyle='--', alpha=0.3)
    
    fig.suptitle(f"KDE Comparison{title_suffix}", fontsize=14)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Calculate cluster correlations")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Input/output directory (defaults to script directory)")
    args = parser.parse_args()
    
    # Use custom output dir or defaults
    if args.output_dir:
        kde_dir = os.path.join(args.output_dir, 'kde_data')
        corr_dir = os.path.join(args.output_dir, 'correlation')
        plots_dir = os.path.join(args.output_dir, 'plots', 'supervision')
    else:
        kde_dir = KDE_DIR
        corr_dir = CORR_DIR
        plots_dir = PLOTS_DIR
    
    print("Loading KDE data from all datasets...")
    
    kde_data = {}
    for ds in DATASETS:
        data = load_kde_data(ds, kde_dir=kde_dir)
        if data:
            kde_data[ds] = data
            print(f"  {ds}: {len(data['clusters'])} clusters")
        else:
            print(f"  {ds}: NOT FOUND")
    
    if len(kde_data) < 2:
        print("ERROR: Need at least 2 datasets with KDE data")
        return
    
    os.makedirs(corr_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    
    # Compute within-dataset correlations
    print("\nComputing within-dataset correlations...")
    within_corr = {}
    for ds, data in kde_data.items():
        corr = compute_within_dataset_correlation(data)
        within_corr[ds] = corr
        print(f"  {ds}: mean={corr.mean():.3f}, max={corr.max():.3f}")
    
    # LOGICAL CHANGE: Only compare specific dataset pairs (not all combinations)
    # User specified: s2l2a↔nn, s2l2a↔agg, nn↔agg, s1rtc↔s2l2a, s1rtc↔agg, s1rtc↔nn
    COMPARISON_PAIRS = [
        ('s2l2a', 'nn'),
        ('s2l2a', 'agg'),
        ('nn', 'agg'),
        ('s1rtc', 's2l2a'),
        ('s1rtc', 'agg'),
        ('s1rtc', 'nn'),
    ]
    
    cross_corr = {}
    all_top_pairs = []
    all_bottom_pairs = []
    
    print(f"\nComparing {len(COMPARISON_PAIRS)} specific dataset pairs...")
    for ds1, ds2 in tqdm(COMPARISON_PAIRS, desc="  Dataset pairs"):
        if ds1 not in kde_data or ds2 not in kde_data:
            print(f"  Skipping {ds1} vs {ds2}: missing data")
            continue
            
        corr = compute_cross_dataset_correlation(kde_data[ds1], kde_data[ds2])
        cross_corr[(ds1, ds2)] = corr
        
        top, bottom = find_extreme_pairs(corr, ds1, ds2, top_k=5)
        all_top_pairs.extend(top)
        all_bottom_pairs.extend(bottom)
        
        print(f"  {ds1} vs {ds2}: mean={corr.mean():.3f}, max={corr.max():.3f}")
    
    # Save results
    output_file = os.path.join(corr_dir, "correlation_matrix.npz")
    np.savez_compressed(
        output_file,
        within_corr={k: v for k, v in within_corr.items()},
        cross_corr={str(k): v for k, v in cross_corr.items()},
        datasets=list(kde_data.keys())
    )
    print(f"\nSaved: {output_file}")
    
    # Save as pickle for full data
    with open(os.path.join(corr_dir, "correlation_data.pkl"), 'wb') as f:
        pickle.dump({
            'within_corr': within_corr,
            'cross_corr': cross_corr,
            'top_pairs': all_top_pairs,
            'bottom_pairs': all_bottom_pairs,
            'datasets': list(kde_data.keys())
        }, f)
    
    # Plot top 5 and bottom 5 for EACH comparison pair (not just global)
    print("\nPlotting extreme correlation pairs for each comparison...")
    
    for (ds1, ds2), corr_matrix in cross_corr.items():
        print(f"  {ds1} vs {ds2}...")
        
        # Find top 5 and bottom 5 for this pair
        top_pairs, bottom_pairs = find_extreme_pairs(corr_matrix, ds1, ds2, top_k=5)
        
        # Plot top 5 for this pair
        for i, pair in enumerate(top_pairs):
            _, c1 = pair['cluster1']
            _, c2 = pair['cluster2']
            plot_kde_comparison(
                kde_data[ds1], kde_data[ds2], c1, c2, ds1, ds2,
                pair['correlation'],
                os.path.join(plots_dir, f"{ds1}_vs_{ds2}_top{i+1}_c{c1}_c{c2}.png"),
                title_suffix=f" - HIGH CORRELATION ({ds1.upper()} vs {ds2.upper()})"
            )
        
        # Plot bottom 5 for this pair
        for i, pair in enumerate(bottom_pairs):
            _, c1 = pair['cluster1']
            _, c2 = pair['cluster2']
            plot_kde_comparison(
                kde_data[ds1], kde_data[ds2], c1, c2, ds1, ds2,
                pair['correlation'],
                os.path.join(plots_dir, f"{ds1}_vs_{ds2}_bottom{i+1}_c{c1}_c{c2}.png"),
                title_suffix=f" - LOW CORRELATION ({ds1.upper()} vs {ds2.upper()})"
            )
    
    print("\nDone! Run 5_plot_correlation_matrix.py for final visualizations.")


if __name__ == "__main__":
    main()
