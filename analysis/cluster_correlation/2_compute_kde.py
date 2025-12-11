"""
2_compute_kde.py - Compute and save KDE distributions per cluster.

This script:
1. Loads cluster data from step 1
2. Computes 2D KDE on (lat, lon) for each cluster
3. Evaluates KDE on a common grid
4. Saves KDE data and creates visualization plots

Usage:
    uv run python analysis/cluster_correlation/2_compute_kde.py --dataset s2l2a
"""

import os
import sys
import argparse
import pickle
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import geopandas as gpd
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

# Directories
CLUSTER_DIR = os.path.join(os.path.dirname(__file__), 'cluster_data')
KDE_DIR = os.path.join(os.path.dirname(__file__), 'kde_data')
PLOTS_DIR = os.path.join(os.path.dirname(__file__), 'plots', 'supervision')
HELPERS_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'helpers')

# Common grid for KDE evaluation (Hungary bounds)
LON_MIN, LON_MAX = 16.0, 23.0
LAT_MIN, LAT_MAX = 45.5, 49.0
GRID_SIZE = 200


def create_common_grid():
    """Create common (lon, lat) grid for KDE evaluation."""
    x_grid = np.linspace(LON_MIN, LON_MAX, GRID_SIZE)
    y_grid = np.linspace(LAT_MIN, LAT_MAX, GRID_SIZE)
    X, Y = np.meshgrid(x_grid, y_grid)
    positions = np.vstack([X.ravel(), Y.ravel()])
    return X, Y, positions


def compute_cluster_kde(lats, lons, labels, cluster_id, positions):
    """Compute KDE for a single cluster."""
    mask = labels == cluster_id
    cluster_lats = lats[mask]
    cluster_lons = lons[mask]
    
    if len(cluster_lats) < 10:
        # Too few points for meaningful KDE
        return None, 0
    
    values = np.vstack([cluster_lons, cluster_lats])
    
    try:
        kde = gaussian_kde(values)
        Z = kde(positions)
        return Z, len(cluster_lats)
    except Exception as e:
        print(f"    Warning: KDE failed for cluster {cluster_id}: {e}")
        return None, len(cluster_lats)


def compute_all_kdes(lats, lons, labels, n_clusters):
    """Compute KDEs for all clusters."""
    X, Y, positions = create_common_grid()
    
    kde_results = {
        'grid_X': X,
        'grid_Y': Y,
        'grid_shape': (GRID_SIZE, GRID_SIZE),
        'lon_range': (LON_MIN, LON_MAX),
        'lat_range': (LAT_MIN, LAT_MAX),
        'clusters': {}
    }
    
    print(f"Computing KDEs for {n_clusters} clusters...")
    
    for cluster_id in tqdm(range(n_clusters), desc="  Computing KDEs"):
        Z, n_points = compute_cluster_kde(lats, lons, labels, cluster_id, positions)
        
        if Z is not None:
            kde_results['clusters'][cluster_id] = {
                'kde_values': Z.reshape(X.shape),
                'n_points': n_points,
                'volume': np.sum(Z) * (LON_MAX - LON_MIN) * (LAT_MAX - LAT_MIN) / (GRID_SIZE ** 2)
            }
        else:
            kde_results['clusters'][cluster_id] = {
                'kde_values': None,
                'n_points': n_points,
                'volume': 0
            }
    
    valid_clusters = sum(1 for c in kde_results['clusters'].values() if c['kde_values'] is not None)
    print(f"  Valid KDEs: {valid_clusters}/{n_clusters}")
    
    return kde_results


def plot_kde_grid(kde_results, dataset_name, save_path, max_clusters=16):
    """Plot grid of KDE heatmaps for each cluster."""
    clusters = kde_results['clusters']
    n_clusters = min(len(clusters), max_clusters)
    
    # Calculate grid dimensions
    n_cols = 4
    n_rows = (n_clusters + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes] if n_clusters == 1 else axes.flatten()
    
    X, Y = kde_results['grid_X'], kde_results['grid_Y']
    
    for idx, cluster_id in enumerate(list(clusters.keys())[:max_clusters]):
        ax = axes[idx]
        cluster_data = clusters[cluster_id]
        
        if cluster_data['kde_values'] is not None:
            cf = ax.contourf(X, Y, cluster_data['kde_values'], levels=20, cmap='viridis', alpha=0.8)
            ax.set_title(f"Cluster {cluster_id}\n(n={cluster_data['n_points']})", fontsize=10)
        else:
            ax.text(0.5, 0.5, f"C{cluster_id}\nNo KDE\n(n={cluster_data['n_points']})", 
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f"Cluster {cluster_id}", fontsize=10)
        
        ax.set_xlim(LON_MIN, LON_MAX)
        ax.set_ylim(LAT_MIN, LAT_MAX)
        ax.set_aspect('equal')
        ax.tick_params(labelsize=8)
    
    # Hide empty subplots
    for idx in range(n_clusters, len(axes)):
        axes[idx].set_visible(False)
    
    fig.suptitle(f"{dataset_name.upper()} - Cluster KDE Distributions", fontsize=14)
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved: {save_path}")


def plot_kde_overlay(kde_results, dataset_name, save_path):
    """Plot all cluster KDEs overlaid on Hungary map."""
    hungary_map = None
    map_path = os.path.join(HELPERS_DIR, 'hungary.geojson')
    if os.path.exists(map_path):
        hungary_map = gpd.read_file(map_path)
    
    fig, ax = plt.subplots(figsize=(14, 10))
    
    if hungary_map is not None:
        hungary_map.plot(ax=ax, color="#90EE90", edgecolor="black", alpha=0.3)
    
    X, Y = kde_results['grid_X'], kde_results['grid_Y']
    clusters = kde_results['clusters']
    
    # Sum all valid KDEs to show overall coverage
    combined_kde = np.zeros_like(X)
    for cluster_data in clusters.values():
        if cluster_data['kde_values'] is not None:
            combined_kde += cluster_data['kde_values']
    
    # Normalize
    if combined_kde.max() > 0:
        combined_kde /= combined_kde.max()
    
    cf = ax.contourf(X, Y, combined_kde, levels=20, cmap='RdYlGn_r', alpha=0.7)
    fig.colorbar(cf, ax=ax, label="Combined Density (normalized)")
    
    ax.set_title(f"{dataset_name.upper()} - Combined Cluster KDE Overlay")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.grid(True, linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Compute KDE distributions per cluster")
    parser.add_argument("--dataset", type=str, required=True, choices=['s2l2a', 's1rtc', 'nn', 'agg'],
                        help="Dataset to process")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory (defaults to script directory)")
    args = parser.parse_args()
    
    # Use custom output dir or defaults
    if args.output_dir:
        cluster_dir = os.path.join(args.output_dir, 'cluster_data')
        kde_dir = os.path.join(args.output_dir, 'kde_data')
        plots_dir = os.path.join(args.output_dir, 'plots', 'supervision')
    else:
        cluster_dir = CLUSTER_DIR
        kde_dir = KDE_DIR
        plots_dir = PLOTS_DIR
    
    # Load cluster data
    cluster_file = os.path.join(cluster_dir, f"{args.dataset}_clusters.npz")
    if not os.path.exists(cluster_file):
        print(f"ERROR: Cluster file not found: {cluster_file}")
        print("Run 1_cluster_and_filter.py first.")
        return
    
    data = np.load(cluster_file)
    lats = data['lats']
    lons = data['lons']
    labels = data['labels']
    n_clusters = int(data['n_clusters'])
    
    print(f"Loaded {len(lats)} points with {n_clusters} clusters")
    
    # Create output directories
    os.makedirs(kde_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    
    # Compute KDEs
    kde_results = compute_all_kdes(lats, lons, labels, n_clusters)
    
    # Save KDE data
    output_file = os.path.join(kde_dir, f"{args.dataset}_kde.pkl")
    with open(output_file, 'wb') as f:
        pickle.dump(kde_results, f)
    print(f"Saved: {output_file}")
    
    # Supervision plots
    plot_kde_grid(
        kde_results, args.dataset,
        os.path.join(plots_dir, f"{args.dataset}_kde_grid.png")
    )
    
    plot_kde_overlay(
        kde_results, args.dataset,
        os.path.join(plots_dir, f"{args.dataset}_kde_overlay.png")
    )
    
    print("\nDone!")


if __name__ == "__main__":
    main()
