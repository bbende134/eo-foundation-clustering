"""
1_cluster_and_filter.py - Cluster embeddings and filter to Hungary polygon.

LOGICAL CHANGES from original:
1. Uses three_stage_clustering from terra_analysis.py (KMeans + DBSCAN) instead of pure KMeans
2. Auto-detects latest npz files from plots/ directory
3. Uses 100 coarse clusters by default (variable final count from DBSCAN)
4. All datasets loaded from npz files, not Milvus

Usage:
    uv run python analysis/cluster_correlation/1_cluster_and_filter.py --dataset s2l2a
    uv run python analysis/cluster_correlation/1_cluster_and_filter.py --dataset nn
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import geopandas as gpd
from shapely.geometry import Point, shape
import json
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

# Output directories
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'cluster_data')
PLOTS_DIR = os.path.join(os.path.dirname(__file__), 'plots', 'supervision')
HELPERS_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'helpers')


def find_latest_plots_dir():
    """Auto-detect latest plots directory with npz files."""
    plots_base = os.path.join(os.path.dirname(__file__), '..', '..', 'plots')
    if not os.path.exists(plots_base):
        return None
    
    dirs = sorted([d for d in os.listdir(plots_base) 
                   if os.path.isdir(os.path.join(plots_base, d))], reverse=True)
    
    for d in dirs:
        dir_path = os.path.join(plots_base, d)
        npz_files = [f for f in os.listdir(dir_path) if f.endswith('.npz')]
        if npz_files:
            return dir_path
    return None


def load_hungary_polygon():
    """Load Hungary polygon for filtering."""
    geojson_path = os.path.join(HELPERS_DIR, 'hungary.geojson')
    with open(geojson_path) as f:
        data = json.load(f)
    return shape(data['geometry'])


def filter_to_hungary(lats, lons, embeddings, polygon):
    """Filter points to be inside Hungary polygon."""
    print("Filtering points to Hungary polygon...")
    mask = np.zeros(len(lats), dtype=bool)
    
    for i in tqdm(range(len(lats)), desc="  Checking points"):
        point = Point(lons[i], lats[i])
        mask[i] = polygon.contains(point)
    
    n_before = len(lats)
    n_after = mask.sum()
    print(f"  Filtered: {n_before} -> {n_after} points ({100*n_after/n_before:.1f}% kept)")
    
    return lats[mask], lons[mask], embeddings[mask]


def load_from_npz(npz_path, emb_key='embeddings'):
    """Load embeddings from .npz file."""
    print(f"Loading from {npz_path}...")
    data = np.load(npz_path)
    
    # Get lat/lon keys
    lat_key = 'lats' if 'lats' in data.files else 'lat'
    lon_key = 'lons' if 'lons' in data.files else 'lon'
    
    # For high_res_results.npz, we need to get coords from terra file
    if lat_key not in data.files:
        print(f"  WARNING: No lat/lon in {npz_path}, will need terra coords")
        return None, None, data[emb_key].astype(np.float32)
    
    return (
        data[lat_key].astype(np.float32),
        data[lon_key].astype(np.float32),
        data[emb_key].astype(np.float32)
    )


def cluster_embeddings(embeddings, n_coarse=100):
    """
    LOGICAL CHANGE: Use three_stage_clustering instead of simple KMeans.
    This runs KMeans(k=n_coarse) then DBSCAN within each cluster,
    producing a variable number of final clusters based on data density.
    """
    print(f"Three-stage clustering: {len(embeddings)} embeddings (coarse k={n_coarse})...")
    
    from analysis.terra_analysis import three_stage_clustering
    
    labels = three_stage_clustering(
        embeddings, 
        n_coarse=n_coarse,
        eps_per_cluster=0.15,
        min_samples=10,
        use_gpu=False
    )
    
    unique_labels = set(labels) - {-1}
    n_clusters = len(unique_labels)
    n_noise = (labels == -1).sum()
    print(f"  Final: {n_clusters} clusters, {n_noise} noise points")
    
    return labels, n_clusters


def plot_clusters_spatial(lats, lons, labels, title, save_path):
    """Plot clusters on Hungary map with continuous color scale."""
    hungary_map = None
    map_path = os.path.join(HELPERS_DIR, 'hungary.geojson')
    if os.path.exists(map_path):
        hungary_map = gpd.read_file(map_path)
    
    fig, ax = plt.subplots(figsize=(14, 10))
    
    if hungary_map is not None:
        hungary_map.plot(ax=ax, color="#90EE90", edgecolor="black", alpha=0.3)
    
    # Filter out noise points for main scatter
    valid_mask = labels != -1
    valid_labels = labels[valid_mask]
    valid_lats = lats[valid_mask]
    valid_lons = lons[valid_mask]
    
    # Plot with continuous color scale based on cluster ID (viridis)
    scatter = ax.scatter(valid_lons, valid_lats, c=valid_labels, 
                         cmap='viridis', s=2, alpha=0.6)
    fig.colorbar(scatter, ax=ax, label='Cluster ID', shrink=0.8)
    
    # Plot noise points in gray
    noise_mask = labels == -1
    if noise_mask.sum() > 0:
        ax.scatter(lons[noise_mask], lats[noise_mask], c='gray', s=1, alpha=0.2, label='Noise')
    
    ax.set_title(title)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_xlim(16.0, 23.0)
    ax.set_ylim(45.5, 49.0)
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.legend(loc='upper right', fontsize=8, ncol=2)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved: {save_path}")


def plot_cluster_histogram(labels, title, save_path):
    """Plot histogram of cluster sizes."""
    # Exclude noise (-1) from histogram
    valid_labels = labels[labels != -1]
    unique, counts = np.unique(valid_labels, return_counts=True)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(range(len(counts)), sorted(counts, reverse=True), color='steelblue', edgecolor='black')
    ax.set_xlabel("Cluster Rank (by size)")
    ax.set_ylabel("Number of Points")
    ax.set_title(f"{title}\n(Noise points: {(labels == -1).sum()})")
    ax.grid(True, linestyle='--', alpha=0.3, axis='y')
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved: {save_path}")


# Dataset configurations - all from npz files
DATASET_CONFIG = {
    's2l2a': {'npz_pattern': 'terra_terra_S2L2A_data.npz', 'emb_key': 'embeddings'},
    's1rtc': {'npz_pattern': 'terra_terra_S1RTC_data.npz', 'emb_key': 'embeddings'},
    'nn': {'npz_pattern': 'high_res_results.npz', 'emb_key': 'nn_embeddings', 
           'coords_from': 'terra_terra_S2L2A_data.npz'},
    'agg': {'npz_pattern': 'high_res_results.npz', 'emb_key': 'agg_embeddings',
            'coords_from': 'terra_terra_S2L2A_data.npz'},
}


def main():
    parser = argparse.ArgumentParser(description="Cluster embeddings and filter to Hungary")
    parser.add_argument("--dataset", type=str, required=True, choices=['s2l2a', 's1rtc', 'nn', 'agg'],
                        help="Dataset to process")
    parser.add_argument("--plots-dir", type=str, default=None, 
                        help="Path to plots directory with npz files (auto-detects latest if not specified)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory (defaults to script directory)")
    parser.add_argument("--n-coarse", type=int, default=100, help="Number of coarse KMeans clusters")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of points (for testing)")
    parser.add_argument("--plot-only", action="store_true",
                        help="Only regenerate plots from existing cluster data (skip clustering)")
    args = parser.parse_args()
    
    # Use custom output dir or defaults
    if args.output_dir:
        cluster_dir = os.path.join(args.output_dir, 'cluster_data')
        plots_dir = os.path.join(args.output_dir, 'plots', 'supervision')
    else:
        cluster_dir = OUTPUT_DIR
        plots_dir = PLOTS_DIR
    
    os.makedirs(cluster_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    
    # Plot-only mode: load existing cluster data and regenerate plots
    if args.plot_only:
        cluster_file = os.path.join(cluster_dir, f"{args.dataset}_clusters.npz")
        if not os.path.exists(cluster_file):
            print(f"ERROR: Cluster file not found: {cluster_file}")
            return
        
        print(f"Loading existing cluster data from {cluster_file}...")
        data = np.load(cluster_file)
        lats = data['lats']
        lons = data['lons']
        labels = data['labels']
        n_clusters = int(data['n_clusters'])
        
        print(f"  {len(lats)} points, {n_clusters} clusters")
        
        # Regenerate plots
        plot_clusters_spatial(
            lats, lons, labels,
            f"{args.dataset.upper()} Clusters ({n_clusters})",
            os.path.join(plots_dir, f"{args.dataset}_clusters.png")
        )
        
        plot_cluster_histogram(
            labels,
            f"{args.dataset.upper()} Cluster Size Distribution",
            os.path.join(plots_dir, f"{args.dataset}_cluster_hist.png")
        )
        
        print("Done!")
        return
    
    config = DATASET_CONFIG[args.dataset]
    
    # Find plots directory
    input_plots_dir = args.plots_dir or find_latest_plots_dir()
    if not input_plots_dir:
        print("ERROR: No plots directory found. Specify with --plots-dir")
        return
    print(f"Using plots directory: {input_plots_dir}")
    
    # Load embeddings
    npz_path = os.path.join(input_plots_dir, config['npz_pattern'])
    if not os.path.exists(npz_path):
        print(f"ERROR: File not found: {npz_path}")
        return
    
    lats, lons, embeddings = load_from_npz(npz_path, emb_key=config['emb_key'])
    
    # If coords not in file (high_res_results.npz), load from terra file
    if lats is None and 'coords_from' in config:
        coords_path = os.path.join(input_plots_dir, config['coords_from'])
        print(f"  Loading coordinates from {config['coords_from']}...")
        coords_data = np.load(coords_path)
        lats = coords_data['lats'].astype(np.float32)
        lons = coords_data['lons'].astype(np.float32)
    
    if args.limit:
        lats, lons, embeddings = lats[:args.limit], lons[:args.limit], embeddings[:args.limit]
    
    print(f"Loaded {len(embeddings)} points, embedding dim: {embeddings.shape[1]}")
    
    # Filter to Hungary
    hungary_poly = load_hungary_polygon()
    lats, lons, embeddings = filter_to_hungary(lats, lons, embeddings, hungary_poly)
    
    if len(embeddings) < 100:
        print(f"ERROR: Not enough points ({len(embeddings)}) for clustering")
        return
    
    # Cluster using three-stage method
    labels, n_clusters = cluster_embeddings(embeddings, n_coarse=args.n_coarse)
    
    # Save results
    output_file = os.path.join(cluster_dir, f"{args.dataset}_clusters.npz")
    np.savez_compressed(
        output_file,
        lats=lats,
        lons=lons,
        embeddings=embeddings,
        labels=labels,
        n_clusters=n_clusters,
        n_coarse=args.n_coarse
    )
    print(f"Saved: {output_file}")
    
    # Supervision plots
    plot_clusters_spatial(
        lats, lons, labels,
        f"{args.dataset.upper()} Clusters ({n_clusters} from k={args.n_coarse})",
        os.path.join(plots_dir, f"{args.dataset}_clusters.png")
    )
    
    plot_cluster_histogram(
        labels,
        f"{args.dataset.upper()} Cluster Size Distribution",
        os.path.join(plots_dir, f"{args.dataset}_cluster_hist.png")
    )
    
    print("\nDone!")


if __name__ == "__main__":
    main()
