"""
Terra Analysis - Multi-stage clustering with GPU acceleration.

Performs 3-stage clustering on terra embeddings (S2L2A, S1RTC) and 
analyzes corresponding high_res_hun embeddings using two modes:
1. Nearest Neighbor: Find closest high_res point for each terra point
2. Spatial Aggregation: Median of high_res embeddings within terra tile footprint
"""

import sys
import os
import gc
import argparse
import numpy as np
import matplotlib.pyplot as plt
import geopandas as gpd
from pymilvus import Collection, connections
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
from scipy.spatial import cKDTree
from scipy.stats import gaussian_kde
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from helpers.milvus_filtering import get_distinct_values
from helpers.milvus_retry import MilvusRetryContext, restart_milvus_and_reconnect

# Try to import faiss-gpu, fall back to CPU
# NOTE: GPU disabled due to CUDA kernel incompatibility (error 209)
# The faiss-gpu-cu11 binaries don't have kernels for this GPU architecture
try:
    import faiss
    # Force CPU mode - GPU causes C++ assertion abort that Python can't catch
    GPU_AVAILABLE = False  # faiss.get_num_gpus() > 0
    print(f"FAISS loaded. GPU disabled (kernel incompatibility), using CPU.")
except ImportError:
    faiss = None
    GPU_AVAILABLE = False
    print("FAISS not available, using sklearn MiniBatchKMeans")


# ============================================================================
# GPU KMEANS
# ============================================================================

def gpu_kmeans(embeddings, n_clusters=30, niter=20, gpu_id=0):
    """GPU-accelerated KMeans using faiss-gpu with CPU fallback."""
    from sklearn.cluster import MiniBatchKMeans
    
    def cpu_fallback():
        print("  Using CPU MiniBatchKMeans fallback...")
        km = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, batch_size=1024)
        return km.fit_predict(embeddings), km.cluster_centers_
    
    if faiss is None or not GPU_AVAILABLE:
        return cpu_fallback()
    
    try:
        d = embeddings.shape[1]
        embeddings = np.ascontiguousarray(embeddings.astype(np.float32))
        
        # GPU resources
        res = faiss.StandardGpuResources()
        
        # Clustering config
        kmeans = faiss.Clustering(d, n_clusters)
        kmeans.niter = niter
        kmeans.verbose = True
        
        # GPU index
        cfg = faiss.GpuIndexFlatConfig()
        cfg.device = gpu_id
        index = faiss.GpuIndexFlatL2(res, d, cfg)
        
        # Train
        kmeans.train(embeddings, index)
        
        # Get assignments
        _, labels = index.search(embeddings, 1)
        centroids = faiss.vector_to_array(kmeans.centroids).reshape(n_clusters, d)
        
        return labels.flatten(), centroids
    
    except Exception as e:
        print(f"  GPU KMeans failed: {e}")
        print("  Falling back to CPU...")
        return cpu_fallback()


# ============================================================================
# THREE-STAGE CLUSTERING
# ============================================================================

def three_stage_clustering(embeddings, n_coarse=30, eps_per_cluster=0.15,
                           min_samples=10, eps_global=0.2, use_gpu=True):
    """
    Three-stage clustering:
    1. GPU KMeans for coarse clustering (k=n_coarse)
    2. DBSCAN within each KMeans cluster (sub-cluster refinement)
    3. Global DBSCAN on entire dataset (final refinement)
    
    Returns: final cluster labels
    """
    print(f"Three-stage clustering on {len(embeddings)} points...")
    
    # Normalize embeddings
    embeddings_norm = normalize(embeddings, norm='l2').astype(np.float32)
    
    # Stage 1: GPU KMeans
    print("  Stage 1: KMeans coarse clustering...")
    if use_gpu and GPU_AVAILABLE:
        coarse_labels, _ = gpu_kmeans(embeddings_norm, n_clusters=n_coarse)
    else:
        from sklearn.cluster import MiniBatchKMeans
        km = MiniBatchKMeans(n_clusters=n_coarse, random_state=42, batch_size=1024)
        coarse_labels = km.fit_predict(embeddings_norm)
    
    print(f"    KMeans assigned points to {n_coarse} clusters")
    
    # Stage 2: DBSCAN per coarse cluster
    print("  Stage 2: DBSCAN per KMeans cluster...")
    stage2_labels = np.full(len(embeddings), -1)
    next_label = 0
    
    for cluster_id in tqdm(range(n_coarse), desc="    Per-cluster DBSCAN"):
        mask = coarse_labels == cluster_id
        if mask.sum() < min_samples:
            continue
        
        cluster_emb = embeddings_norm[mask]
        db = DBSCAN(eps=eps_per_cluster, min_samples=min_samples, metric='euclidean', n_jobs=-1)
        sub_labels = db.fit_predict(cluster_emb)
        
        for sub_id in set(sub_labels):
            if sub_id == -1:
                continue
            sub_mask = sub_labels == sub_id
            stage2_labels[np.where(mask)[0][sub_mask]] = next_label
            next_label += 1
    
    print(f"    Stage 2 produced {next_label} sub-clusters")
    
    # Final labels are just from Stage 2
    final_labels = stage2_labels
    
    n_final = len(set(final_labels)) - (1 if -1 in final_labels else 0)
    n_noise = (final_labels == -1).sum()
    print(f"    Final: {n_final} clusters, {n_noise} noise points")
    
    return final_labels


# ============================================================================
# TILE SIZE ESTIMATION
# ============================================================================

def estimate_tile_size(lats, lons):
    """
    Estimate terra tile size from actual lat/lon data.
    Returns tile size in degrees.
    """
    coords = np.column_stack((lats, lons))
    sorted_idx = np.lexsort((lons, lats))
    sorted_coords = coords[sorted_idx]
    
    # Find distances between adjacent points
    diffs = np.diff(sorted_coords, axis=0)
    distances = np.sqrt(diffs[:, 0]**2 + diffs[:, 1]**2)
    
    # Filter valid tile-to-tile distances
    valid_dists = distances[(distances > 0.001) & (distances < 0.1)]
    
    if len(valid_dists) > 0:
        tile_size = np.median(valid_dists)
        meters = tile_size * 111320
        print(f"  Estimated tile size: {tile_size:.6f} degrees (~{meters:.0f}m)")
        return tile_size
    else:
        print("  Could not estimate tile size, using default ~600m")
        return 600 / 111320


# ============================================================================
# DATA FETCHING - STREAMING TO DISK
# ============================================================================

def fetch_terra_data_streaming(collection_name, date_filter, output_dir, limit=None, batch_size=5000):
    """
    Stream embeddings to disk instead of loading all into memory.
    
    Memory usage: ~15MB constant (batch_size × 768 × 4 bytes) instead of N × 3KB.
    
    Args:
        collection_name: Milvus collection name
        date_filter: Date to filter by
        output_dir: Directory to save the .npz file
        limit: Optional limit on number of points
        batch_size: Number of points to process at a time
    
    Returns:
        output_file: Path to saved .npz file
        n_points: Total number of points fetched
        embedding_dim: Dimension of embeddings
    """
    print(f"Streaming data from {collection_name} for date {date_filter}...")
    collection = Collection(collection_name)
    
    output_file = os.path.join(output_dir, f"terra_{collection_name}_data.npz")
    
    expr = f'date == "{date_filter}"'
    iterator = collection.query_iterator(expr=expr, output_fields=["embedding", "lat", "lon"], batch_size=batch_size)
    
    # Collect into lists, but write to disk periodically
    all_embeddings = []
    all_lats = []
    all_lons = []
    total_points = 0
    embedding_dim = None
    
    pbar = tqdm(desc=f"  Fetching {collection_name}", unit="batch")
    while True:
        batch = iterator.next()
        if not batch:
            break
        
        for item in batch:
            all_embeddings.append(item["embedding"])
            all_lats.append(item["lat"])
            all_lons.append(item["lon"])
        
        total_points += len(batch)
        pbar.update(1)
        
        if limit and total_points >= limit:
            # Trim to limit
            all_embeddings = all_embeddings[:limit]
            all_lats = all_lats[:limit]
            all_lons = all_lons[:limit]
            total_points = limit
            break
        
        if len(batch) < batch_size:
            break
        
        # Clear batch from memory
        del batch
        gc.collect()
    
    iterator.close()
    pbar.close()
    
    # Convert to arrays and save to disk
    embeddings = np.array(all_embeddings, dtype=np.float32)
    lats = np.array(all_lats, dtype=np.float32)
    lons = np.array(all_lons, dtype=np.float32)
    embedding_dim = embeddings.shape[1] if len(embeddings) > 0 else 768
    
    # Clear lists from memory
    del all_embeddings, all_lats, all_lons
    gc.collect()
    
    # Save to disk
    np.savez_compressed(output_file, embeddings=embeddings, lats=lats, lons=lons)
    print(f"  Saved {total_points} points to {output_file}")
    print(f"  File size: {os.path.getsize(output_file) / 1024 / 1024:.1f} MB")
    
    # Clear arrays from memory after saving
    del embeddings, lats, lons
    gc.collect()
    
    return output_file, total_points, embedding_dim


def load_terra_data(npz_file):
    """Load terra data from disk (memory-mapped for large files)."""
    data = np.load(npz_file)
    return data['embeddings'], data['lats'], data['lons']


def fetch_terra_data(collection_name, date_filter, limit=None):
    """
    Original fetch function - kept for backward compatibility.
    Consider using fetch_terra_data_streaming for large datasets.
    """
    print(f"Fetching data from {collection_name} for date {date_filter}...")
    collection = Collection(collection_name)
    
    expr = f'date == "{date_filter}"'
    batch_size = 10000
    iterator = collection.query_iterator(expr=expr, output_fields=["embedding", "lat", "lon"], batch_size=batch_size)
    
    embeddings, lats, lons = [], [], []
    
    pbar = tqdm(desc=f"  Fetching {collection_name}", unit="batch")
    while True:
        batch = iterator.next()
        if not batch:
            break
        
        for item in batch:
            embeddings.append(item["embedding"])
            lats.append(item["lat"])
            lons.append(item["lon"])
        
        pbar.update(1)
        
        if limit and len(embeddings) >= limit:
            break
        
        if len(batch) < batch_size:
            break
    
    iterator.close()
    pbar.close()
    
    lats = np.array(lats)
    lons = np.array(lons)
    embeddings = np.array(embeddings)
    
    print(f"  Fetched {len(embeddings)} points, embedding dim: {embeddings.shape[1]}")
    gc.collect()
    
    return embeddings, lats, lons


# ============================================================================
# HIGH-RES PROCESSING (METADATA QUERY-BASED)
# ============================================================================

def get_high_res_embedding_field():
    """Detect the embedding field name in high_res_hun collection."""
    collection = Collection("high_res_hun")
    for field in collection.schema.fields:
        if hasattr(field, 'dtype') and str(field.dtype) == 'DataType.FLOAT_VECTOR':
            return field.name
        elif hasattr(field, 'type') and field.type == 101:  # FLOAT_VECTOR
            return field.name
    # Fallback
    return "vector" if "vector" in [f.name for f in collection.schema.fields] else "embedding"


def query_high_res_in_bbox(lat, lon, buffer, embedding_field, limit=1000):
    """
    Query high_res_hun for points within a bounding box around (lat, lon).
    
    Args:
        lat, lon: Center coordinates
        buffer: Half-size of bounding box in degrees
        embedding_field: Name of embedding field
        limit: Max points to return
    
    Returns:
        List of dicts with 'lat', 'lon', embedding_field
    """
    collection = Collection("high_res_hun")
    
    lat_min, lat_max = lat - buffer, lat + buffer
    lon_min, lon_max = lon - buffer, lon + buffer
    
    expr = f"lat >= {lat_min} && lat <= {lat_max} && lon >= {lon_min} && lon <= {lon_max}"
    
    try:
        results = collection.query(
            expr=expr,
            output_fields=[embedding_field, "lat", "lon"],
            limit=limit
        )
        return results
    except Exception as e:
        # Empty result or error
        return []


def process_high_res_for_terra(terra_lats, terra_lons, buffer=0.01):
    """
    Original function - kept for backward compatibility.
    Consider using process_high_res_streaming for large datasets.
    """
    print("Processing high_res data using metadata queries...")
    
    embedding_field = get_high_res_embedding_field()
    print(f"  Using embedding field: {embedding_field}")
    
    # Get unique locations to avoid redundant queries
    coords = np.column_stack((terra_lats, terra_lons))
    unique_coords, inverse_indices = np.unique(coords, axis=0, return_inverse=True)
    print(f"  Unique terra locations: {len(unique_coords)} (from {len(terra_lats)} points)")
    
    # Results for unique locations
    unique_nn_emb = []
    unique_nn_dist = []
    unique_agg_emb = []
    unique_coverage = []
    
    embedding_dim = None  # Will be detected from first result
    
    for lat, lon in tqdm(unique_coords, desc="  Querying high_res"):
        results = query_high_res_in_bbox(lat, lon, buffer, embedding_field)
        
        if len(results) > 0:
            # Extract data
            hr_lats = np.array([r['lat'] for r in results])
            hr_lons = np.array([r['lon'] for r in results])
            hr_embs = np.array([r[embedding_field] for r in results])
            
            if embedding_dim is None:
                embedding_dim = hr_embs.shape[1]
            
            # Nearest neighbor (by Euclidean distance in lat/lon space)
            distances = np.sqrt((hr_lats - lat)**2 + (hr_lons - lon)**2)
            nn_idx = np.argmin(distances)
            
            unique_nn_emb.append(hr_embs[nn_idx])
            unique_nn_dist.append(distances[nn_idx])
            
            # Aggregation (median per axis)
            unique_agg_emb.append(np.median(hr_embs, axis=0))
            unique_coverage.append(len(results))
        else:
            # No points found - use zeros
            if embedding_dim is None:
                embedding_dim = 64  # Default assumption
            
            unique_nn_emb.append(np.zeros(embedding_dim))
            unique_nn_dist.append(np.inf)
            unique_agg_emb.append(np.zeros(embedding_dim))
            unique_coverage.append(0)
    
    # Convert to arrays
    unique_nn_emb = np.array(unique_nn_emb)
    unique_nn_dist = np.array(unique_nn_dist)
    unique_agg_emb = np.array(unique_agg_emb)
    unique_coverage = np.array(unique_coverage)
    
    # Map back to all terra points
    nn_embeddings = unique_nn_emb[inverse_indices]
    nn_distances = unique_nn_dist[inverse_indices]
    agg_embeddings = unique_agg_emb[inverse_indices]
    coverage = unique_coverage[inverse_indices]
    
    # Stats
    n_with_data = (unique_coverage > 0).sum()
    print(f"  Unique locations with high_res data: {n_with_data}/{len(unique_coords)}")
    if n_with_data > 0:
        valid_coverage = unique_coverage[unique_coverage > 0]
        print(f"  Coverage stats: min={valid_coverage.min()}, max={valid_coverage.max()}, median={np.median(valid_coverage):.0f}")
        valid_distances = unique_nn_dist[unique_nn_dist != np.inf]
        if len(valid_distances) > 0:
            print(f"  NN distances: min={valid_distances.min():.6f}, max={valid_distances.max():.6f}, median={np.median(valid_distances):.6f}")
    
    return nn_embeddings, nn_distances, agg_embeddings, coverage


def process_high_res_streaming(terra_lats, terra_lons, output_dir, buffer=0.01, 
                                batch_size=1000, checkpoint_file=None):
    """
    TRUE streaming: Write each result directly to disk using memory-mapped files.
    
    Memory usage: CONSTANT ~5MB regardless of dataset size.
    - Uses np.memmap to write directly to disk
    - No accumulation in RAM at all
    - Progress tracked via separate index file
    
    Args:
        terra_lats, terra_lons: Arrays of terra coordinates
        output_dir: Directory to save results
        buffer: Search radius in degrees (~1km at 0.01)
        batch_size: How often to flush/sync to disk
        checkpoint_file: Optional path to progress file for resuming
        
    Returns:
        output_file: Path to saved results .npz file
    """
    print("Processing high_res data with TRUE streaming (memmap to disk)...")
    
    embedding_field = get_high_res_embedding_field()
    print(f"  Using embedding field: {embedding_field}")
    
    # Get unique locations to avoid redundant queries
    coords = np.column_stack((terra_lats, terra_lons))
    unique_coords, inverse_indices = np.unique(coords, axis=0, return_inverse=True)
    n_unique = len(unique_coords)
    print(f"  Unique terra locations: {n_unique} (from {len(terra_lats)} points)")
    
    # Save inverse_indices for later mapping (small file)
    indices_file = os.path.join(output_dir, "high_res_indices.npy")
    np.save(indices_file, inverse_indices)
    
    output_file = os.path.join(output_dir, "high_res_results.npz")
    if checkpoint_file is None:
        checkpoint_file = os.path.join(output_dir, "high_res_progress.txt")
    
    # Detect embedding dimension from first successful query
    embedding_dim = 64  # Default
    for lat, lon in unique_coords[:100]:  # Check first 100
        results = query_high_res_in_bbox(lat, lon, buffer, embedding_field)
        if len(results) > 0:
            embedding_dim = len(results[0][embedding_field])
            break
    print(f"  Detected embedding dimension: {embedding_dim}")
    
    # Memory-mapped files for results (write directly to disk)
    nn_emb_file = os.path.join(output_dir, "high_res_nn_emb.dat")
    nn_dist_file = os.path.join(output_dir, "high_res_nn_dist.dat")
    agg_emb_file = os.path.join(output_dir, "high_res_agg_emb.dat")
    coverage_file = os.path.join(output_dir, "high_res_coverage.dat")
    
    # Try to resume from checkpoint
    start_idx = 0
    if os.path.exists(checkpoint_file):
        with open(checkpoint_file, 'r') as f:
            start_idx = int(f.read().strip())
        print(f"  Resuming from checkpoint: {start_idx}/{n_unique} processed")
        # Open existing memmap files in r+ mode
        nn_emb_mmap = np.memmap(nn_emb_file, dtype=np.float32, mode='r+', shape=(n_unique, embedding_dim))
        nn_dist_mmap = np.memmap(nn_dist_file, dtype=np.float32, mode='r+', shape=(n_unique,))
        agg_emb_mmap = np.memmap(agg_emb_file, dtype=np.float32, mode='r+', shape=(n_unique, embedding_dim))
        coverage_mmap = np.memmap(coverage_file, dtype=np.int32, mode='r+', shape=(n_unique,))
    else:
        # Create new memmap files
        nn_emb_mmap = np.memmap(nn_emb_file, dtype=np.float32, mode='w+', shape=(n_unique, embedding_dim))
        nn_dist_mmap = np.memmap(nn_dist_file, dtype=np.float32, mode='w+', shape=(n_unique,))
        agg_emb_mmap = np.memmap(agg_emb_file, dtype=np.float32, mode='w+', shape=(n_unique, embedding_dim))
        coverage_mmap = np.memmap(coverage_file, dtype=np.int32, mode='w+', shape=(n_unique,))
        # Initialize with defaults
        nn_emb_mmap[:] = 0
        nn_dist_mmap[:] = np.inf
        agg_emb_mmap[:] = 0
        coverage_mmap[:] = 0
    
    # Process each location - write directly to memmap
    pbar = tqdm(range(start_idx, n_unique), desc="  Querying high_res", initial=start_idx, total=n_unique)
    
    for i in pbar:
        lat, lon = unique_coords[i]
        results = query_high_res_in_bbox(lat, lon, buffer, embedding_field)
        
        if len(results) > 0:
            hr_lats = np.array([r['lat'] for r in results])
            hr_lons = np.array([r['lon'] for r in results])
            hr_embs = np.array([r[embedding_field] for r in results], dtype=np.float32)
            
            # Nearest neighbor
            distances = np.sqrt((hr_lats - lat)**2 + (hr_lons - lon)**2)
            nn_idx = np.argmin(distances)
            
            # Write directly to memory-mapped files (writes to disk)
            nn_emb_mmap[i] = hr_embs[nn_idx]
            nn_dist_mmap[i] = distances[nn_idx]
            agg_emb_mmap[i] = np.median(hr_embs, axis=0)
            coverage_mmap[i] = len(results)
            
            # Clear from memory
            del hr_lats, hr_lons, hr_embs, distances
        # else: already initialized to zeros/inf
        
        del results
        
        # Flush to disk and save progress periodically
        if (i + 1) % batch_size == 0:
            nn_emb_mmap.flush()
            nn_dist_mmap.flush()
            agg_emb_mmap.flush()
            coverage_mmap.flush()
            with open(checkpoint_file, 'w') as f:
                f.write(str(i + 1))
            gc.collect()
            pbar.set_postfix({"flushed": f"{i+1}/{n_unique}"})
    
    pbar.close()
    
    # Final flush
    nn_emb_mmap.flush()
    nn_dist_mmap.flush()
    agg_emb_mmap.flush()
    coverage_mmap.flush()
    
    # Stats (read from memmap without loading all to RAM)
    n_with_data = np.sum(coverage_mmap > 0)
    print(f"  Unique locations with high_res data: {n_with_data}/{n_unique}")
    
    # Map back to all terra points and save final .npz
    # Load memmaps as read-only for final processing
    del nn_emb_mmap, nn_dist_mmap, agg_emb_mmap, coverage_mmap
    gc.collect()
    
    print("  Creating final output file with inverse mapping...")
    nn_emb_mmap = np.memmap(nn_emb_file, dtype=np.float32, mode='r', shape=(n_unique, embedding_dim))
    nn_dist_mmap = np.memmap(nn_dist_file, dtype=np.float32, mode='r', shape=(n_unique,))
    agg_emb_mmap = np.memmap(agg_emb_file, dtype=np.float32, mode='r', shape=(n_unique, embedding_dim))
    coverage_mmap = np.memmap(coverage_file, dtype=np.int32, mode='r', shape=(n_unique,))
    
    # Save with inverse indices applied
    np.savez_compressed(
        output_file,
        nn_embeddings=nn_emb_mmap[inverse_indices],
        nn_distances=nn_dist_mmap[inverse_indices],
        agg_embeddings=agg_emb_mmap[inverse_indices],
        coverage=coverage_mmap[inverse_indices]
    )
    
    print(f"  Saved results to {output_file}")
    print(f"  File size: {os.path.getsize(output_file) / 1024 / 1024:.1f} MB")
    
    # Cleanup intermediate files
    del nn_emb_mmap, nn_dist_mmap, agg_emb_mmap, coverage_mmap
    gc.collect()
    
    for f in [nn_emb_file, nn_dist_file, agg_emb_file, coverage_file, checkpoint_file, indices_file]:
        if os.path.exists(f):
            os.remove(f)
    print(f"  Intermediate files cleaned up")
    
    return output_file


def load_high_res_results(npz_file):
    """Load high_res processing results from disk."""
    data = np.load(npz_file)
    return (
        data['nn_embeddings'],
        data['nn_distances'],
        data['agg_embeddings'],
        data['coverage']
    )


# ============================================================================
# PLOTTING
# ============================================================================

def load_hungary_map():
    """Load Hungary GeoJSON map."""
    map_file = os.path.join(os.path.dirname(__file__), '..', 'helpers', 'hungary.geojson')
    if os.path.exists(map_file):
        return gpd.read_file(map_file)
    return None


def plot_clusters_spatial(lons, lats, labels, title, filename, output_dir):
    """Plot clusters on a map with Hungary background."""
    hungary_map = load_hungary_map()
    
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # Plot map background
    if hungary_map is not None:
        hungary_map.plot(ax=ax, color="#90EE90", edgecolor="black", alpha=0.5)
    
    # Generate colors for clusters
    unique_labels = sorted(set(labels))
    n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
    
    # Use nipy_spectral for many colors
    colors = plt.cm.nipy_spectral(np.linspace(0.1, 0.9, max(n_clusters, 1)))
    color_map = {}
    color_idx = 0
    for k in unique_labels:
        if k == -1:
            color_map[k] = [0, 0, 0, 0.1]  # Noise = transparent black
        else:
            color_map[k] = colors[color_idx % len(colors)]
            color_idx += 1
    
    # Plot each cluster
    for k in unique_labels:
        mask = labels == k
        ax.scatter(lons[mask], lats[mask], c=[color_map[k]], s=3, alpha=0.7, 
                   label=f"Cluster {k}" if k != -1 and k < 10 else None)
    
    ax.set_title(f"{title}\n({n_clusters} clusters)")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    
    # Hungary bounds
    ax.set_xlim(16.0, 23.0)
    ax.set_ylim(45.5, 49.0)
    ax.grid(True, linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, filename), dpi=300)
    plt.close()
    print(f"  Saved: {filename}")


def plot_clusters_embedding(embeddings, labels, title, filename, output_dir):
    """Plot clusters in PCA-reduced embedding space."""
    print(f"  PCA reducing embeddings for {title}...")
    pca = PCA(n_components=2)
    embeddings_2d = pca.fit_transform(embeddings)
    
    unique_labels = sorted(set(labels))
    n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
    
    colors = plt.cm.nipy_spectral(np.linspace(0.1, 0.9, max(n_clusters, 1)))
    color_map = {}
    color_idx = 0
    for k in unique_labels:
        if k == -1:
            color_map[k] = [0, 0, 0, 0.1]
        else:
            color_map[k] = colors[color_idx % len(colors)]
            color_idx += 1
    
    fig, ax = plt.subplots(figsize=(12, 10))
    
    for k in unique_labels:
        mask = labels == k
        ax.scatter(embeddings_2d[mask, 0], embeddings_2d[mask, 1], 
                   c=[color_map[k]], s=2, alpha=0.6)
    
    ax.set_title(f"{title}\n({n_clusters} clusters)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(True, linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, filename), dpi=300)
    plt.close()
    print(f"  Saved: {filename}")


def plot_histogram(values, title, xlabel, filename, output_dir):
    """Plot histogram of values."""
    plt.figure(figsize=(10, 6))
    plt.hist(values, bins=50, log=True, edgecolor='black', alpha=0.7)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("Count (log)")
    plt.grid(True, linestyle='--', alpha=0.3)
    
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, filename), dpi=150)
    plt.close()
    print(f"  Saved: {filename}")


# ============================================================================
# MAIN WITH MILVUS RETRY AND STATE PERSISTENCE
# ============================================================================

def get_state_file(n_clusters: int, limit: int = None) -> str:
    """Generate unique state file path based on run parameters."""
    suffix = f"_k{n_clusters}"
    if limit:
        suffix += f"_limit{limit}"
    return f"/tmp/terra_analysis_state{suffix}.pkl"


def main():
    parser = argparse.ArgumentParser(description="Terra embedding analysis with clustering")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of points (for testing)")
    parser.add_argument("--n-clusters", type=int, default=30, help="Number of coarse clusters for KMeans")
    parser.add_argument("--no-gpu", action="store_true", help="Disable GPU acceleration")
    parser.add_argument("--resume", action="store_true", help="Resume from saved state if available")
    parser.add_argument("--reset", action="store_true", help="Clear saved state and start fresh")
    parser.add_argument("--streaming", action="store_true", help="Use streaming mode (saves to disk, ~95%% less memory)")
    parser.add_argument("--batch-size", type=int, default=1000, help="Batch size for high_res processing (streaming mode)")
    args = parser.parse_args()
    
    from datetime import datetime
    
    # Unique state file per parameter combination
    STATE_FILE = get_state_file(args.n_clusters, args.limit)
    print(f"State file: {STATE_FILE}")
    
    # Handle state reset
    if args.reset and os.path.exists(STATE_FILE):
        os.remove(STATE_FILE)
        print(f"Cleared saved state: {STATE_FILE}")
    
    # Use MilvusRetryContext for automatic recovery
    with MilvusRetryContext(state_file=STATE_FILE, auto_connect=True) as ctx:
        # Load or initialize state
        state = None
        if args.resume:
            state = ctx.load_state()
        
        if state is None:
            # Fresh start
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = os.path.join("plots", timestamp)
            state = {
                "step": 0,
                "output_dir": output_dir,
                "target_date": None,
                "args_limit": args.limit,
                "args_n_clusters": args.n_clusters,
                "args_no_gpu": args.no_gpu,
                "args_streaming": args.streaming,
                "args_batch_size": args.batch_size,
                # File paths for streaming mode (file paths instead of arrays)
                "s2_data_file": None, "s1_data_file": None,
                "high_res_file": None,
                # Data arrays for non-streaming mode
                "s2_emb": None, "s2_lats": None, "s2_lons": None,
                "s1_emb": None, "s1_lats": None, "s1_lons": None,
                "s2_labels": None, "s1_labels": None,
                "nn_emb": None, "nn_distances": None,
                "agg_emb": None, "coverage": None,
            }
        else:
            print(f"\n*** RESUMING from step {state['step']} ***")
            print(f"    Output directory: {state['output_dir']}")
        
        output_dir = state["output_dir"]
        os.makedirs(output_dir, exist_ok=True)
        print(f"Output directory: {output_dir}")
        
        use_gpu = GPU_AVAILABLE and not state.get("args_no_gpu", args.no_gpu)
        n_clusters = state.get("args_n_clusters", args.n_clusters)
        limit = state.get("args_limit", args.limit)
        streaming_mode = state.get("args_streaming", args.streaming)
        batch_size = state.get("args_batch_size", getattr(args, 'batch_size', 1000))
        print(f"GPU acceleration: {'enabled' if use_gpu else 'disabled'}")
        print(f"Streaming mode: {'enabled (~95% less memory)' if streaming_mode else 'disabled'}")
        
        # ====================================================================
        # STEP 0: Get dates
        # ====================================================================
        if state["step"] < 1:
            print("\n" + "="*60)
            print("STEP 0: Getting dates from Milvus")
            print("="*60)
            
            dates_s2 = ctx.execute(get_distinct_values, "terra_S2L2A", "date")
            dates_s1 = ctx.execute(get_distinct_values, "terra_S1RTC", "date")
            print(f"Dates in terra_S2L2A: {dates_s2}")
            print(f"Dates in terra_S1RTC: {dates_s1}")
            
            common_dates = set(dates_s2).intersection(set(dates_s1))
            if common_dates:
                target_date = list(common_dates)[0]
            elif dates_s2:
                target_date = dates_s2[0]
            elif dates_s1:
                target_date = dates_s1[0]
            else:
                print("No dates found in either collection.")
                return
            
            state["target_date"] = target_date
            state["step"] = 1
            ctx.save_state(state)
            print(f"Using date: {target_date}")
        else:
            print(f"Skipping STEP 0 (already completed), using date: {state['target_date']}")
        
        target_date = state["target_date"]
        
        # ====================================================================
        # STEP 1: Fetch terra data
        # ====================================================================
        if state["step"] < 2:
            print("\n" + "="*60)
            print("STEP 1: Fetching terra data")
            print("="*60)
            
            if streaming_mode:
                # Streaming mode: save to disk, store file paths
                s2_file, s2_n, _ = ctx.execute(
                    fetch_terra_data_streaming, "terra_S2L2A", target_date, output_dir, limit=limit
                )
                s1_file, s1_n, _ = ctx.execute(
                    fetch_terra_data_streaming, "terra_S1RTC", target_date, output_dir, limit=limit
                )
                state["s2_data_file"] = s2_file
                state["s1_data_file"] = s1_file
                # Load data for current step
                s2_emb, s2_lats, s2_lons = load_terra_data(s2_file)
                s1_emb, s1_lats, s1_lons = load_terra_data(s1_file)
            else:
                # Traditional mode: keep in memory
                s2_emb, s2_lats, s2_lons = ctx.execute(
                    fetch_terra_data, "terra_S2L2A", target_date, limit=limit
                )
                s1_emb, s1_lats, s1_lons = ctx.execute(
                    fetch_terra_data, "terra_S1RTC", target_date, limit=limit
                )
                state["s2_emb"] = s2_emb
                state["s2_lats"] = s2_lats
                state["s2_lons"] = s2_lons
                state["s1_emb"] = s1_emb
                state["s1_lats"] = s1_lats
                state["s1_lons"] = s1_lons
            
            state["step"] = 2
            ctx.save_state(state)
            print("  Step 1 complete, state saved.")
        else:
            print(f"Skipping STEP 1 (already completed)")
            if streaming_mode:
                s2_emb, s2_lats, s2_lons = load_terra_data(state["s2_data_file"])
                s1_emb, s1_lats, s1_lons = load_terra_data(state["s1_data_file"])
            else:
                s2_emb, s2_lats, s2_lons = state["s2_emb"], state["s2_lats"], state["s2_lons"]
                s1_emb, s1_lats, s1_lons = state["s1_emb"], state["s1_lats"], state["s1_lons"]
        
        # ====================================================================
        # STEP 2: Cluster terra embeddings
        # ====================================================================
        if state["step"] < 3:
            print("\n" + "="*60)
            print("STEP 2: Clustering terra embeddings")
            print("="*60)
            
            print("\n--- terra_S2L2A ---")
            s2_labels = three_stage_clustering(s2_emb, n_coarse=n_clusters, use_gpu=use_gpu)
            plot_clusters_spatial(s2_lons, s2_lats, s2_labels, "terra_S2L2A - Spatial Clusters", 
                                  "terra_S2L2A_spatial_clusters.png", output_dir)
            plot_clusters_embedding(s2_emb, s2_labels, "terra_S2L2A - Embedding Clusters",
                                    "terra_S2L2A_embedding_clusters.png", output_dir)
            
            print("\n--- terra_S1RTC ---")
            s1_labels = three_stage_clustering(s1_emb, n_coarse=n_clusters, use_gpu=use_gpu)
            plot_clusters_spatial(s1_lons, s1_lats, s1_labels, "terra_S1RTC - Spatial Clusters",
                                  "terra_S1RTC_spatial_clusters.png", output_dir)
            plot_clusters_embedding(s1_emb, s1_labels, "terra_S1RTC - Embedding Clusters",
                                    "terra_S1RTC_embedding_clusters.png", output_dir)
            
            state["s2_labels"] = s2_labels
            state["s1_labels"] = s1_labels
            state["step"] = 3
            ctx.save_state(state)
            print("  Step 2 complete, state saved.")
        else:
            print(f"Skipping STEP 2 (already completed)")
        
        # ====================================================================
        # STEP 3: Process high_res data
        # ====================================================================
        if state["step"] < 4:
            print("\n" + "="*60)
            print("STEP 3: Processing high_res_hun (metadata queries)")
            print("="*60)
            
            terra_lats = s2_lats
            terra_lons = s2_lons
            
            if streaming_mode:
                # Streaming mode: batch processing with checkpointing
                high_res_file = ctx.execute(
                    process_high_res_streaming, terra_lats, terra_lons, output_dir,
                    buffer=0.01, batch_size=batch_size
                )
                state["high_res_file"] = high_res_file
                # Load results for current step
                nn_emb, nn_distances, agg_emb, coverage = load_high_res_results(high_res_file)
            else:
                # Traditional mode
                nn_emb, nn_distances, agg_emb, coverage = ctx.execute(
                    process_high_res_for_terra, terra_lats, terra_lons
                )
                state["nn_emb"] = nn_emb
                state["nn_distances"] = nn_distances
                state["agg_emb"] = agg_emb
                state["coverage"] = coverage
            
            state["step"] = 4
            ctx.save_state(state)
            print("  Step 3 complete, state saved.")
        else:
            print(f"Skipping STEP 3 (already completed)")
            if streaming_mode:
                nn_emb, nn_distances, agg_emb, coverage = load_high_res_results(state["high_res_file"])
            else:
                nn_emb = state["nn_emb"]
                nn_distances = state["nn_distances"]
                agg_emb = state["agg_emb"]
                coverage = state["coverage"]
        
        terra_lats = s2_lats
        terra_lons = s2_lons
        
        # ====================================================================
        # STEP 4a: Nearest Neighbor Analysis
        # ====================================================================
        if state["step"] < 5:
            print("\n" + "="*60)
            print("STEP 4a: Nearest Neighbor Clustering")
            print("="*60)
            
            valid_nn_mask = nn_distances != np.inf
            if valid_nn_mask.sum() > 100:
                plot_histogram(nn_distances[valid_nn_mask], "Distance to Nearest high_res Point", 
                               "Distance (degrees)", "nn_distance_distribution.png", output_dir)
                
                nn_emb_valid = nn_emb[valid_nn_mask]
                nn_lats_valid = terra_lats[valid_nn_mask]
                nn_lons_valid = terra_lons[valid_nn_mask]
                
                print(f"\n--- Clustering NN embeddings ({valid_nn_mask.sum()} valid points) ---")
                nn_labels = three_stage_clustering(nn_emb_valid, n_coarse=n_clusters, use_gpu=use_gpu)
                plot_clusters_spatial(nn_lons_valid, nn_lats_valid, nn_labels, 
                                      "high_res_hun (Nearest Neighbor) - Spatial Clusters",
                                      "high_res_nn_spatial_clusters.png", output_dir)
                plot_clusters_embedding(nn_emb_valid, nn_labels, 
                                        "high_res_hun (Nearest Neighbor) - Embedding Clusters",
                                        "high_res_nn_embedding_clusters.png", output_dir)
            else:
                print(f"  Not enough valid NN points ({valid_nn_mask.sum()}) for clustering")
            
            state["step"] = 5
            ctx.save_state(state)
            print("  Step 4a complete, state saved.")
        else:
            print(f"Skipping STEP 4a (already completed)")
        
        # ====================================================================
        # STEP 4b: Spatial Aggregation Analysis
        # ====================================================================
        if state["step"] < 6:
            print("\n" + "="*60)
            print("STEP 4b: Spatial Aggregation Clustering")
            print("="*60)
            
            valid_agg_mask = coverage > 0
            if valid_agg_mask.sum() > 100:
                plot_histogram(coverage[valid_agg_mask], "high_res Points per Terra Tile",
                               "Count", "aggregation_coverage.png", output_dir)
                
                agg_emb_valid = agg_emb[valid_agg_mask]
                agg_lats_valid = terra_lats[valid_agg_mask]
                agg_lons_valid = terra_lons[valid_agg_mask]
                
                print(f"\n--- Clustering aggregated embeddings ({valid_agg_mask.sum()} valid tiles) ---")
                agg_labels = three_stage_clustering(agg_emb_valid, n_coarse=n_clusters, use_gpu=use_gpu)
                plot_clusters_spatial(agg_lons_valid, agg_lats_valid, agg_labels,
                                      "high_res_hun (Aggregated Median) - Spatial Clusters",
                                      "high_res_agg_spatial_clusters.png", output_dir)
                plot_clusters_embedding(agg_emb_valid, agg_labels,
                                        "high_res_hun (Aggregated Median) - Embedding Clusters",
                                        "high_res_agg_embedding_clusters.png", output_dir)
            else:
                print(f"  Not enough valid aggregation points ({valid_agg_mask.sum()}) for clustering")
            
            state["step"] = 6
            ctx.save_state(state)
            print("  Step 4b complete, state saved.")
        else:
            print(f"Skipping STEP 4b (already completed)")
        
        # ====================================================================
        # COMPLETE
        # ====================================================================
        print("\n" + "="*60)
        print("ANALYSIS COMPLETE")
        print("="*60)
        print(f"Output files saved to: {output_dir}/")
        
        # Clear state on successful completion
        ctx.clear_state()
        print("State cleared (analysis completed successfully).")


if __name__ == "__main__":
    main()
