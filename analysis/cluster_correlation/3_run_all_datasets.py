"""
3_run_all_datasets.py - Orchestrate clustering and KDE for all 4 datasets.

This script runs scripts 1 and 2 for all datasets:
- s2l2a: Sentinel-2 L2A embeddings
- s1rtc: Sentinel-1 RTC embeddings
- nn: Nearest neighbor high_res embeddings
- agg: Aggregated high_res embeddings

Usage:
    uv run python analysis/cluster_correlation/3_run_all_datasets.py
    uv run python analysis/cluster_correlation/3_run_all_datasets.py --high-res-file path/to/high_res_results.npz
"""

import os
import sys
import subprocess
import argparse
from datetime import datetime

# Script directory
SCRIPT_DIR = os.path.dirname(__file__)


def run_script(script_name, args_list):
    """Run a Python script with arguments."""
    cmd = ["uv", "run", "python", os.path.join(SCRIPT_DIR, script_name)] + args_list
    print(f"\n{'='*60}")
    print(f"Running: {' '.join(cmd)}")
    print('='*60)
    
    result = subprocess.run(cmd, cwd=os.path.join(SCRIPT_DIR, '..', '..'))
    
    if result.returncode != 0:
        print(f"ERROR: {script_name} failed with return code {result.returncode}")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Run clustering and KDE for all datasets")
    parser.add_argument("--n-clusters", type=int, default=30, help="Number of clusters")
    parser.add_argument("--date", type=str, default=None, help="Date filter for Milvus (e.g., '2024-06')")
    parser.add_argument("--high-res-file", type=str, default=None, 
                        help="Path to high_res_results.npz for nn/agg datasets")
    parser.add_argument("--terra-dir", type=str, default=None,
                        help="Directory with terra .npz files (for s2l2a/s1rtc from streaming)")
    parser.add_argument("--limit", type=int, default=None, help="Limit points per dataset (for testing)")
    parser.add_argument("--skip-milvus", action="store_true", help="Skip Milvus datasets (s2l2a, s1rtc)")
    args = parser.parse_args()
    
    start_time = datetime.now()
    print(f"Starting at {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    results = {}
    
    # Define datasets and their configurations
    datasets = []
    
    if not args.skip_milvus:
        # Terra datasets from Milvus
        datasets.extend([
            {'name': 's2l2a', 'args': ['--dataset', 's2l2a']},
            {'name': 's1rtc', 'args': ['--dataset', 's1rtc']},
        ])
    
    # High-res datasets from npz
    if args.high_res_file:
        # For nn, we need to extract nn_embeddings
        datasets.extend([
            {'name': 'nn', 'args': ['--dataset', 'nn', '--input-file', args.high_res_file]},
            {'name': 'agg', 'args': ['--dataset', 'agg', '--input-file', args.high_res_file]},
        ])
    
    if not datasets:
        print("No datasets to process. Provide --high-res-file for nn/agg datasets.")
        print("Use --skip-milvus=False to include s2l2a and s1rtc from Milvus.")
        return
    
    # Common arguments
    common_args = ['--n-clusters', str(args.n_clusters)]
    if args.date:
        common_args += ['--date', args.date]
    if args.limit:
        common_args += ['--limit', str(args.limit)]
    
    # Step 1: Run clustering for each dataset
    print("\n" + "="*60)
    print("STEP 1: Clustering all datasets")
    print("="*60)
    
    for ds in datasets:
        full_args = ds['args'] + common_args
        success = run_script("1_cluster_and_filter.py", full_args)
        results[f"{ds['name']}_cluster"] = success
        
        if not success:
            print(f"Stopping due to failure in {ds['name']} clustering")
            break
    
    # Step 2: Compute KDEs for each dataset
    print("\n" + "="*60)
    print("STEP 2: Computing KDEs for all datasets")
    print("="*60)
    
    for ds in datasets:
        if results.get(f"{ds['name']}_cluster", False):
            success = run_script("2_compute_kde.py", ['--dataset', ds['name']])
            results[f"{ds['name']}_kde"] = success
    
    # Summary
    end_time = datetime.now()
    duration = end_time - start_time
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Duration: {duration}")
    print("\nResults:")
    for key, success in results.items():
        status = "✓" if success else "✗"
        print(f"  {status} {key}")
    
    # Check output files
    print("\nOutput files:")
    cluster_dir = os.path.join(SCRIPT_DIR, 'cluster_data')
    kde_dir = os.path.join(SCRIPT_DIR, 'kde_data')
    
    for ds in datasets:
        cluster_file = os.path.join(cluster_dir, f"{ds['name']}_clusters.npz")
        kde_file = os.path.join(kde_dir, f"{ds['name']}_kde.pkl")
        
        print(f"  {ds['name']}:")
        print(f"    Clusters: {'✓' if os.path.exists(cluster_file) else '✗'} {cluster_file}")
        print(f"    KDE:      {'✓' if os.path.exists(kde_file) else '✗'} {kde_file}")
    
    print("\nNext step: Run 4_calculate_correlation.py")


if __name__ == "__main__":
    main()
