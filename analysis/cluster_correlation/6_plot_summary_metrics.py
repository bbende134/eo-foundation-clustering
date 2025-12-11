"""
6_plot_summary_metrics.py - Plot correlation trends across cluster sizes.

This script:
1. Aggregates correlation data from all k-value directories.
2. Computes "Symmetric Best-Match Correlation" for specific dataset pairs.
3. Plots trends using scienceplots with LaTeX formatting.
"""

import os
import sys
import argparse
import pickle
import numpy as np
import matplotlib.pyplot as plt
import scienceplots
import glob
from natsort import natsorted

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

# Use scienceplots (no-latex as fallback due to missing dvipng)
plt.style.use(['science', 'no-latex'])

# Define comparison pairs of interest
INTEREST_PAIRS = [
    ('s2l2a', 'nn'),
    ('s2l2a', 'agg'),
    ('s1rtc', 'nn'),
    ('s1rtc', 'agg')
]

def calculate_symmetric_best_match(corr_matrix):
    """
    Compute symmetric best-match correlation.
    
    1. For each row (cluster in param 1), find max correlation with any cluster in param 2.
    2. For each col (cluster in param 2), find max correlation with any cluster in param 1.
    3. Return average of these two means.
    """
    row_max = np.max(corr_matrix, axis=1)  # Best match for each row
    col_max = np.max(corr_matrix, axis=0)  # Best match for each col
    
    return (np.mean(row_max) + np.mean(col_max)) / 2.0

def main():
    parser = argparse.ArgumentParser(description="Plot correlation summary metrics")
    parser.add_argument("--root-dir", type=str, default="analysis/cluster_correlation",
                        help="Root directory containing k* subdirectories")
    args = parser.parse_args()
    
    # 1. Find all k* directories
    root_dir = args.root_dir
    k_dirs = glob.glob(os.path.join(root_dir, "k*"))
    k_dirs = natsorted(k_dirs)  # Sort numerically (k10, k20, ..., k10000)
    
    results = []
    
    print(f"Found {len(k_dirs)} directories to process")
    
    for k_dir in k_dirs:
        # Extract K value from dirname
        dirname = os.path.basename(k_dir)
        try:
            k_val = int(dirname.replace('k', ''))
        except ValueError:
            print(f"Skipping {dirname} - not a k-directory")
            continue
            
        pkl_path = os.path.join(k_dir, "correlation", "correlation_data.pkl")
        if not os.path.exists(pkl_path):
            print(f"Skipping k={k_val} - correlation data not found")
            continue
            
        try:
            with open(pkl_path, 'rb') as f:
                data = pickle.load(f)
                
            cross_corr = data['cross_corr']
            
            # Store metrics for this K
            metrics = {'k': k_val}
            
            for ds1, ds2 in INTEREST_PAIRS:
                # Try both orders since the key tuple order matters
                key = (ds1, ds2)
                matrix = None
                
                # Check for (ds1, ds2)
                # Note: pickle usually stores keys as tuples, but verify structure
                # In script 4 we saved: cross_corr={str(k): v ...} in npz, 
                # but in pickle we saved: 'cross_corr': cross_corr dict with tuple keys
                
                if key in cross_corr:
                    matrix = cross_corr[key]
                elif (ds2, ds1) in cross_corr:
                    matrix = cross_corr[(ds2, ds1)].T # Transpose if reversed
                
                if matrix is not None:
                    score = calculate_symmetric_best_match(matrix)
                    metrics[f"{ds1}-{ds2}"] = score
                else:
                    print(f"  Warning: Pair {ds1}-{ds2} not found in k={k_val}")
            
            results.append(metrics)
            print(f" processed k={k_val}")
            
        except Exception as e:
            print(f"Error processing {k_dir}: {e}")
    
    if not results:
        print("No results collected!")
        return
        
    # Sort results by K
    results.sort(key=lambda x: x['k'])
    
    # 2. Plotting
    k_values = [r['k'] for r in results]
    
    # Create output directory
    out_dir = os.path.join(root_dir, "summary_plots")
    os.makedirs(out_dir, exist_ok=True)
    
    # Plot 1: Main Summary Plot
    plt.figure(figsize=(4, 3)) # Science plots standard size
    
    # Use distinct colors from science style
    
    for ds1, ds2 in INTEREST_PAIRS:
        key = f"{ds1}-{ds2}"
        label = f"{ds1.upper()} vs {ds2.upper()}"
        y_values = [r.get(key, np.nan) for r in results]
        
        plt.plot(k_values, y_values, marker='o', markersize=3, label=label)
    
    plt.xscale('log')
    plt.xlabel('Number of Clusters ($K$)')
    plt.ylabel('Symmetric Best-Match Correlation')
    plt.title('Correlation vs Cluster Granularity')
    plt.grid(True, which='major', linestyle='-', alpha=0.5)
    plt.grid(True, which='minor', linestyle=':', alpha=0.2)
    plt.legend(loc='best', fontsize=7)
    
    # Save output
    out_path = os.path.join(out_dir, "correlation_summary_log.pdf")
    plt.savefig(out_path)
    # Also save png for quick viewing
    plt.savefig(out_path.replace('.pdf', '.png'), dpi=300)
    
    print(f"\nSaved plots to:\n  {out_path}\n  {out_path.replace('.pdf', '.png')}")

if __name__ == "__main__":
    main()
