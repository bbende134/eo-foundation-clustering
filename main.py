from pymilvus import connections, Collection, DataType

import argparse

# Parse command line arguments
parser = argparse.ArgumentParser(description="Cluster high-resolution embeddings from Milvus.")
parser.add_argument("--collection", type=str, default="high_res_hun", help="Name of the Milvus collection to use.")
parser.add_argument("--algorithm", type=str, default="minibatch_kmeans", choices=["minibatch_kmeans", "birch"], help="Clustering algorithm to use.")
parser.add_argument("--plot-name", type=str, default="clustering_map.png", help="Filename for the output plot.")
parser.add_argument("--n-clusters", type=int, default=5, help="Number of clusters (k) for KMeans or the final number of clusters for Birch.")
parser.add_argument("--pca-components", type=int, default=0, help="Number of PCA components to reduce to. 0 to disable.")
parser.add_argument("--birch-threshold", type=float, default=0.5, help="Threshold for BIRCH clustering radius.")

args = parser.parse_args()

COLLECTION_NAME = args.collection
ALGORITHM = args.algorithm
PLOT_NAME = args.plot_name
N_CLUSTERS = args.n_clusters
PCA_COMPONENTS = args.pca_components
BIRCH_THRESHOLD = args.birch_threshold

connections.connect("default", host="localhost", port="19530")
# ... (rest of connection logic) ...

collection = Collection(COLLECTION_NAME)
print(f"Collection name: {collection.name}")
print(f"Number of entities in the collection: {collection.num_entities}")
print(f"Collection schema: {collection.schema}")

# --- Dynamic Embedding Field Detection ---
embedding_field_name = None

for field in collection.schema.fields:
    # Try multiple ways to get the type (robust against different PyMilvus versions)
    f_type = getattr(field, 'dtype', None)
    if f_type is None:
        f_type = getattr(field, 'type', None)
    
    # If still None, try dict access
    if f_type is None:
        try:
            f_dict = field.to_dict()
            f_type = f_dict.get('type')
        except AttributeError:
            pass

    # Check against Enum or integer value 101 (FloatVector)
    if f_type == DataType.FLOAT_VECTOR or f_type == 101:
        embedding_field_name = field.name
        break

if not embedding_field_name:
    print("\nFull schema dump for debugging:")
    print(collection.schema)
    raise ValueError("Could not find any field of type FLOAT_VECTOR (101) in the collection schema.")

print(f"Detected embedding field name: {embedding_field_name}")

# Clustering of the embeddings
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.cluster import MiniBatchKMeans, Birch
from sklearn.decomposition import PCA
from tqdm import tqdm
import random

# Clustering parameters
BATCH_SIZE = 15000
SAMPLE_PROBABILITY = 0.004 

# Initialize PCA if requested
pca_model = None
pca_fitted = False
PCA_WARMUP_SIZE = 45000 # Collect ~3 batches before fitting PCA
pca_buffer = []

if PCA_COMPONENTS > 0:
    print(f"PCA enabled: reducing dimensions to {PCA_COMPONENTS}")
    pca_model = PCA(n_components=PCA_COMPONENTS)

# Initialize Model
model = None
if ALGORITHM == "minibatch_kmeans":
    print(f"Initializing MiniBatchKMeans (k={N_CLUSTERS})...")
    model = MiniBatchKMeans(n_clusters=N_CLUSTERS, random_state=42, batch_size=BATCH_SIZE)
elif ALGORITHM == "birch":
    print(f"Initializing BIRCH (branching_factor=100, threshold={BIRCH_THRESHOLD}, n_clusters={N_CLUSTERS})...")
    # n_clusters=N_CLUSTERS means the final global clustering step will reduce the tree to N_CLUSTERS
    model = Birch(n_clusters=N_CLUSTERS, threshold=BIRCH_THRESHOLD, branching_factor=100)

# Fetch data using iterator
iterator = collection.query_iterator(batch_size=BATCH_SIZE, expr="id >= 0", output_fields=[embedding_field_name, "lat", "lon"])

# Storage for visualization sample ONLY
sample_vectors = []
sample_lats = []
sample_lons = []

print(f"\nStarting incremental clustering ({ALGORITHM}) and data sampling...")
if PCA_COMPONENTS > 0:
    print(f"Note: Using first {PCA_WARMUP_SIZE} samples to fit PCA before clustering starts.")

with tqdm(total=collection.num_entities, unit="entities", desc="Processing") as pbar:
    while True:
        try:
            batch = iterator.next()
            if not batch:
                break
            
            # Extract vectors
            batch_vectors = [r[embedding_field_name] for r in batch]
            
            # --- PCA Logic ---
            if PCA_COMPONENTS > 0:
                if not pca_fitted:
                    # Collect data for PCA
                    pca_buffer.extend(batch_vectors)
                    pbar.set_description(f"Buffering for PCA ({len(pca_buffer)}/{PCA_WARMUP_SIZE})")
                    
                    if len(pca_buffer) >= PCA_WARMUP_SIZE:
                        # Fit PCA
                        print(f"\nFitting PCA on {len(pca_buffer)} samples...")
                        pca_model.fit(pca_buffer)
                        pca_fitted = True
                        
                        # Now process the buffered data through clustering model
                        transformed_buffer = pca_model.transform(pca_buffer)
                        model.partial_fit(transformed_buffer)
                        
                        # Sample from buffer for visualization
                        # We need corresponding lat/lon which we didn't buffer efficiently (oops).
                        # Simplification: We skip sampling from the warmup buffer for simplicity,
                        # OR we assume the stream is long enough that missing the first 2% is fine.
                        # Let's just proceed. The sample_vectors list will just miss the first few batches.
                        # Actually, better to just drop the buffer to save memory and start sampling now.
                        pca_buffer = [] # Clear memory
                        pbar.set_description("Processing")
                    
                    pbar.update(len(batch))
                    continue # Skip normal processing until PCA is ready
                
                # PCA is fitted, transform current batch
                batch_vectors = pca_model.transform(batch_vectors)

            # 1. Train the model incrementally
            model.partial_fit(batch_vectors)
            
            # 2. Sample for visualization (Probabilistic)
            # Important: sample_vectors must contain the vectors used for prediction later.
            # If we used PCA, the sample must be PCA-transformed vectors!
            for i, r in enumerate(batch):
                if random.random() < SAMPLE_PROBABILITY:
                    # If PCA enabled, batch_vectors[i] is already transformed
                    # If PCA disabled, batch_vectors[i] is raw
                    # Note: batch_vectors is a list (raw) or numpy array (transformed)
                    vec = batch_vectors[i]
                    sample_vectors.append(vec)
                    sample_lats.append(r["lat"])
                    sample_lons.append(r["lon"])
            
            pbar.update(len(batch))
        except StopIteration:
            break

print(f"\nClustering complete. Sampled {len(sample_vectors)} points for visualization.")

# Convert sample to arrays
X_sample = np.array(sample_vectors)
lat_arr = np.array(sample_lats)
lon_arr = np.array(sample_lons)

# Predict labels for the visualization sample
print("Predicting clusters for visualization sample...")
labels = model.predict(X_sample)

# Load Map
map_file = "helpers/hungary.geojson"
hungary_map = None
if os.path.exists(map_file):
    try:
        hungary_map = gpd.read_file(map_file)
    except Exception as e:
        print(f"Warning: Error loading map file: {e}")
else:
    print(f"Warning: Map file {map_file} not found. Plotting without map overlay.")

def plot_on_map(lons, lats, labels, title, filename):
    plt.figure(figsize=(12, 8))
    ax = plt.gca()
    
    # Plot Hungary background
    if hungary_map is not None:
        hungary_map.plot(ax=ax, color="#90EE90", edgecolor="black", alpha=0.5)

    # Scatter plot of clusters
    scatter = plt.scatter(lons, lats, c=labels, cmap='viridis', s=2, alpha=0.6)
    
    plt.title(title)
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.colorbar(scatter, label="Cluster Label")
    
    # Set limits based on data or map
    if hungary_map is not None:
        minx, miny, maxx, maxy = hungary_map.total_bounds
        margin = 0.1
        plt.xlim(minx - margin, maxx + margin)
        plt.ylim(miny - margin, maxy + margin)
    
    # Ensure plot directory exists
    os.makedirs("plots", exist_ok=True)
    output_path = os.path.join("plots", filename)
    plt.savefig(output_path, dpi=600)
    plt.close()
    print(f"Saved plot to {output_path}")

plot_on_map(lon_arr, lat_arr, labels, 
            f"{ALGORITHM} Clustering (k={N_CLUSTERS}, sample_size={len(sample_vectors)})", 
            PLOT_NAME)


