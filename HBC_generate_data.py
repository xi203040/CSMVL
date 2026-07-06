from __future__ import division
from __future__ import print_function

from utils import features_construct_graph, spatial_construct_graph1 # Ensure these utils are generic enough or adapt them if needed
import os
import argparse
import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from config import Config # This will now load HBC specific configs if config_file points to HBC.ini


def normalize(adata, highly_genes=3000):
    print("start select HVGs for HBC dataset")
    # These parameters might need tuning for HBC data - kept from previous HBC version
    sc.pp.filter_genes(adata, min_cells=100) # Example: adjusted min_cells - User may want to align this with DLPFC too.
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=highly_genes)
    adata = adata[:, adata.var['highly_variable']].copy()
    
    # Check if adata.X is all zeros after filtering
    if np.sum(adata.X.data if sp.issparse(adata.X) else adata.X) == 0:
        print("Warning: adata.X is all zeros after gene filtering. Skipping normalization and scaling.")
    else:
        # Reverting to DLPFC-style manual normalization by total count per cell, scaled by 10000
        # Ensure adata.X is not all zeros before division to avoid division by zero in np.sum if a cell has no counts
        # Although highly_variable_genes and min_cells filter should prevent totally empty cells in most cases.
        # If a row sum is zero, this will result in NaNs. Handle this.
        row_sums = np.sum(adata.X, axis=1).reshape(-1, 1)
        # Replace zero sums with 1 to avoid division by zero, effectively keeping those rows as zeros after division.
        # This means spots with no expression in HVGs will remain all zeros, rather than NaN.
        row_sums[row_sums == 0] = 1 
        adata.X = adata.X / row_sums * 10000

        # Ensure adata.X is CSR if it is sparse and not CSR/CSC before scaling (consistent with DLPFC)
        if sp.issparse(adata.X):
            if not isinstance(adata.X, (sp.csr_matrix, sp.csc_matrix)):
                adata.X = adata.X.tocsr()
                print("Converted adata.X to CSR format before scaling.")
        
        # Scale data (consistent with DLPFC)
        sc.pp.scale(adata, zero_center=False, max_value=10) 

    return adata


def load_ST_file(data_directory_name, highly_genes, k, radius):
    # data_directory_name is essentially the fixed name of the dataset folder, e.g., "Human_Breast_Cancer"
    base_path = "../Datasets/" # Base for all datasets
    path = os.path.join(base_path, data_directory_name, "") # Ensures trailing slash for consistency with os.path.join
    # path will be like "../Datasets/Human_Breast_Cancer/"
    labels_path = os.path.join(path, "truth.txt")

    print(f"Loading HBC data from direct path: {path}")

    # Read labels first to know which barcodes have ground truth
    try:
        labels_df = pd.read_table(labels_path, sep='\t', header=None, names=['barcode', 'ground_truth_raw'])
        labels_df_filtered = labels_df.dropna(subset=['ground_truth_raw'])
        barcodes_with_valid_labels = labels_df_filtered['barcode'].unique().tolist()
        if not barcodes_with_valid_labels:
            print(f"Warning: No barcodes with valid labels found in {labels_path}. Check the file format and content.")
    except FileNotFoundError:
        print(f"Error: truth.txt not found at {labels_path}. Cannot proceed with label processing.")
        raise

    # Load Visium data
    # Ensure 'filtered_feature_bc_matrix.h5' is the correct file name for HBC datasets
    try:
        adata1 = sc.read_visium(path, count_file='filtered_feature_bc_matrix.h5', load_images=True)
        adata1.var_names_make_unique()
    except FileNotFoundError:
        print(f"Error: Visium data (e.g., filtered_feature_bc_matrix.h5) not found in {path}.")
        raise
    except Exception as e:
        print(f"Error loading Visium data from {path}: {e}")
        raise

    # Filter adata1 to include only barcodes present in truth.txt with valid labels
    common_barcodes = [bc for bc in adata1.obs.index if bc in barcodes_with_valid_labels]
    if not common_barcodes:
        print(f"Warning: No common barcodes between Visium data and truth.txt from {path}. Resulting AnnData will be empty.")
    adata = adata1[common_barcodes, :].copy()

    # Align and assign labels
    if not adata.obs.empty:
        aligned_labels_series = labels_df_filtered.set_index('barcode').loc[adata.obs.index, 'ground_truth_raw']
        adata.obs['ground_truth'] = aligned_labels_series.astype(str).values
        
        ground = aligned_labels_series.copy()
        print("Unique raw labels found in truth.txt:", ground.unique())
        
        # Always dynamically create label_mapping from truth.txt content
        unique_labels = ground.unique()
        label_mapping = {label: str(i) for i, label in enumerate(unique_labels)}
        print("Dynamically generated label mapping based on truth.txt:", label_mapping)

        adata.obs['ground'] = ground.map(label_mapping).fillna(ground).astype(str).values
        
        try:
            pd.to_numeric(adata.obs['ground'])
            print("Successfully mapped 'ground' labels to numeric-like strings.")
        except ValueError:
            print("Warning: Some 'ground' labels could not be mapped to numeric strings. Review your label_mapping and truth.txt.")
            print("Unique values in adata.obs['ground'] after mapping attempt:", adata.obs['ground'].unique())

    else:
        print(f"Skipping label assignment as AnnData object is empty from data in {path}.")
        adata.obs['ground_truth'] = pd.Series(dtype=str)
        adata.obs['ground'] = pd.Series(dtype=str)


    # Copy other relevant .var and .uns information if needed and available
    if not adata.var.empty: # Check if var is not empty
      for col in ['gene_ids', 'feature_types', 'genome']:
          if col in adata1.var.columns:
              adata.var[col] = adata1.var.loc[adata.var.index, col]
    
    if 'spatial' in adata1.uns:
        adata.uns['spatial'] = adata1.uns['spatial']

    adata.var_names_make_unique()

    # Normalization (parameters might need tuning for HBC)
    adata = normalize(adata, highly_genes=highly_genes) # highly_genes from config.fdim

    # Graph construction (parameters k, radius from config might need tuning for HBC)
    # Ensure adata.X is suitable for features_construct_graph (e.g., not all zeros)
    if np.sum(adata.X.data if sp.issparse(adata.X) else adata.X) == 0:
        print("Warning: adata.X is all zeros before graph construction. Graphs will be based on zero features.")
        # Create empty or identity-like graphs if X is zero, or handle error
        num_nodes = adata.shape[0]
        fadj = sp.csr_matrix((num_nodes, num_nodes), dtype=np.float32) # Empty sparse matrix
        # For sadj, graph_nei, graph_neg, spatial_construct_graph1 might still work if coordinates exist
        # but the meaning of combining with zero features is questionable.
    else:
        fadj = features_construct_graph(adata.X, k=k)

    sadj, graph_nei, graph_neg = spatial_construct_graph1(adata, radius=radius)

    adata.obsm["fadj"] = fadj
    adata.obsm["sadj"] = sadj
    adata.obsm["graph_nei"] = graph_nei.numpy() if hasattr(graph_nei, 'numpy') else graph_nei # Ensure it's numpy
    adata.obsm["graph_neg"] = graph_neg.numpy() if hasattr(graph_neg, 'numpy') else graph_neg # Ensure it's numpy
    
    adata.var_names_make_unique() # Ensure var names are unique at the end
    return adata


if __name__ == "__main__":
    parse = argparse.ArgumentParser()
    # No longer iterating through a list of dataset IDs
    # The script now assumes a single dataset structure under Human_Breast_Cancer
    hbc_dataset_folder_name = "Human_Breast_Cancer" # This is the folder name under ../Datasets/
    
    print(f"Processing HBC data from folder: {hbc_dataset_folder_name}")
    
    generated_data_base_path = "../generate_data/HBC/"
    if not os.path.exists(generated_data_base_path):
        os.makedirs(generated_data_base_path, exist_ok=True)
    
    # Save path will be directly under generated_data_base_path, no dataset ID subfolder for saving the .h5ad
    # Or, if you still want a subfolder for the processed data, it could be named after hbc_dataset_folder_name
    # For simplicity, let's save MAFN.h5ad directly in ../generate_data/HBC/
    save_file_path = os.path.join(generated_data_base_path, 'MAFN.h5ad') 

    config_file = './config/HBC.ini' 
    
    try:
        config = Config(config_file)
    except FileNotFoundError:
        print(f"Error: Configuration file {config_file} not found. Please create it.")
        print("Using placeholder default config values as HBC.ini was not found.")
        class PlaceholderConfig:
            fdim = 3000 
            k = 10      
            radius = 50 
        config = PlaceholderConfig()

    print(f"Using parameters: highly_genes (fdim)={config.fdim}, k={config.k}, radius={config.radius}")

    # Pass the actual folder name of the dataset to load_ST_file
    adata = load_ST_file(hbc_dataset_folder_name, config.fdim, config.k, config.radius)
    
    if adata.shape[0] > 0 and adata.shape[1] > 0: 
        print(f"Finished processing. AnnData shape: {adata.shape}")
        print(f"Saving AnnData object to: {save_file_path}")
        adata.write(save_file_path)
        print("Done saving.")
        if sp.issparse(adata.X):
            print("adata.X (sparse):", adata.X.shape, "NNZ:", adata.X.nnz)
        else:
            print("adata.X (dense):", adata.X.shape)
    else:
        print(f"Skipping save as the resulting AnnData object is empty or has zero features/cells.") 