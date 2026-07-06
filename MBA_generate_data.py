from __future__ import division
from __future__ import print_function

from utils import features_construct_graph, spatial_construct_graph1
import os
import argparse
import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from config import Config


def normalize(adata, highly_genes=3000):
    print("start select HVGs for MBA dataset")
    sc.pp.filter_genes(adata, min_cells=100) 
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=highly_genes)
    adata = adata[:, adata.var['highly_variable']].copy()
    
    if np.sum(adata.X.data if sp.issparse(adata.X) else adata.X) == 0:
        print("Warning: adata.X is all zeros after gene filtering. Skipping normalization and scaling.")
    else:
        row_sums = np.sum(adata.X, axis=1).reshape(-1, 1)
        row_sums[row_sums == 0] = 1 
        adata.X = adata.X / row_sums * 10000

        if sp.issparse(adata.X):
            if not isinstance(adata.X, (sp.csr_matrix, sp.csc_matrix)):
                adata.X = adata.X.tocsr()
                print("Converted adata.X to CSR format before scaling.")
        
        sc.pp.scale(adata, zero_center=False, max_value=10) 
    return adata


def load_MBA_ST_file(dataset_folder_name, highly_genes, k, radius):
    base_datasets_path = "../Datasets/"  # Corrected path: removed MBA subdirectory
    data_path = os.path.join(base_datasets_path, dataset_folder_name, "") # e.g., ../Datasets/Mouse_Brain_Anterior/
    labels_file_path = os.path.join(data_path, "truth.txt")
    count_matrix_file_name = 'filtered_feature_bc_matrix.h5'

    print(f"Loading MBA data from: {data_path}")
    print(f"Expecting labels (truth.txt) at: {labels_file_path}")
    print(f"Expecting count matrix ({count_matrix_file_name}) in: {data_path}")

    try:
        labels_df = pd.read_table(labels_file_path, sep='\t', header=None, names=['barcode', 'ground_truth_raw'])
        labels_df_filtered = labels_df.dropna(subset=['ground_truth_raw'])
        barcodes_with_valid_labels = labels_df_filtered['barcode'].unique().tolist()
        if not barcodes_with_valid_labels:
            print(f"Warning: No barcodes with valid labels found in {labels_file_path}. Check the file format and content.")
            # Fallback: use all barcodes from count matrix if no valid labels, but this means ground truth will be missing.
            # This path should ideally not be taken if labels are crucial.
            # For now, we'll proceed and let sc.read_visium load all, then handle missing labels.
    except FileNotFoundError:
        print(f"Error: truth.txt not found at {labels_file_path}. Cannot process labels.")
        print("Attempting to load count data without label filtering. Ground truth will be missing.")
        barcodes_with_valid_labels = None # Flag to indicate labels are missing
        labels_df_filtered = pd.DataFrame() # Empty dataframe

    try:
        adata_initial = sc.read_visium(data_path, count_file=count_matrix_file_name, load_images=True)
        adata_initial.var_names_make_unique()
    except FileNotFoundError:
        print(f"CRITICAL Error: Visium count matrix ({count_matrix_file_name}) not found in {data_path}. Cannot proceed.")
        raise
    except Exception as e:
        print(f"CRITICAL Error loading Visium data from {data_path}: {e}")
        raise

    if barcodes_with_valid_labels is not None:
        common_barcodes = [bc for bc in adata_initial.obs.index if bc in barcodes_with_valid_labels]
        if not common_barcodes:
            print(f"Warning: No common barcodes between Visium data and {labels_file_path}. Resulting AnnData might be effectively empty or lack ground truth.")
            # If no common barcodes, but we want to proceed with all visium data, we can reset adata here.
            # However, this means labels won't match. For now, strict filtering.
            # If you want to include all spots even if they don't have labels, this logic needs adjustment.
            adata = adata_initial[common_barcodes, :].copy() # This will be empty if common_barcodes is empty
        else:
            adata = adata_initial[common_barcodes, :].copy()
    else: # Case where truth.txt was not found
        print("Proceeding with all spots from Visium data as truth.txt was not found. Ground truth will be absent or dummy.")
        adata = adata_initial.copy()

    if not adata.obs.empty and not labels_df_filtered.empty and barcodes_with_valid_labels is not None:
        # Ensure barcodes in adata.obs are present in labels_df_filtered index before attempting .loc
        valid_adata_barcodes_for_labels = adata.obs.index.intersection(labels_df_filtered.set_index('barcode').index)
        if not valid_adata_barcodes_for_labels.empty:
            aligned_labels_series = labels_df_filtered.set_index('barcode').loc[valid_adata_barcodes_for_labels, 'ground_truth_raw']
            adata.obs['ground_truth'] = aligned_labels_series.astype(str)
            
            ground_series_to_map = aligned_labels_series.copy()
            print("Unique raw labels found in truth.txt for common barcodes:", ground_series_to_map.unique())
            
            unique_labels_from_series = ground_series_to_map.unique()
            label_mapping = {label: str(i) for i, label in enumerate(unique_labels_from_series)}
            print("Dynamically generated label mapping for MBA based on truth.txt:", label_mapping)

            adata.obs['ground'] = ground_series_to_map.map(label_mapping).astype(str)
            # Fill any potential NaNs that might arise if mapping fails for some unexpected new label
            # This is unlikely if unique_labels_from_series is used for mapping keys
            adata.obs['ground'] = adata.obs['ground'].fillna('Unknown_mapped_label')
        else:
            print("Warning: No common barcodes to align labels after initial filtering. 'ground_truth' and 'ground' will be missing or dummy.")
            adata.obs['ground_truth'] = 'Unknown'
            adata.obs['ground'] = '0' # Default to a single dummy cluster if no labels
    else:
        print(f"Skipping label assignment or using dummies as AnnData is empty, or truth.txt was not found/empty.")
        adata.obs['ground_truth'] = 'Unknown' 
        adata.obs['ground'] = '0' # Default to a single dummy cluster
    
    # Ensure 'ground' and 'ground_truth' columns exist, even if filled with dummies
    if 'ground_truth' not in adata.obs:
        adata.obs['ground_truth'] = ['Unknown'] * adata.shape[0]
    if 'ground' not in adata.obs:
        adata.obs['ground'] = ['0'] * adata.shape[0]


    if not adata.var.empty:
      for col in ['gene_ids', 'feature_types', 'genome']:
          if col in adata_initial.var.columns:
              adata.var[col] = adata_initial.var.loc[adata.var.index, col]
    
    if 'spatial' in adata_initial.uns:
        adata.uns['spatial'] = adata_initial.uns['spatial']

    adata.var_names_make_unique()
    adata = normalize(adata, highly_genes=highly_genes)

    if adata.shape[0] == 0:
        print("CRITICAL WARNING: AnnData is empty after processing. Cannot construct graphs.")
        # Create empty/dummy outputs for graph structures to prevent crashes downstream
        num_nodes = 0 # Or some other appropriate handling
        fadj = sp.csr_matrix((num_nodes, num_nodes), dtype=np.float32)
        sadj = sp.csr_matrix((num_nodes, num_nodes), dtype=np.float32)
        graph_nei = np.array([], dtype=np.int64).reshape(0,2) # Check expected shape for graph_nei/neg
        graph_neg = np.array([], dtype=np.int64).reshape(0,2)
    elif np.sum(adata.X.data if sp.issparse(adata.X) else adata.X) == 0:
        print("Warning: adata.X is all zeros before graph construction. Graphs will be based on zero features for non-empty AnnData.")
        num_nodes = adata.shape[0]
        fadj = sp.csr_matrix((num_nodes, num_nodes), dtype=np.float32) 
        # spatial_construct_graph1 might still run if coordinates exist.
        sadj, graph_nei, graph_neg = spatial_construct_graph1(adata, radius=radius)
    else:
        fadj = features_construct_graph(adata.X, k=k)
        sadj, graph_nei, graph_neg = spatial_construct_graph1(adata, radius=radius)

    adata.obsm["fadj"] = fadj
    adata.obsm["sadj"] = sadj
    adata.obsm["graph_nei"] = graph_nei.numpy() if hasattr(graph_nei, 'numpy') else graph_nei
    adata.obsm["graph_neg"] = graph_neg.numpy() if hasattr(graph_neg, 'numpy') else graph_neg
    
    adata.var_names_make_unique()
    return adata


if __name__ == "__main__":
    parse = argparse.ArgumentParser()
    # This is the specific sub-folder name under ../Datasets/MBA/
    mba_dataset_subfolder_name = "Mouse_Brain_Anterior" 
    
    print(f"Processing MBA data from subfolder: {mba_dataset_subfolder_name}")
    
    generated_data_base_path = "../generate_data/MBA/"
    # Save path will be under a subfolder named after the dataset being processed
    save_subfolder_path = os.path.join(generated_data_base_path, mba_dataset_subfolder_name)
    if not os.path.exists(save_subfolder_path):
        os.makedirs(save_subfolder_path, exist_ok=True)
    
    save_file_path = os.path.join(save_subfolder_path, 'MAFN.h5ad') 

    config_file = './config/MBA.ini' 
    
    try:
        config = Config(config_file)
    except FileNotFoundError:
        print(f"Error: Configuration file {config_file} not found.")
        print("Creating a placeholder MBA.ini in ./config/ directory and using default values.")
        # Create a dummy MBA.ini if not found
        if not os.path.exists('./config'):
            os.makedirs('./config')
        with open(config_file, 'w') as cf:
            cf.write("[Data_Setting]\n")
            cf.write("fdim = 3000\n")
            cf.write("[Model_Setup]\n")
            cf.write("k = 10\n")
            cf.write("radius = 50\n")
            # Add other essential parameters that Config class might expect from DLPFC.ini
            cf.write("seed = 0\n")
            cf.write("lr = 0.001\n")
            cf.write("weight_decay = 0.0\n")
            cf.write("nhid1 = 256\n")
            cf.write("nhid2 = 64\n")
            cf.write("dropout = 0.1\n")
            cf.write("epochs = 200\n")
            cf.write("alpha = 1.0\n")
            cf.write("gamma = 0.1\n")
            cf.write("no_cuda = False\n")
            cf.write("no_seed = False\n")
            cf.write("cluster_center_loss_weight = 0.1\n")
            cf.write("lambda_intra_cluster_center = 1.0\n")
            cf.write("lambda_inter_cluster_center = 0.5\n")
            cf.write("adversarial_weight = 0.01\n")
            cf.write("discriminator_lr = 0.0001\n")
            cf.write("discriminator_hidden_dim1 = 128\n")
            cf.write("discriminator_hidden_dim2 = 64\n")
            cf.write("perturbation_std = 0.01\n")
            cf.write("kmeans_n_init = 10\n") # String '10' or int 10 depending on how Config reads it
            cf.write("dcir_loss_weight = 0.01\n")
        config = Config(config_file) # Reload after creating
    except Exception as e:
        print(f"Error loading or creating config {config_file}: {e}")
        # Fallback to placeholder if any other error occurs during config loading
        class PlaceholderConfig:
            fdim = 3000; k = 10; radius = 50
        config = PlaceholderConfig()


    print(f"Using parameters: highly_genes (fdim)={config.fdim}, k={config.k}, radius={config.radius}")

    adata = load_MBA_ST_file(mba_dataset_subfolder_name, config.fdim, config.k, config.radius)
    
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