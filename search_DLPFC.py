from __future__ import division
from __future__ import print_function

import argparse
import os
import random
import copy # For deepcopying config objects

import pandas as pd
import torch
import torch.optim as optim
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import numpy as np
import scanpy as sc
import scipy.sparse as sp
import matplotlib
matplotlib.use('Agg') # Set non-interactive backend

from config import Config
from models import MAFN
from utils import (
    normalize_sparse_matrix,
    sparse_mx_to_torch_sparse_tensor,
    ZINB,
    dicr_loss,
    calculate_cluster_centers,
    cluster_center_loss,
    # generate_visualizations, # Not used in search script main training
    smoothness_loss_calc
)

# Globals that will be reset for each training run
model_g = None
optimizer_g = None
features_g = None
sadj_g = None
fadj_g = None
graph_nei_g = None
graph_neg_g = None
# No global config here, it's passed as an argument to run_training_for_dataset_config

def load_data_for_search(dataset_id, base_data_path="../generate_data/DLPFC"):
    print(f"  Loading data for dataset: {dataset_id}")
    path = f"{base_data_path}/{dataset_id}/MAFN.h5ad"
    try:
        adata = sc.read_h5ad(path)
    except FileNotFoundError:
        print(f"  Error: Processed data file not found at {path}.")
        raise
    
    if sp.issparse(adata.X):
        current_features = torch.FloatTensor(adata.X.toarray())
    else:
        current_features = torch.FloatTensor(adata.X)
    
    if 'ground' not in adata.obs:
        raise KeyError("Column 'ground' not found in adata.obs.")
    labels = adata.obs['ground']
    
    try:
        current_fadj = adata.obsm['fadj']
        current_sadj = adata.obsm['sadj']
        current_graph_nei = torch.tensor(adata.obsm['graph_nei'], dtype=torch.float32)
        current_graph_neg = torch.tensor(adata.obsm['graph_neg'], dtype=torch.float32)
    except KeyError as e:
        raise KeyError(f"Missing graph component in adata.obsm: {e}.")

    nfadj = normalize_sparse_matrix(current_fadj + sp.eye(current_fadj.shape[0]))
    nfadj = sparse_mx_to_torch_sparse_tensor(nfadj)
    nsadj = normalize_sparse_matrix(current_sadj + sp.eye(current_sadj.shape[0]))
    nsadj = sparse_mx_to_torch_sparse_tensor(nsadj)
    print(f"  Finished loading data for {dataset_id}")
    return current_features, labels, nfadj, nsadj, current_graph_nei, current_graph_neg


def train_epoch_for_search(current_run_config):
    global model_g, optimizer_g, features_g, sadj_g, fadj_g, graph_nei_g, graph_neg_g
    
    model_g.train()
    optimizer_g.zero_grad()

    emb_real, pi_real, disp_real, mean_real, emb1_real, emb2_real, com_real = model_g(features_g, sadj_g, fadj_g)

    cluster_labels_for_losses = None
    n_clusters_for_kmeans = 0
    if emb_real.shape[0] > 0:
        with torch.no_grad():
            kmeans_emb_for_loss_detached = emb_real.cpu().detach().numpy()
            # Use current_run_config.class_num which should be set in run_training_for_dataset_config
            n_clusters_for_kmeans = max(1, min(current_run_config.class_num, kmeans_emb_for_loss_detached.shape[0]))
            
            if kmeans_emb_for_loss_detached.shape[0] < n_clusters_for_kmeans:
                cluster_labels_np_for_losses = np.zeros(kmeans_emb_for_loss_detached.shape[0], dtype=int)
            elif kmeans_emb_for_loss_detached.shape[0] == 0:
                cluster_labels_np_for_losses = np.array([], dtype=int)
            else:
                n_init_val = current_run_config.kmeans_n_init
                if isinstance(n_init_val, str) and n_init_val.lower() != 'auto':
                    try: n_init_val = int(n_init_val)
                    except ValueError: n_init_val = 10
                elif not isinstance(n_init_val, (int, str)): n_init_val = 10
                
                kmeans_for_losses = KMeans(n_clusters=n_clusters_for_kmeans, n_init=n_init_val, random_state=current_run_config.seed).fit(kmeans_emb_for_loss_detached)
                cluster_labels_np_for_losses = kmeans_for_losses.labels_
        
        if cluster_labels_np_for_losses.size > 0:
            cluster_labels_for_losses = torch.tensor(cluster_labels_np_for_losses, device=emb_real.device, dtype=torch.long)

    zinb_loss = ZINB(pi_real, theta=disp_real, ridge_lambda=current_run_config.zinb_ridge_lambda).loss(features_g, mean_real, mean=True)
    smooth_loss = smoothness_loss_calc(emb_real, graph_nei_g, cluster_labels_for_losses) # graph_nei_g should be spatial graph neighbors
    dcir_loss_val = dicr_loss(emb1_real, emb2_real)

    cluster_loss = torch.tensor(0.0, device=emb_real.device)
    if current_run_config.cluster_center_loss_weight > 0 and cluster_labels_for_losses is not None and n_clusters_for_kmeans > 0:
        cluster_centers_cc = calculate_cluster_centers(emb_real, cluster_labels_for_losses, n_clusters_for_kmeans)
        cluster_loss = cluster_center_loss(emb_real, cluster_labels_for_losses, cluster_centers_cc)

    total_loss = (current_run_config.alpha * zinb_loss + 
                 current_run_config.smoothness_weight * smooth_loss +
                 current_run_config.dcir_loss_weight * dcir_loss_val +
                 current_run_config.cluster_center_loss_weight * cluster_loss)
    
    total_loss.backward()
    optimizer_g.step()
    
    return emb_real.cpu().detach().numpy(), total_loss.item()


def run_training_for_dataset_config(dataset_id, run_config):
    global model_g, optimizer_g, features_g, sadj_g, fadj_g, graph_nei_g, graph_neg_g

    # Set seed
    np.random.seed(run_config.seed)
    torch.manual_seed(run_config.seed)
    random.seed(run_config.seed)
    os.environ['PYTHONHASHSEED'] = str(run_config.seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() and not run_config.no_cuda else "cpu")
    if device.type == 'cuda':
        torch.cuda.manual_seed(run_config.seed)
        torch.cuda.manual_seed_all(run_config.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # Load data
    try:
        current_features, labels_loaded, nfadj, nsadj, c_graph_nei, c_graph_neg = load_data_for_search(dataset_id)
        features_g = current_features.to(device)
        fadj_g = nfadj.to(device) # Feature graph
        sadj_g = nsadj.to(device) # Spatial graph for GCN layers in MAFN model
        graph_nei_g = c_graph_nei.to(device) # Spatial graph neighbors for smoothness/instance loss
        graph_neg_g = c_graph_neg.to(device) # Spatial graph non-neighbors for instance loss
    except Exception as e:
        print(f"  Error loading data for {dataset_id}: {e}. Skipping this trial.")
        return -1.0 # Return a bad ARI

    # Set config attributes based on loaded data
    _, ground_truth_numeric_np = np.unique(np.array(labels_loaded, dtype=str), return_inverse=True)
    run_config.n = len(ground_truth_numeric_np)
    run_config.class_num = len(np.unique(ground_truth_numeric_np))
    if run_config.class_num == 0 and run_config.n > 0: run_config.class_num = 1
    elif run_config.n == 0: run_config.class_num = 1
        
    run_config.fdim = features_g.shape[1]

    # Set defaults if not present (copied from DLPFC_test.py)
    if not hasattr(run_config, 'zinb_ridge_lambda'):
        run_config.zinb_ridge_lambda = 0.0
    if not hasattr(run_config, 'kmeans_n_init'):
        run_config.kmeans_n_init = 'auto' # string 'auto'

    # Initialize model and optimizer
    model_g = MAFN(nfeat=run_config.fdim, 
                   nhid1=run_config.nhid1, 
                   nhid2=run_config.nhid2, 
                   dropout=run_config.dropout).to(device)
    optimizer_g = optim.Adam(model_g.parameters(), lr=run_config.lr, weight_decay=run_config.weight_decay)

    best_ari_for_run = -1.0
    
    # Training loop
    for epoch in range(1, run_config.epochs + 1):
        emb_epoch, loss_epoch = train_epoch_for_search(run_config)
        
        ari_epoch = 0.0
        if emb_epoch.shape[0] > 0 and run_config.class_num > 0 :
            n_clusters_eval = max(1, min(run_config.class_num, emb_epoch.shape[0]))
            if emb_epoch.shape[0] < n_clusters_eval :
                 pred_labels_epoch = np.zeros(emb_epoch.shape[0], dtype=int)
            else:
                n_init_eval = run_config.kmeans_n_init
                if isinstance(n_init_eval, str) and n_init_eval.lower() != 'auto':
                    try: n_init_eval = int(n_init_eval)
                    except ValueError: n_init_eval = 10
                elif not isinstance(n_init_eval, (int, str)): n_init_eval = 10

                kmeans_eval = KMeans(n_clusters=n_clusters_eval, random_state=run_config.seed, n_init=n_init_eval)
                pred_labels_epoch = kmeans_eval.fit_predict(emb_epoch)

            if ground_truth_numeric_np.shape[0] == pred_labels_epoch.shape[0] and pred_labels_epoch.size > 0:
                try:
                    ari_epoch = adjusted_rand_score(ground_truth_numeric_np, pred_labels_epoch)
                except ValueError: # Catch potential errors with small/degenerate clusters
                    ari_epoch = 0.0 
        
        if ari_epoch > best_ari_for_run:
            best_ari_for_run = ari_epoch
        
        # Minimal logging during search
        if epoch % (run_config.epochs // 5) == 0 or epoch == run_config.epochs: # Log 5 times + last
             print(f"    Epoch: {epoch:04d}/{run_config.epochs:04d}, Loss: {loss_epoch:.4f}, ARI: {ari_epoch:.4f}, Best ARI for run: {best_ari_for_run:.4f}")
             
    return best_ari_for_run


if __name__ == "__main__":
    datasets_dlpfc = ['151507', '151508', '151509', '151510', '151669', '151670']
    # 按重要性和敏感性从高到低
    # 1. dcir_loss_weight: 算法核心创新，敏感性极高，影响两图融合
    # 2. smoothness_weight: 空间平滑约束，相对独立，敏感性最低
    # 3. cluster_center_loss_weight: 聚类损失权重，直接影响聚类效果
    param_names_to_search = ['dcir_loss_weight', 'smoothness_weight', 'cluster_center_loss_weight']
    param_values_to_try = [0.0001, 0.001, 0.01, 0.1, 1.0]
    num_coord_desc_iterations = 6 # Number of full passes over all parameters

    dlpfc_config_path = './config/DLPFC.ini'

    # Store results: {dataset_id: {'params': {}, 'ari': 0.0}}
    overall_best_results_all_datasets = {}

    for dataset_id in datasets_dlpfc:
        print(f"===== Optimizing for DLPFC Dataset: {dataset_id} =====")
        
        # Load base config to get defaults for non-searched params
        # And to have an initial state for searched params
        # Pass dataset_id to Config constructor
        base_config_obj = Config(dlpfc_config_path, dataset_id=dataset_id)
        
        current_best_hyperparams_for_dataset = {
            # getattr will now fetch from base_config_obj which has already prioritized dataset-specific section
            p_name: getattr(base_config_obj, p_name) 
            for p_name in param_names_to_search
        }
        print(f"  Initial hyperparams for {dataset_id} (from .ini section '{dataset_id}_hyperparams' or defaults): {current_best_hyperparams_for_dataset}")

        best_ari_for_dataset = -1.0
        
        for iteration in range(1, num_coord_desc_iterations + 1):
            print(f"  Starting Coordinate Descent Iteration: {iteration}/{num_coord_desc_iterations} for {dataset_id}")
            
            for p_name_to_optimize in param_names_to_search:
                print(f"    Optimizing parameter: {p_name_to_optimize}")
                best_ari_for_current_param_optimization = -1.0
                best_value_for_current_param_search = current_best_hyperparams_for_dataset[p_name_to_optimize]

                for p_value in param_values_to_try:
                    # Create a config for this specific trial
                    # Pass dataset_id here as well, so trial_run_config also loads dataset-specific defaults
                    # before being overridden by current_best_hyperparams_for_dataset and then p_value.
                    # This ensures that any non-searched parameters still respect the dataset-specific .ini section if present.
                    trial_run_config = Config(dlpfc_config_path, dataset_id=dataset_id) 
                    
                    # Set all currently known best params (which might include those from dataset-specific section)
                    for pn_key, pv_val in current_best_hyperparams_for_dataset.items():
                        setattr(trial_run_config, pn_key, pv_val)
                    
                    # Override the parameter being optimized in this inner loop
                    setattr(trial_run_config, p_name_to_optimize, p_value)
                    
                    # Other important params from base that are not optimized but should be respected
                    # (Config class handles these from .ini, so they are already set, respecting dataset_id)

                    print(f"      Trying {p_name_to_optimize} = {p_value}...")
                    
                    # Reduce verbosity of run_training_for_dataset_config if possible
                    current_trial_ari = run_training_for_dataset_config(dataset_id, trial_run_config)
                    
                    print(f"        ARI: {current_trial_ari:.4f} (for {p_name_to_optimize}={p_value})")

                    if current_trial_ari > best_ari_for_current_param_optimization:
                        best_ari_for_current_param_optimization = current_trial_ari
                        best_value_for_current_param_search = p_value
                
                # Update the best value for p_name_to_optimize in current_best_hyperparams_for_dataset
                if best_ari_for_current_param_optimization > -1 : # Check if any valid run happened
                     current_best_hyperparams_for_dataset[p_name_to_optimize] = best_value_for_current_param_search
                     print(f"    Best value for {p_name_to_optimize} in this pass: {best_value_for_current_param_search} (Yielded ARI: {best_ari_for_current_param_optimization:.4f})")
                else:
                    print(f"    No improvement or valid run for {p_name_to_optimize}. Keeping previous value: {current_best_hyperparams_for_dataset[p_name_to_optimize]}")


            # After optimizing all params in one coordinate descent iteration,
            # evaluate the combined set of `current_best_hyperparams_for_dataset`
            print(f"    Evaluating ARI for dataset {dataset_id} after coordinate descent iteration {iteration} with params: {current_best_hyperparams_for_dataset}")
            final_iter_config = Config(dlpfc_config_path, dataset_id=dataset_id)
            for pn, pv_val in current_best_hyperparams_for_dataset.items():
                setattr(final_iter_config, pn, pv_val)
            
            ari_after_coord_iter = run_training_for_dataset_config(dataset_id, final_iter_config)
            print(f"    ARI for dataset {dataset_id} after iteration {iteration}: {ari_after_coord_iter:.4f}")

            if ari_after_coord_iter > best_ari_for_dataset:
                best_ari_for_dataset = ari_after_coord_iter
                overall_best_results_all_datasets[dataset_id] = {
                    'params': copy.deepcopy(current_best_hyperparams_for_dataset),
                    'ari': best_ari_for_dataset
                }
                print(f"    New best ARI for dataset {dataset_id}: {best_ari_for_dataset:.4f}")
        
        if dataset_id in overall_best_results_all_datasets:
            print(f"  Best parameters found for DLPFC dataset {dataset_id}: {overall_best_results_all_datasets[dataset_id]['params']} with ARI: {overall_best_results_all_datasets[dataset_id]['ari']:.4f}")
        else:
            print(f"  No best parameters found for DLPFC dataset {dataset_id} (possibly due to errors or no improvement).")


    print("===== Final Optimal Parameters per DLPFC Dataset =====")
    for dataset_id, result_info in overall_best_results_all_datasets.items():
        print(f"  Dataset: {dataset_id}, Optimal ARI: {result_info['ari']:.4f}, Parameters: {result_info['params']}")

    # Example of how to save results to a file:
    # import json
    # with open("dlpfc_search_results.json", "w") as f:
    #     json.dump(overall_best_results_all_datasets, f, indent=4)
    # print("Search results saved to dlpfc_search_results.json") 