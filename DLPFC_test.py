from __future__ import division
from __future__ import print_function

import argparse
import os
import random

import matplotlib.pyplot as plt
import pandas as pd
import torch.optim as optim
from sklearn import metrics
from sklearn.preprocessing import normalize as sk_normalize
from sklearn.cluster import KMeans
import torch.nn as nn
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import torch
import numpy as np
import scanpy as sc
import scipy.sparse as sp

import matplotlib
matplotlib.use('Agg')

from config import Config
from models import MAFN
from utils import (
    normalize_sparse_matrix,
    sparse_mx_to_torch_sparse_tensor,
    ZINB,
    dicr_loss,
    calculate_cluster_centers,
    cluster_center_loss,
    generate_visualizations,
    smoothness_loss_calc
)

model = None
optimizer = None
features = None
sadj = None
fadj = None
graph_nei = None
graph_neg = None
config = None

def load_data(dataset):
    print("load data:")
    # Construct the path based on the dataset argument
    path = f"../generate_data/DLPFC/{dataset}/MAFN.h5ad"
    adata = sc.read_h5ad(path)
    if sp.issparse(adata.X): # Check if adata.X is sparse
        current_features = torch.FloatTensor(adata.X.toarray()) # Convert to dense array
    else:
        current_features = torch.FloatTensor(adata.X) # Proceed as before if not sparse
    
    # Ensure 'ground' column exists for labels
    if 'ground' not in adata.obs:
        raise KeyError("Column 'ground' not found in adata.obs. Ensure data generation script saves it.")
    labels = adata.obs['ground'] # This will be a pandas Series
    
    # Load graph components
    try:
        current_fadj = adata.obsm['fadj']
        current_sadj = adata.obsm['sadj']
        # Ensure graph_nei and graph_neg are loaded as float32 tensors
        current_graph_nei = torch.tensor(adata.obsm['graph_nei'], dtype=torch.float32)
        current_graph_neg = torch.tensor(adata.obsm['graph_neg'], dtype=torch.float32)
    except KeyError as e:
        raise KeyError(f"Missing graph component in adata.obsm: {e}. Ensure data generation script saves all required components (fadj, sadj, graph_nei, graph_neg).")

    # Normalize adjacency matrices
    nfadj = normalize_sparse_matrix(current_fadj + sp.eye(current_fadj.shape[0]))
    nfadj = sparse_mx_to_torch_sparse_tensor(nfadj)
    nsadj = normalize_sparse_matrix(current_sadj + sp.eye(current_sadj.shape[0]))
    nsadj = sparse_mx_to_torch_sparse_tensor(nsadj)
    print("done loading data")
    return adata, current_features, labels, nfadj, nsadj, current_graph_nei, current_graph_neg


def train():
    global model, optimizer, features, sadj, fadj, graph_nei, graph_neg, config
    model.train()

    emb_real, pi_real, disp_real, mean_real, emb1_real, emb2_real, com_real = model(features, sadj, fadj)

    loss_D = torch.tensor(0.0)

    optimizer.zero_grad()

    cluster_labels_for_losses = None
    n_clusters_for_kmeans = 0
    if emb_real.shape[0] > 0:
        with torch.no_grad():
            kmeans_emb_for_loss_detached = emb_real.cpu().detach().numpy()
            n_clusters_for_kmeans = max(1, min(config.class_num, kmeans_emb_for_loss_detached.shape[0]))
            
            if n_clusters_for_kmeans < 2:
                if kmeans_emb_for_loss_detached.shape[0] == 0:
                    cluster_labels_np_for_losses = np.array([], dtype=int)
                else:
                    cluster_labels_np_for_losses = np.zeros(kmeans_emb_for_loss_detached.shape[0], dtype=int)
                    if n_clusters_for_kmeans == 0 and kmeans_emb_for_loss_detached.shape[0] > 0:
                        n_clusters_for_kmeans = 1
            else:
                n_init_val = config.kmeans_n_init if hasattr(config, 'kmeans_n_init') else 'auto'
                if n_init_val != 'auto':
                    try:
                        n_init_val = int(n_init_val)
                    except ValueError:
                        print(f"Warning: kmeans_n_init ('{config.kmeans_n_init}') is not 'auto' or an integer. Defaulting n_init to 10 for KMeans.")
                        n_init_val = 10
                
                kmeans_for_losses = KMeans(n_clusters=n_clusters_for_kmeans, n_init=n_init_val, random_state=config.seed).fit(kmeans_emb_for_loss_detached)
                cluster_labels_np_for_losses = kmeans_for_losses.labels_
        
        if cluster_labels_np_for_losses.size > 0:
            cluster_labels_for_losses = torch.tensor(cluster_labels_np_for_losses, device=emb_real.device, dtype=torch.long)

    zinb_loss = ZINB(pi_real, theta=disp_real, ridge_lambda=config.zinb_ridge_lambda).loss(features, mean_real, mean=True)
    smooth_loss = smoothness_loss_calc(emb_real, graph_nei, cluster_labels_for_losses)
    dcir_loss_val = dicr_loss(emb1_real, emb2_real)

    cluster_loss = torch.tensor(0.0, device=emb_real.device)
    if config.cluster_center_loss_weight > 0 and cluster_labels_for_losses is not None and n_clusters_for_kmeans > 0:
        cluster_centers_cc = calculate_cluster_centers(emb_real, cluster_labels_for_losses, n_clusters_for_kmeans)
        cluster_loss = cluster_center_loss(emb_real, cluster_labels_for_losses, cluster_centers_cc)
    elif config.cluster_center_loss_weight > 0:
        pass

    total_loss = (config.alpha * zinb_loss + 
              config.smoothness_weight * smooth_loss +
              config.dcir_loss_weight * dcir_loss_val +
              config.cluster_center_loss_weight * cluster_loss)
    
    total_loss.backward()
    optimizer.step()
    
    emb_np_real = pd.DataFrame(emb_real.cpu().detach().numpy()).fillna(0).values
    mean_np_real = pd.DataFrame(mean_real.cpu().detach().numpy()).fillna(0).values

    return emb_np_real, mean_np_real, zinb_loss, smooth_loss, dcir_loss_val, cluster_loss, loss_D, total_loss


if __name__ == "__main__":
    parse = argparse.ArgumentParser()
    datasets = ['151673']
    
    for i in range(len(datasets)):
        dataset = datasets[i]
        config_file = './config/DLPFC.ini'
        print(f"Processing dataset: {dataset}")
        
        adata = None # Initialize adata to None
        try:
            adata, features_loaded, labels_loaded, fadj_loaded, sadj_loaded, graph_nei_loaded, graph_neg_loaded = load_data(dataset)
        except FileNotFoundError as fe:
            print(f"Dataset {dataset} not found. Error: {fe}. Skipping this dataset.")
            continue 
        except Exception as ex:
            print(f"Error loading dataset {dataset}: {ex}. Skipping this dataset.")
            import traceback
            traceback.print_exc()
            continue

        # All subsequent processing for the dataset happens here, outside the initial try-except for data loading
        globals()['features'] = features_loaded
        globals()['sadj'] = sadj_loaded
        globals()['fadj'] = fadj_loaded
        globals()['graph_nei'] = graph_nei_loaded
        globals()['graph_neg'] = graph_neg_loaded
        globals()['config'] = Config(config_file, dataset_id=dataset)
        print(adata)

        savepath = './result/DLPFC/' + dataset + '/'
        if not os.path.exists(savepath):
            os.makedirs(savepath, exist_ok=True)
        title = "Manual annotation (slice #" + dataset + ")"

        cuda = not config.no_cuda and torch.cuda.is_available()
        use_seed = not config.no_seed
        
        if not hasattr(config, 'zinb_ridge_lambda'):
            config.zinb_ridge_lambda = 0
        if not hasattr(config, 'kmeans_n_init'):
            config.kmeans_n_init = 'auto'

        _, ground = np.unique(np.array(labels_loaded, dtype=str), return_inverse=True)
        ground = torch.LongTensor(ground)
        config.n = len(ground)
        config.class_num = len(ground.unique())

        config.epochs = config.epochs + 1

        if cuda:
            features = features.cuda()
            sadj = sadj.cuda()
            fadj = fadj.cuda()
            graph_nei = graph_nei.cuda()
            graph_neg = graph_neg.cuda()

        np.random.seed(config.seed)
        torch.cuda.manual_seed(config.seed)
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        os.environ['PYTHONHASHSEED'] = str(config.seed)
        if not config.no_cuda and torch.cuda.is_available():
            torch.cuda.manual_seed(config.seed)
            torch.cuda.manual_seed_all(config.seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = True
        print(dataset, ' ', config.lr, ' ', config.alpha)
        globals()['model'] = MAFN(nfeat=config.fdim, nhid1=config.nhid1, nhid2=config.nhid2, dropout=config.dropout)

        globals()['optimizer'] = optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

        if cuda:
            model.cuda()

        best_ari = 0
        best_nmi = 0
        best_epoch = 0
        best_emb = None
        best_pred_labels = np.array([], dtype=int) 
        best_mean_imputed = None 
        
        for epoch in range(1, config.epochs):
            emb_epoch, mean_epoch, zinb_loss_epoch, smooth_loss_epoch, dcir_loss_epoch, cluster_loss_epoch, loss_D_epoch, total_loss_epoch = train()
            
            ari_epoch = 0.0
            nmi_epoch = 0.0
            
            if emb_epoch.shape[0] > 0:
                n_clusters_eval = max(1, min(config.class_num, emb_epoch.shape[0]))
                
                if n_clusters_eval < 2 and emb_epoch.shape[0] > 0:
                    print(f"Warning: KMeans for eval running with n_clusters={n_clusters_eval} for epoch {epoch} of dataset {dataset}")

                if emb_epoch.shape[0] < n_clusters_eval:
                    print(f"Warning: Not enough samples ({emb_epoch.shape[0]}) for {n_clusters_eval} clusters during eval epoch {epoch} of dataset {dataset}. ARI/NMI will be 0.")
                    pred_labels_epoch = np.zeros(emb_epoch.shape[0], dtype=int)

                elif emb_epoch.shape[0] == 0:
                    pred_labels_epoch = np.array([], dtype=int)
                else:
                    current_n_init_eval_k = config.kmeans_n_init if hasattr(config, 'kmeans_n_init') else 'auto'
                    if isinstance(current_n_init_eval_k, str) and current_n_init_eval_k.lower() != 'auto':
                        try: current_n_init_eval_k = int(current_n_init_eval_k)
                        except ValueError: current_n_init_eval_k = 10
                    elif not isinstance(current_n_init_eval_k, (int, str)): current_n_init_eval_k = 10
                    kmeans = KMeans(n_clusters=n_clusters_eval, random_state=config.seed, n_init=current_n_init_eval_k)
                    pred_labels_epoch = kmeans.fit_predict(emb_epoch)

                if ground.shape[0] == pred_labels_epoch.shape[0] and pred_labels_epoch.size > 0:
                    try:
                        ari_epoch = adjusted_rand_score(ground.cpu().numpy(), pred_labels_epoch)
                        nmi_epoch = normalized_mutual_info_score(ground.cpu().numpy(), pred_labels_epoch, average_method='arithmetic')
                        if ari_epoch > best_ari:
                            best_ari = ari_epoch
                            best_nmi = nmi_epoch
                            best_epoch = epoch
                            best_emb = emb_epoch
                            best_pred_labels = pred_labels_epoch
                            best_mean_imputed = mean_epoch 
                    except ValueError as ve:
                        print(f"Skipping metrics calculation for epoch {epoch} due to ValueError: {ve}")

            if epoch % config.log_interval == 0:
                print(f'Epoch: {epoch:04d}', f'ZINB_loss: {zinb_loss_epoch.item():.4f}', f'Smooth_loss: {smooth_loss_epoch.item():.4f}', f'DICR_loss: {dcir_loss_epoch.item():.4f}', f'Cluster_loss: {cluster_loss_epoch.item():.4f}', f'Total_loss: {total_loss_epoch.item():.4f}')

        if best_mean_imputed is None and 'mean_epoch' in locals():
            best_mean_imputed = mean_epoch
            if best_emb is None and 'emb_epoch' in locals(): 
                best_emb = emb_epoch
                if 'pred_labels_epoch' in locals(): 
                     best_pred_labels = pred_labels_epoch

        print("Optimization Finished!")
        print(f"Best Epoch: {best_epoch}, Best ARI: {best_ari:.4f}, NMI at Best ARI: {best_nmi:.4f}")

        results_dir_dataset = savepath 
        plot_output_dir = os.path.join(results_dir_dataset, "visualizations") 
        os.makedirs(plot_output_dir, exist_ok=True)
        method_name_viz = "MAFN_DLPFC" 

        if best_emb is not None:
            emb_csv_path = os.path.join(results_dir_dataset, f"{dataset}_MAFN_DLPFC_best_emb.csv")
            pd.DataFrame(best_emb).to_csv(emb_csv_path, index=False)
            print(f"Best embedding for {dataset} saved to {emb_csv_path}")

            adata.obsm['X_MAFN_best_embedding'] = best_emb
            if best_pred_labels.size > 0:
                adata.obs['MAFN_best_predicted_labels'] = pd.Categorical(best_pred_labels.astype(str))
                adata.obs[method_name_viz] = pd.Categorical(best_pred_labels.astype(str)) 
            else:
                print("Warning: best_pred_labels is empty, not adding to adata.obs for MAFN_best_predicted_labels.")
                if method_name_viz not in adata.obs:
                     adata.obs[method_name_viz] = pd.Categorical(["Unknown"] * adata.n_obs) # Ensure column exists for violin plot
                     print(f"Created placeholder adata.obs[{method_name_viz}] for violin plots.")

            print(f"Calculating UMAP on adata for dataset {dataset} using 'X_MAFN_best_embedding'...")
            sc.pp.neighbors(adata, use_rep='X_MAFN_best_embedding', random_state=config.seed)
            sc.tl.umap(adata, random_state=config.seed) 
            print(f"UMAP coordinates added to adata.obsm['X_umap'] for dataset {dataset}")
            
            method_results_for_viz = { f"{method_name_viz}_original_ari": best_ari, f"{method_name_viz}_original_nmi": best_nmi }
            has_true_labels_viz = False  # 设置为False，只使用预测标签进行可视化

            print(f"Calling generate_visualizations for dataset {dataset} with method {method_name_viz}...")
            generate_visualizations(adata, method_name_viz, method_results_for_viz, has_true_labels_viz, plot_output_dir)
            print("General visualizations completed.")
        else:
            print(f"No best embedding found for dataset {dataset} to save or visualize.")
            if method_name_viz not in adata.obs: # Still need this for violin if best_emb is None
                adata.obs[method_name_viz] = pd.Categorical(["Unknown"] * adata.n_obs)
                print(f"Warning: best_emb is None. Created placeholder adata.obs[{method_name_viz}] for violin plots.")
        
        final_adata_path = os.path.join(savepath, f"adata_results_{dataset}_DLPFC.h5ad")
        try:
            adata.write_h5ad(final_adata_path)
            print(f"Final AnnData object for {dataset} saved to {final_adata_path}")
        except Exception as e:
            print(f"Error saving final AnnData for {dataset}: {e}")

        if best_mean_imputed is not None and adata is not None:
            print(f"Adding best imputed mean to adata.layers['MAFN_imputed'] for dataset {dataset}...")
            adata.layers['MAFN_imputed'] = best_mean_imputed

            marker_genes = ['ADCYAP1', 'HPCA', 'MBP', 'PLP1', 'PCP4', 'SLC17A7']
            actual_marker_genes = [gene for gene in marker_genes if gene in adata.var_names]
            if not actual_marker_genes:
                print(f"Warning: None of the placeholder marker genes were found...")
                if len(adata.var_names) > 2:
                    actual_marker_genes = list(adata.var_names[:3]) 
                    print(f"Using fallback marker genes: {actual_marker_genes}")
                else:
                    print("Not enough genes... skipping violin plots.")
            
            if actual_marker_genes:
                spatial_plots_dir = os.path.join(plot_output_dir, "spatial_gene_expression")
                os.makedirs(spatial_plots_dir, exist_ok=True)
                print(f"Selected marker genes for violin plots: {actual_marker_genes}")
                
                # === Stacked Violin Plots ===
                print(f"为RAW和MAFN-imputed表达生成堆叠小提琴图 (分组依据: {method_name_viz})...")
                groupby_key_violin_original = method_name_viz 
                
                # Check if the original groupby key exists and is usable
                if groupby_key_violin_original not in adata.obs or adata.obs[groupby_key_violin_original].isnull().all() or adata.obs[groupby_key_violin_original].nunique() == 0:
                     print(f"警告: 分组键 '{groupby_key_violin_original}' 不在 adata.obs 中, 全为空或无变化。尝试 'MAFN_best_predicted_labels'。")
                     groupby_key_violin_original = 'MAFN_best_predicted_labels'
                     if groupby_key_violin_original not in adata.obs or adata.obs[groupby_key_violin_original].isnull().all() or adata.obs[groupby_key_violin_original].nunique() == 0:
                          print(f"警告: '{groupby_key_violin_original}' 也不可用。无法生成有意义的分组小提琴图。")
                          # Skip violin plots if no valid grouping key
                          actual_marker_genes = [] # This will skip the plotting loops below
                
                if actual_marker_genes: # Proceed only if we have genes AND a valid grouping key indirectly
                    custom_labels_map = {
                        "0": "Layer1", "1": "Layer2", "2": "Layer3", "3": "Layer4", 
                        "4": "Layer5", "5": "Layer6", "6": "WM", "7": "WM" 
                        # Add more mappings if your labels go beyond 7, or adjust as needed
                    }
                    # Define the desired order of categories for the plot
                    # Ensure all actual unique mapped labels are included in the desired_order list
                    # First, get all unique original labels from the chosen groupby column
                    unique_original_labels = adata.obs[groupby_key_violin_original].astype(str).unique()
                    mapped_labels_for_ordering = [custom_labels_map.get(lbl, lbl) for lbl in unique_original_labels]
                    
                    # Create a sensible order: LayerX first, then others like WM
                    desired_order = []
                    layers = sorted([lbl for lbl in set(mapped_labels_for_ordering) if lbl.startswith("Layer")], key=lambda x: int(x[5:]))
                    desired_order.extend(layers)
                    other_labels = sorted([lbl for lbl in set(mapped_labels_for_ordering) if not lbl.startswith("Layer")]) # e.g., WM
                    desired_order.extend(other_labels)
                    # Remove duplicates if any mapping resulted in same label, while preserving order
                    final_ordered_categories = list(dict.fromkeys(desired_order))

                    temp_groupby_col_name = f"{groupby_key_violin_original}_viz_labels"
                    adata.obs[temp_groupby_col_name] = adata.obs[groupby_key_violin_original].astype(str).map(custom_labels_map)
                    # If any original label was not in custom_labels_map, it will be NaN. Fill with original.
                    adata.obs[temp_groupby_col_name] = adata.obs[temp_groupby_col_name].fillna(adata.obs[groupby_key_violin_original].astype(str))
                    adata.obs[temp_groupby_col_name] = pd.Categorical(adata.obs[temp_groupby_col_name], categories=final_ordered_categories, ordered=True)
                    
                    print(f"Using custom X-axis labels in order: {final_ordered_categories} for groupby column '{temp_groupby_col_name}'")

                    plot_params_violin = {
                        'var_names': actual_marker_genes,
                        'groupby': temp_groupby_col_name,
                        'show': False,
                        'standard_scale': 'var',
                        'figsize': (max(5, len(final_ordered_categories) * 1.2), max(4, len(actual_marker_genes) * 0.8)) # Adjust size
                    }

                    # RAW Stacked Violin Plot
                    save_suffix_raw_violin = f"_{dataset}_raw_stacked_violin.png"
                    try:
                        print(f"  生成 RAW 堆叠小提琴图...")
                        sc.pl.stacked_violin(adata, **plot_params_violin, save=save_suffix_raw_violin, title='RAW Marker Gene Expression')
                        raw_violin_src_path = f"./figures/stacked_violin{save_suffix_raw_violin}"
                        raw_violin_dst_path = os.path.join(spatial_plots_dir, f"{dataset}_MAFN_RAW_stacked_violin.png")
                        if os.path.exists(raw_violin_src_path):
                            os.rename(raw_violin_src_path, raw_violin_dst_path)
                            print(f"    RAW 堆叠小提琴图保存至: {raw_violin_dst_path}")
                        else:
                            print(f"    警告: 未找到预期的RAW堆叠小提琴图文件: {raw_violin_src_path}")
                    except Exception as e:
                        print(f"    生成RAW堆叠小提琴图时出错: {e}"); import traceback; traceback.print_exc()

                    # MAFN Imputed Stacked Violin Plot
                    save_suffix_imputed_violin = f"_{dataset}_mafn_imputed_stacked_violin.png"
                    try:
                        print(f"  生成 MAFN-imputed 堆叠小提琴图...")
                        sc.pl.stacked_violin(adata, **plot_params_violin, layer='MAFN_imputed', save=save_suffix_imputed_violin, title='MAFN Imputed Marker Gene Expression')
                        imputed_violin_src_path = f"./figures/stacked_violin{save_suffix_imputed_violin}"
                        imputed_violin_dst_path = os.path.join(spatial_plots_dir, f"{dataset}_MAFN_IMPUTED_stacked_violin.png")
                        if os.path.exists(imputed_violin_src_path):
                            os.rename(imputed_violin_src_path, imputed_violin_dst_path)
                            print(f"    MAFN imputed 堆叠小提琴图保存至: {imputed_violin_dst_path}")
                        else:
                            print(f"    警告: 未找到预期的MAFN imputed堆叠小提琴图文件: {imputed_violin_src_path}")
                    except Exception as e:
                        print(f"    生成MAFN imputed堆叠小提琴图时出错: {e}"); import traceback; traceback.print_exc()
                    
                    if temp_groupby_col_name in adata.obs:
                        del adata.obs[temp_groupby_col_name]

                    if 'spatial_original_backup' in adata.obsm: 
                        adata.obsm['spatial'] = adata.obsm.pop('spatial_original_backup')
            else: 
                print(f"Skipping gene expression visualization due to no valid marker genes or grouping key.")
        else: 
            print(f"Skipping imputed mean storage and visualization as best_mean_imputed or adata is None for dataset {dataset}.")
        
        plt.close('all')