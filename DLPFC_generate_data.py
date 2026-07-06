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
    print("start select HVGs")
    sc.pp.filter_genes(adata, min_cells=100)
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=highly_genes)
    adata = adata[:, adata.var['highly_variable']].copy()
    adata.X = adata.X / np.sum(adata.X, axis=1).reshape(-1, 1) * 10000
    
    if sp.issparse(adata.X):
        if not isinstance(adata.X, (sp.csr_matrix, sp.csc_matrix)):
            adata.X = adata.X.tocsr()
            print("Converted adata.X to CSR format before scaling.")
            
    sc.pp.scale(adata, zero_center=False, max_value=10)
    return adata


def load_ST_file(dataset, highly_genes, k, radius):
    path = "../Datasets/DLPFC/" + dataset + "/"
    labels_path = path + "truth.txt"

    labels_df = pd.read_table(labels_path, sep='\t', header=None, names=['barcode', 'layer_guess_reordered'])
    labels_df_filtered = labels_df.dropna(subset=['layer_guess_reordered'])
    barcodes_with_valid_labels = labels_df_filtered['barcode'].unique().tolist()

    adata1 = sc.read_visium(path, count_file='filtered_feature_bc_matrix.h5', load_images=True)
    adata1.var_names_make_unique()

    common_barcodes = [bc for bc in adata1.obs.index if bc in barcodes_with_valid_labels]
    adata = adata1[common_barcodes, :].copy()

    aligned_labels = labels_df_filtered.set_index('barcode').loc[adata.obs.index, 'layer_guess_reordered']

    adata.obs['ground_truth'] = aligned_labels.astype(str).values
    
    ground = aligned_labels.copy()
    ground.replace('WM', '0', inplace=True)
    ground.replace('Layer1', '1', inplace=True)
    ground.replace('Layer2', '2', inplace=True)
    ground.replace('Layer3', '3', inplace=True)
    ground.replace('Layer4', '4', inplace=True)
    ground.replace('Layer5', '5', inplace=True)
    ground.replace('Layer6', '6', inplace=True)
    adata.obs['ground'] = ground.astype(str).values

    adata.var['gene_ids'] = adata1.var.loc[adata.var.index, 'gene_ids']
    adata.var['feature_types'] = adata1.var.loc[adata.var.index, 'feature_types']
    adata.var['genome'] = adata1.var.loc[adata.var.index, 'genome']
    
    adata.uns['spatial'] = adata1.uns['spatial']

    adata.var_names_make_unique()

    adata = normalize(adata, highly_genes=highly_genes)
    fadj = features_construct_graph(adata.X, k=k)
    sadj, graph_nei, graph_neg = spatial_construct_graph1(adata, radius=radius)

    adata.obsm["fadj"] = fadj
    adata.obsm["sadj"] = sadj
    adata.obsm["graph_nei"] = graph_nei.numpy()
    adata.obsm["graph_neg"] = graph_neg.numpy()
    adata.var_names_make_unique()
    return adata


if __name__ == "__main__":
    parse = argparse.ArgumentParser()
    datasets = ['151673']
    for i in range(len(datasets)):
        dataset = datasets[i]
        print(dataset)
        if not os.path.exists("../generate_data/DLPFC/"):
            os.makedirs("../generate_data/DLPFC/", exist_ok=True)
        savepath = "../generate_data/DLPFC/" + dataset + "/"
        config_file = './config/DLPFC.ini'
        if not os.path.exists(savepath):
            os.makedirs(savepath, exist_ok=True)

        config = Config(config_file)
        adata = load_ST_file(dataset, config.fdim, config.k, config.radius)
        print("saving")
        adata.write(savepath + 'MAFN.h5ad')
        print("done")
        print(adata.X)