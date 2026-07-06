import scipy.sparse as sp
import sklearn
import torch
from sklearn.decomposition import PCA
from sklearn.neighbors import kneighbors_graph
import numpy as np
import pandas as pd
import scanpy as sc
import torch.nn.functional as F
import matplotlib.pyplot as plt
import os

EPS = 1e-15

def cosine_similarity(emb):
    """Compute cosine similarity matrix for embeddings."""
    mat = torch.matmul(emb, emb.T)
    norm = torch.norm(emb, p=2, dim=1).reshape((emb.shape[0], 1))
    mat = torch.div(mat, torch.matmul(norm, norm.T))
    if torch.any(torch.isnan(mat)):
        mat = _nan2zero(mat)
    mat = mat - torch.diag_embed(torch.diag(mat))
    return mat

def off_diagonal(x):
    """Return a flattened view of the off-diagonal elements of a square matrix."""
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

def cross_correlation(Z_v1, Z_v2):
    """Compute cross-correlation matrix between two sets of normalized embeddings."""
    return torch.mm(F.normalize(Z_v1, dim=1), F.normalize(Z_v2, dim=1).t())

def correlation_reduction_loss(S):
    """Compute correlation reduction loss for a square matrix S."""
    return torch.diagonal(S).add(-1).pow(2).mean() + off_diagonal(S).pow(2).mean()

def dicr_loss(com1,com2):
    """Compute Decorrelation and Instance-wise Correlation Reduction loss."""
    S_F_ae = cross_correlation(com1.t(), com2.t())
    L_F_ae = correlation_reduction_loss(S_F_ae)
    loss_dicr =  L_F_ae
    return loss_dicr

def spatial_construct_graph1(adata, radius=150):
    """Construct spatial neighborhood graph based on physical coordinates."""
    coor = pd.DataFrame(adata.obsm['spatial'])
    coor.index = adata.obs.index
    coor.columns = ['imagerow', 'imagecol']
    A_np = np.zeros((coor.shape[0],coor.shape[0]))
    nbrs = sklearn.neighbors.NearestNeighbors(radius=radius).fit(coor)
    distances, indices = nbrs.radius_neighbors(coor, return_distance=True)
    for it in range(indices.shape[0]):
        A_np[[it] * indices[it].shape[0], indices[it]]=1
    print('The graph contains %d edges, %d cells.' % (sum(sum(A_np)), adata.n_obs))
    print('%.4f neighbors per cell on average.' % (sum(sum(A_np)) / adata.n_obs))
    graph_nei = torch.from_numpy(A_np)
    graph_neg = torch.ones(coor.shape[0],coor.shape[0]) - graph_nei
    sadj = sp.coo_matrix(A_np, dtype=np.float32)
    sadj = sadj + sadj.T.multiply(sadj.T > sadj) - sadj.multiply(sadj.T > sadj)
    return sadj, graph_nei, graph_neg

def features_construct_graph(features_input, k=15, pca_dim=None, mode="connectivity", metric="cosine"):
    """Construct feature similarity graph using k-nearest neighbors."""
    print("Constructing feature graph...")
    processed_features = features_input
    if pca_dim is not None:
        if isinstance(features_input, torch.Tensor):
            features_np = features_input.cpu().numpy()
        else:
            features_np = features_input
        features_pca = dopca(features_np, dim=pca_dim)
        processed_features = features_pca
    
    # Using k instead of k+1 as include_self=False is default for kneighbors_graph in recent sklearn, 
    # but MAFN original used k+1 and include_self=True and then removed diagonal.
    # To maintain original logic with include_self=True explicitly:
    A_np = kneighbors_graph(processed_features, k + 1, mode=mode, metric=metric, include_self=True)
    A_np = A_np.toarray()
    np.fill_diagonal(A_np, 0) # Efficient way to remove self-loops
    fadj = sp.coo_matrix(A_np, dtype=np.float32)
    # Symmetrize the graph
    fadj = fadj + fadj.T.multiply(fadj.T > fadj) - fadj.multiply(fadj.T > fadj)
    print("Feature graph constructed.")
    return fadj

def mclust_R(adata, num_cluster, modelNames='EEE', used_obsm='emb', random_seed=2020):
    """Perform mclust clustering using Rpy2."""
    np.random.seed(random_seed)
    import rpy2.robjects as robjects
    robjects.r.library("mclust")
    import rpy2.robjects.numpy2ri
    rpy2.robjects.numpy2ri.activate()
    r_random_seed = robjects.r['set.seed']
    r_random_seed(random_seed)
    rmclust = robjects.r['Mclust']
    res = rmclust(rpy2.robjects.numpy2ri.numpy2rpy(adata.obsm[used_obsm]), num_cluster, modelNames)
    mclust_res = np.array(res[-2])
    adata.obs['mclust'] = mclust_res
    adata.obs['mclust'] = adata.obs['mclust'].astype('int').astype('category')
    return adata

def dopca(data, dim=50):
    """Perform PCA on the data."""
    return PCA(n_components=dim).fit_transform(data)

def _nan2zero(x):
    """Replace NaN with zero."""
    return torch.where(torch.isnan(x), torch.zeros_like(x), x)

def _nan2inf(x):
    """Replace NaN with Inf."""
    return torch.where(torch.isnan(x), torch.zeros_like(x) + float('inf'), x) # Use float('inf') for clarity

def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)

def normalize_sparse_matrix(mx):
    """Row-normalize sparse matrix."""
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx

class NB(object):
    """Negative Binomial distribution."""
    def __init__(self, theta=None, scale_factor=1.0):
        super(NB, self).__init__()
        self.eps = EPS # Use global EPS
        self.scale_factor = scale_factor
        self.theta = theta

    def loss(self, y_true, y_pred, mean=True):
        y_pred = y_pred * self.scale_factor
        # Ensure theta is a tensor for torch.minimum
        if not isinstance(self.theta, torch.Tensor):
            theta_tensor = torch.tensor(self.theta if self.theta is not None else 1e6, device=y_pred.device)
        else:
            theta_tensor = self.theta
        theta = torch.minimum(theta_tensor, torch.tensor(1e6, device=y_pred.device))
        
        t1 = torch.lgamma(theta + self.eps) + torch.lgamma(y_true + 1.0) - torch.lgamma(y_true + theta + self.eps)
        t2 = (theta + y_true) * torch.log(1.0 + (y_pred / (theta + self.eps))) + (
                y_true * (torch.log(theta + self.eps) - torch.log(y_pred + self.eps)))
        final = t1 + t2
        final = _nan2inf(final)
        if mean:
            final = torch.mean(final)
        return final

class ZINB(NB):
    """Zero-Inflated Negative Binomial distribution."""
    def __init__(self, pi, ridge_lambda=0.0, **kwargs):
        super().__init__(**kwargs)
        self.pi = pi
        self.ridge_lambda = ridge_lambda

    def loss(self, y_true, y_pred, mean=True):
        scale_factor = self.scale_factor
        eps = self.eps # Use global EPS
        # 处理散度参数 theta
        # theta 是负二项分布的散度参数 (r 或 alpha 的倒数，取决于参数化方式)
        # 确保 theta 是一个张量，并且设定一个上限 1e6，防止过大导致数值问题
        if not isinstance(self.theta, torch.Tensor):
            theta_tensor = torch.tensor(self.theta if self.theta is not None else 1e6, device=y_pred.device)
            # 如果 self.theta 不是张量 (可能是一个Python标量或None)，将其转换为张量
            # 如果 self.theta 为 None，则使用一个很大的默认值 (1e6)，这近似于泊松分布
        else:
            theta_tensor = self.theta
        # 将 theta 的值限制在 1e6 以内
        theta = torch.minimum(theta_tensor, torch.tensor(1e6, device=y_pred.device))
        # --- 计算非零情况下的损失 (NB Case) ---
        # 如果观测值 y_true 不是来自"结构性零"，那么它必须来自负二项分布。
        # 这部分的概率是 (1 - pi) * P_NB(y_true | y_pred, theta)
        # 其负对数似然是 -log(P_NB(y_true | y_pred, theta)) - log(1 - pi)
        # super().loss(y_true, y_pred, mean=False) 计算的是 -log(P_NB(y_true | y_pred, theta))
        nb_case = super().loss(y_true, y_pred, mean=False) - torch.log(1.0 - self.pi + eps)
         # 对 y_pred 进行缩放，用于计算 P_NB(Y=0)
        # 使用不同的变量名以避免与传递给 super().loss 的 y_pred 混淆
        y_pred_scaled = y_pred * scale_factor # Use a different variable to avoid confusion with y_pred passed to super().loss
        
        # --- 计算零情况下的损失 (Zero Case) ---
        # 如果观测值 y_true 是零，它可能是一个"结构性零"（概率 pi），
        # 或者是一个来自负二项分布的"采样零"（概率 (1-pi) * P_NB(Y=0 | y_pred_scaled, theta)）。
        # P_NB(Y=0 | mu, theta) = (theta / (theta + mu))^theta
        zero_nb = torch.pow(theta / (theta + y_pred_scaled + eps), theta)
        # P(Y=0) = pi + (1-pi) * P_NB(Y=0 | y_pred_scaled, theta)
        # zero_case 是 P(Y=0) 的负对数似然：-log(pi + (1-pi) * zero_nb)
        zero_case = -torch.log(self.pi + ((1.0 - self.pi) * zero_nb) + eps)
        # --- 根据 y_true 的值选择合适的损失 ---
        # torch.lt(y_true, 1e-8) 判断 y_true 是否接近零 (小于 1e-8)
        # 如果 y_true 接近零，则使用 zero_case；否则，使用 nb_case。
        result = torch.where(torch.lt(y_true, 1e-8), zero_case, nb_case)
        # --- 应用岭回归正则化 ---
        if self.ridge_lambda > 0:
            ridge = self.ridge_lambda * torch.square(self.pi)
            result += ridge
        # --- 计算均值 (如果需要) ---
        if mean:
            result = torch.mean(result)
        # --- 处理 NaN 值 ---
        # 将结果中的 NaN (Not a Number) 替换为无穷大 (inf)
        # 这是一个自定义函数或者 PyTorch 内置函数，确保损失值是有效的。
        result = _nan2inf(result)
        return result

def calculate_cluster_centers(emb, cluster_labels, num_clusters):
    """Calculate cluster centers by summing embeddings in each cluster."""
    device = emb.device
    cluster_centers = torch.zeros(num_clusters, emb.size(1), device=device)
    for i in range(num_clusters):
        mask = (cluster_labels == i)
        if mask.sum() > 0:
            cluster_centers[i] = emb[mask].mean(dim=0)
    return cluster_centers

def cluster_center_loss(emb, cluster_labels, cluster_centers):
    """Compute cluster center loss (intra-cluster similarity and inter-cluster dissimilarity)."""
    device = emb.device
    num_samples = emb.shape[0]
    num_clusters = cluster_centers.shape[0]
    
    if num_samples == 0 or num_clusters == 0:
        return torch.tensor(0.0, device=device)
    
    emb_norm = F.normalize(emb, p=2, dim=1)
    centers_norm = F.normalize(cluster_centers, p=2, dim=1)
    
    # Ensure cluster_labels are valid indices for centers_norm
    if cluster_labels.max() >= num_clusters:
        # This case should ideally not happen if num_clusters is derived correctly
        print(f"Warning: Max cluster_label ({cluster_labels.max()}) is out of bounds for num_clusters ({num_clusters}). Skipping cluster_center_loss.")
        return torch.tensor(0.0, device=device)
        
    assigned_centers_norm = centers_norm[cluster_labels]
    sim_to_own_center = (emb_norm * assigned_centers_norm).sum(dim=1)
    loss_intra = (1 - sim_to_own_center).mean()
    
    loss_inter = torch.tensor(0.0, device=device)
    if num_clusters > 1:
        # Create a mask for upper triangle excluding diagonal
        triu_mask = torch.triu(torch.ones_like(torch.empty(num_clusters, num_clusters)), diagonal=1).bool()
        center_sim_matrix = torch.matmul(centers_norm, centers_norm.T)
        # Apply mask to get unique inter-cluster similarities
        inter_cluster_sim = center_sim_matrix[triu_mask]
        if inter_cluster_sim.numel() > 0:
             loss_inter = inter_cluster_sim.mean()
        # No else needed, loss_inter is already 0.0
            
    total_loss = loss_intra + loss_inter # Maximize intra, minimize inter (by maximizing 1-sim_intra and sim_inter)
    return total_loss

def generate_visualizations(adata, method, method_results, has_true_labels, output_dir):
    """
    为指定的聚类方法生成可视化结果 (只使用预测标签着色)
    """
    results = {}
    try:
        print(f"\\n为{method}聚类方法生成可视化结果...")

        original_key = method
        color_list = []
        title_list = []

        # 只使用原始预测标签进行可视化
        if original_key not in adata.obs.columns:
            print(f"警告: 预测标签列 '{original_key}' 不在adata.obs中，跳过可视化。")
            return {"general_error": f"预测标签列 '{original_key}' 不存在"}
        
        color_list.append(original_key)
        original_ari = method_results.get(f"{original_key}_original_ari", 'N/A')
        original_title = f"{method.capitalize()}预测" + (f" (ARI: {original_ari:.4f})" if isinstance(original_ari, float) else "")
        title_list.append(original_title)

        sc.settings.figdir = output_dir
        sc.settings.file_format_figs = 'pdf' # Explicitly set file format to PDF
        sc.settings.set_figure_params(dpi_save=600) # Set default dpi for saving

        # --- 空间分布图 ---
        # 检查是否有有效的 hires 图像
        spatial_info_key = list(adata.uns.get('spatial', {}).keys())[0] if adata.uns.get('spatial') else None
        hires_img_available = False
        if spatial_info_key and 'hires' in adata.uns['spatial'].get(spatial_info_key, {}).get('images', {}):
            hires_img_available = True
            
        if hires_img_available:
            try:
                print(f"生成{method}的空间分布图（使用预测标签着色）...")
                sc.pl.spatial(
                    adata, img_key="hires", color=color_list, title=title_list,
                    show=False, save=f"_{method}_spatial_predictions.pdf"
                )
                results["spatial"] = f"空间分布图已保存为 {method}_spatial_predictions.pdf"
            except Exception as e:
                results["spatial_error"] = f"生成{method}的空间分布图时出错: {e}"
        else:
            print("警告: 未找到有效的'hires'图像信息，跳过空间分布图生成。")
            results["spatial_error"] = "未找到有效的'hires'图像信息"

        # --- UMAP图 ---
        if 'X_umap' in adata.obsm:
           try:
               print(f"生成{method}的UMAP图（使用预测标签着色）...")
               sc.pl.umap(
                   adata, color=color_list, title=title_list,
                   show=False, save=f"_{method}_umap_predictions.pdf"
               )
               results["umap"] = f"UMAP图已保存为 {method}_umap_predictions.pdf"
           except Exception as e:
               results["umap_error"] = f"生成{method}的UMAP图时出错: {e}"
        else:
            print("警告: 未找到UMAP坐标 (adata.obsm['X_umap'])，跳过UMAP图生成。")
            results["umap_error"] = "未找到UMAP坐标"

        return results
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"general_error": f"生成{method}可视化时出错: {e}"}

def smoothness_loss_calc(emb, graph_nei, cluster_labels=None):
    """
    Smoothness loss (Laplacian regularization).
    如果提供了cluster_labels，则只对属于相同类别的邻接节点进行拉近操作。
    
    Parameters:
    - emb: 节点嵌入
    - graph_nei: 邻接矩阵
    - cluster_labels: 聚类标签张量，如果为None则使用原始的平滑损失
    """
    loss_smooth = torch.tensor(0.0, device=emb.device)
    num_nodes = emb.shape[0]
    
    if num_nodes > 0 and graph_nei is not None and graph_nei.numel() > 0:
        graph_nei_float = graph_nei.to(emb.dtype) if graph_nei.dtype != emb.dtype else graph_nei
        
        # 如果提供了聚类标签，只考虑同类别的邻接节点
        if cluster_labels is not None and cluster_labels.numel() > 0:
            # 创建同类别掩码矩阵
            # same_cluster_mask[i,j] = 1 如果节点i和j属于同一类别，否则为0
            same_cluster_mask = (cluster_labels.unsqueeze(0) == cluster_labels.unsqueeze(1)).float()
            
            # 只保留同类别且相邻的节点对
            filtered_graph = graph_nei_float * same_cluster_mask
            
            # 重新计算度矩阵
            deg_matrix_diag = torch.sum(filtered_graph, dim=1)
            laplacian_matrix = torch.diag(deg_matrix_diag) - filtered_graph
        else:
            # 使用原始的拉普拉斯矩阵计算
            deg_matrix_diag = torch.sum(graph_nei_float, dim=1)
            laplacian_matrix = torch.diag(deg_matrix_diag) - graph_nei_float
        
        loss_smooth = torch.trace(torch.matmul(emb.T, torch.matmul(laplacian_matrix, emb)))
        loss_smooth = loss_smooth / (num_nodes + EPS)
    
    return loss_smooth