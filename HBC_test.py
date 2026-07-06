from __future__ import division
from __future__ import print_function

import argparse
import os
import random # Added import for random module

# import matplotlib.pyplot as plt # Keep if plots are made, remove if not used
import pandas as pd
import torch
import torch.optim as optim
import torch.nn as nn
import numpy as np # Ensure numpy is imported, it's used for np.unique, np.array etc.
from sklearn import metrics
# from sklearn.preprocessing import normalize as sk_normalize # Not directly used in the DLPFC_test.py main logic
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
import scanpy as sc # For reading .h5ad
import scipy.sparse as sp # For sp.issparse, sp.eye etc. if used in utils
import scipy.cluster.hierarchy as sch # For hierarchical clustering
import matplotlib.pyplot as plt # Ensure matplotlib.pyplot is imported for plotting
import seaborn as sns # Added for creating split violin plots
from matplotlib.patches import ConnectionPatch, Path, PathPatch # For gene group brackets
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
from scipy.cluster.hierarchy import linkage, dendrogram, cut_tree
from mpl_toolkits.axes_grid1.axes_divider import make_axes_locatable

# Configure Scanpy settings early
# sc.settings.figdir = './figures/' # REMOVED: Set default figure directory for scanpy plotting - will provide full path to save argument instead

from config import Config # Will load HBC config if pointed to HBC.ini
from models import MAFN # 移除 Discriminator
# Ensure all necessary functions are imported from utils, or utils is generic
from utils import (
    normalize_sparse_matrix, 
    sparse_mx_to_torch_sparse_tensor, 
    ZINB, 
    smoothness_loss_calc,
    dicr_loss, 
    calculate_cluster_centers, 
    cluster_center_loss,
    generate_visualizations
    # Added random for reproducibility, ensure it's used if needed, or remove if not
    # Also, ensure all other necessary utils are listed if used by the MAFN model or loss calculations
) # Check if all these are used and correctly defined for HBC context


# Global variables for model, optimizers, features, adjs - to be set in main
# This is the style from DLPFC_test.py, though passing them as arguments to train() is cleaner
model = None
# discriminator = None # 移除判别器
optimizer = None
# optimizer_D = None # 移除判别器优化器
# adversarial_criterion = None # 移除对抗损失标准
features = None
sadj = None # Assuming sadj is spatial adjacency
fadj = None # Assuming fadj is feature adjacency (or could be a list of adjs)
graph_nei = None
graph_neg = None
config = None # Global config object
adata_global = None 
# labels_from_adata = None # Removed global labels_from_adata


def create_split_violin_plot(adata, genes, target_group, other_group_name, label_column, layer=None, save_path=None, title_prefix=""):
    """
    Create split violin plot with style consistent with test.py
    Left side shows target cell cluster, right side shows all other cells
    
    Parameters:
    - adata: AnnData object
    - genes: List of genes to plot
    - target_group: Target cell cluster name
    - other_group_name: Name for other cells group (for labeling)
    - label_column: Column name for grouping
    - layer: Data layer name (optional)
    - save_path: Save path
    - title_prefix: Title prefix
    """
    try:
        # Prepare data
        plot_data = []
        
        # Get expression data
        if layer and layer in adata.layers:
            expression_data = adata.layers[layer]
        else:
            expression_data = adata.X
            
        # Convert to dense matrix if sparse
        if sp.issparse(expression_data):
            expression_data = expression_data.toarray()
            
        # Collect data for each gene
        for gene in genes:
            if gene not in adata.var_names:
                print(f"  Warning: Gene {gene} not found in data, skipping")
                continue
                
            gene_idx = list(adata.var_names).index(gene)
            gene_expression = expression_data[:, gene_idx]
            
            # Target cell cluster expression data
            target_mask = adata.obs[label_column] == target_group
            target_expr = gene_expression[target_mask]
            
            # Other cells expression data
            other_mask = adata.obs[label_column] != target_group
            other_expr = gene_expression[other_mask]
            
            # Add to plot data
            for expr_val in target_expr:
                plot_data.append({
                    'category': gene,
                    'value': expr_val,
                    'group': 'A'  # Target group
                })
                
            for expr_val in other_expr:
                plot_data.append({
                    'category': gene,
                    'value': expr_val,
                    'group': 'B'  # Other group
                })
        
        if not plot_data:
            print(f"  No available gene data for split violin plot")
            return
            
        plot_df = pd.DataFrame(plot_data)
        
        # Color scheme consistent with test.py
        blue_color_img = '#3879A4'
        orange_color_img = '#E68B3A'
        palette_img = {'A': blue_color_img, 'B': orange_color_img}
        
        # Create figure
        n_genes = len(genes)
        fig, ax = plt.subplots(figsize=(9 if n_genes <= 5 else 2.2 * n_genes, 6))
        
        # Set white background
        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')
        
        # 1. Draw violin plot
        violin_parts = sns.violinplot(x='category', y='value', hue='group', data=plot_df,
                                      split=True, palette=palette_img, inner=None,
                                      linewidth=1, cut=0, scale="width", width=0.8, ax=ax)
        
        # Set violin outline to black
        for collection in violin_parts.collections:
            if isinstance(collection, plt.matplotlib.collections.PolyCollection):
                collection.set_edgecolor('black')
        
        # 3. Draw scatter plot (stripplot) to show data points
        sns.stripplot(x='category', y='value', hue='group', data=plot_df,
                      jitter=0.12, dodge=True, color='black',
                      size=1.3, alpha=0.5, zorder=3, ax=ax)
        
        # 4. Figure styling
        # Set Y-axis range and ticks
        y_max = plot_df['value'].max()
        y_min = plot_df['value'].min()
        y_range = y_max - y_min
        ax.set_ylim(y_min - 0.05 * y_range, y_max + 0.05 * y_range)
        
        # Set ticks
        ax.tick_params(axis='both', which='major', labelsize=10)
        
        # Set X-axis labels
        ax.set_xlabel('')
        ax.set_xticks(range(len(genes)))
        ax.set_xticklabels(genes, fontsize=12)
        
        # Y-axis label
        ax.set_ylabel('')
        
        # Remove legend
        if ax.get_legend():
            ax.get_legend().remove()
        
        # Keep all four sides of the frame (remove despine or set all to False)
        sns.despine(top=False, right=False, left=False, bottom=False, ax=ax)
        
        # Add overall title
        fig.suptitle(f'{title_prefix}Split Violin Plot: {target_group} vs {other_group_name}', 
                    fontsize=14, fontweight='bold', y=0.95)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.1, 
                       facecolor='white', edgecolor='none')
            print(f"  Split violin plot saved to: {save_path}")
        
        plt.close()
        
    except Exception as e:
        print(f"  Error generating split violin plot: {e}")
        import traceback
        traceback.print_exc()


def create_hierarchical_clustered_heatmap(
    data_matrix,  # 数据矩阵 (genes x samples)
    gene_names=None,  # 基因名称列表
    sample_names=None,  # 样本名称列表
    gene_group_dict=None,  # 基因分组字典 {'group_label': [gene_indices]}
    cluster_samples=True,  # 是否对样本进行聚类
    cluster_method='average',  # 聚类方法
    vmin=None,  # 热图最小值
    vmax=None,  # 热图最大值
    cmap='viridis',  # 颜色图谱
    sample_colors=None,  # 样本顶部注释颜色
    show_dendrogram=True,  # 是否显示树状图
    figsize=(4, 4),  # 图像大小 (修改：进一步调整默认尺寸，使其更窄更矮)
    save_path=None,  # 保存路径
    title=None,  # 图标题 (修改：默认为None，以去掉标题)
    sample_labels=None  # 样本类别标签，用于分组排序
):
    import matplotlib
    matplotlib.use('Agg')  # 使用非交互式后端
    import matplotlib.pyplot as plt
    import seaborn as sns
    import numpy as np
    import pandas as pd
    from scipy.cluster.hierarchy import linkage, dendrogram
    
    try:
        # 0. Initial Data Validation and Prep
        if data_matrix.size == 0:
            print("警告: data_matrix 为空，无法生成热图")
            return None
        data_matrix = np.nan_to_num(data_matrix, nan=0.0, posinf=0.0, neginf=0.0)
        n_genes, n_samples = data_matrix.shape

        if gene_names is None: gene_names = [f'Gene_{i}' for i in range(n_genes)]
        if sample_names is None: sample_names = [f'Sample_{i}' for i in range(n_samples)]
        gene_names = gene_names[:n_genes] if len(gene_names) > n_genes else gene_names + [f'Gene_{i}' for i in range(len(gene_names), n_genes)]
        sample_names = sample_names[:n_samples] if len(sample_names) > n_samples else sample_names + [f'Sample_{i}' for i in range(len(sample_names), n_samples)]

        # 1. Determine Final Sample Order (final_reordered_col_indices) and Linkage for Dendrogram
        actual_col_linkage_for_dendro = None
        final_reordered_col_indices = np.arange(n_samples) # Default: original order
        actual_dendro_labels = None # Labels for dendrogram leaves (e.g., category names)
        final_linkage_is_category_based = False

        original_sample_df_with_labels = pd.DataFrame({
            'sample_name': sample_names,
            'original_index': np.arange(n_samples)
        })
        if sample_labels is not None and len(sample_labels) == n_samples:
            original_sample_df_with_labels['sample_label'] = list(map(str, sample_labels))
        else:
            # If no sample_labels, this column won't be used for category logic
            original_sample_df_with_labels['sample_label'] = None # Explicitly None or some default
            sample_labels = None # Ensure it is None if not provided correctly

        if cluster_samples:
            if sample_labels is not None:
                print("尝试按类别聚合数据以进行列（类别）聚类...")
                # Ensure sample_label column exists and has valid data for aggregation
                unique_cat_names_for_agg = sorted(list(set(original_sample_df_with_labels['sample_label'].dropna())))

                if len(unique_cat_names_for_agg) > 1:
                    try:
                        aggregated_data_list = []
                        gene_idx_for_agg = pd.Index(gene_names) if gene_names and len(gene_names) == n_genes else pd.RangeIndex(n_genes)
                        for cat_name_str in unique_cat_names_for_agg:
                            # Filter based on non-null sample_label
                            samples_in_cat_df = original_sample_df_with_labels[original_sample_df_with_labels['sample_label'] == cat_name_str]
                            cat_sample_orig_indices = samples_in_cat_df['original_index'].values
                            if cat_sample_orig_indices.size == 0: continue
                            mean_expr_for_cat = data_matrix[:, cat_sample_orig_indices].mean(axis=1)
                            aggregated_data_list.append(pd.Series(mean_expr_for_cat, index=gene_idx_for_agg, name=cat_name_str))
                        
                        if not aggregated_data_list: raise ValueError("类别聚合后无数据")
                        aggregated_data_df = pd.concat(aggregated_data_list, axis=1).dropna(axis=0, how='all').dropna(axis=1, how='all')
                        if aggregated_data_df.empty or aggregated_data_df.shape[1] <= 1: raise ValueError("聚合矩阵为空或类别不足")
                        
                        print(f"聚合矩阵 (用于类别聚类): {aggregated_data_df.shape}")
                        category_linkage = linkage(aggregated_data_df.T, method=cluster_method, metric='euclidean')
                        temp_cat_dendro_data = dendrogram(category_linkage, no_plot=True)
                        ordered_cat_indices_in_agg_df = temp_cat_dendro_data['leaves']
                        
                        actual_col_linkage_for_dendro = category_linkage
                        actual_dendro_labels = [aggregated_data_df.columns[i] for i in ordered_cat_indices_in_agg_df]
                        final_linkage_is_category_based = True
                        
                        # Determine final_reordered_col_indices for individual samples based on this category order
                        temp_indices = []
                        # Sort samples within each category by name for consistent ordering
                        for cat_name_in_dendro_order in actual_dendro_labels: 
                            samples_in_cat = original_sample_df_with_labels[original_sample_df_with_labels['sample_label'] == cat_name_in_dendro_order].sort_values('sample_name')
                            temp_indices.extend(samples_in_cat['original_index'].tolist())
                        final_reordered_col_indices = np.array(temp_indices)
                        print(f"类别聚类 (用于树状图和主排序) 成功。聚类了 {len(actual_dendro_labels)} 个类别。")

                    except Exception as e_cat_cluster:
                        print(f"类别聚类失败: {e_cat_cluster}。将尝试样本级别聚类。")
                        final_linkage_is_category_based = False # Mark as failed
                        # Let the next block handle sample clustering.
                else:
                    print("类别数量不足 (>1)，无法进行类别聚类。将尝试样本级别聚类。")
                    final_linkage_is_category_based = False # Not enough categories

            # This block executes if: 
            # 1. sample_labels were not provided OR
            # 2. category clustering was not applicable (e.g., <=1 category, or sample_labels was None) OR
            # 3. category clustering was attempted but failed (final_linkage_is_category_based is False)
            if not final_linkage_is_category_based: 
                print("执行样本级别聚类...")
                try:
                    sample_col_linkage = linkage(pd.DataFrame(data_matrix).T, method=cluster_method, metric='euclidean')
                    actual_col_linkage_for_dendro = sample_col_linkage
                    dendro_data_samples = dendrogram(sample_col_linkage, no_plot=True)
                    final_reordered_col_indices = np.array(dendro_data_samples['leaves'])
                    actual_dendro_labels = None # No labels for sample dendrogram
                    final_linkage_is_category_based = False # Explicitly set this if we end up here
                    print("样本级别聚类 (用于树状图和主排序) 完成。")
                except Exception as e_sample_cluster:
                    print(f"样本级别聚类失败: {e_sample_cluster}。")
                    actual_col_linkage_for_dendro = None # No linkage if sample clustering also fails
                    # Fallback ordering if all clustering fails and cluster_samples was True
                    if sample_labels is not None:
                        print("所有聚类失败。按样本标签然后按名称排序。")
                        final_reordered_col_indices = original_sample_df_with_labels.sort_values(['sample_label', 'sample_name'])['original_index'].values
                    else:
                        print("所有聚类失败。使用原始样本顺序。")
                        final_reordered_col_indices = np.arange(n_samples) # Original order
        else: # cluster_samples is False
            print("未请求聚类 (cluster_samples=False)。")
            actual_col_linkage_for_dendro = None
            if sample_labels is not None:
                # Sort by label then name if no clustering
                final_reordered_col_indices = original_sample_df_with_labels[original_sample_df_with_labels['sample_label'].notna()].sort_values(['sample_label', 'sample_name'])['original_index'].values
                # Handle samples with no labels if any, append them at the end
                if original_sample_df_with_labels['sample_label'].isna().any():
                    no_label_indices = original_sample_df_with_labels[original_sample_df_with_labels['sample_label'].isna()].sort_values('sample_name')['original_index'].values
                    final_reordered_col_indices = np.concatenate([final_reordered_col_indices, no_label_indices])
                print("按样本标签然后按名称排序。")
            else:
                # final_reordered_col_indices remains np.arange(n_samples) - original order
                print("使用原始样本顺序。")

        # 2. Prepare Data and Annotations Based on Final Order
        reordered_sample_names_for_heatmap = [sample_names[i] for i in final_reordered_col_indices]
        # Ensure heatmap_data_for_plotting uses the correct indices from data_matrix
        heatmap_data_for_plotting = data_matrix[:, final_reordered_col_indices]
        # heatmap_df's columns should be the reordered sample names
        heatmap_df = pd.DataFrame(heatmap_data_for_plotting, index=gene_names, columns=reordered_sample_names_for_heatmap)
        
        # Row (gene) ordering - currently no row clustering, so original gene order
        reordered_gene_names = gene_names # or [gene_names[i] for i in reordered_row_indices] if row clustering was active
        # heatmap_df = heatmap_df.loc[reordered_gene_names, :] # Apply row order if needed

        col_annotation_colors_reordered = None
        if sample_colors is not None: # sample_colors are in original sample order
            col_annotation_colors_reordered = [sample_colors[i] for i in final_reordered_col_indices]

        # Prepare category_ranges for the top annotation bar (ax_category)
        # This must be based on final_reordered_col_indices and original_sample_df_with_labels
        category_ranges = {} # Key: unique_block_id, Value: (start_idx, end_idx, actual_block_label_str, numeric_text_label_for_block)
        unique_original_labels_in_final_order_for_palette = []
        label_to_numeric_text_map = {} # Maps actual_block_label_str to its unique numeric ID (1, 2, 3...)
        next_numeric_text_id = 1

        if sample_labels is not None and final_reordered_col_indices.size > 0: 
            # Get the sample labels in the *final determined order*
            labels_in_final_order = [original_sample_df_with_labels.iloc[i]['sample_label'] for i in final_reordered_col_indices]
            unique_original_labels_in_final_order_for_palette = sorted(list(set(filter(None, labels_in_final_order)))) # Filter out None if any

            current_block_label = labels_in_final_order[0]
            current_block_start_idx = 0
            block_counter_id = 0 # To create unique keys for category_ranges dict

            for i in range(1, len(labels_in_final_order)):
                if labels_in_final_order[i] != current_block_label:
                    block_counter_id += 1
                    unique_block_key = f"block_{block_counter_id}_{current_block_label}"
                    # Assign a consistent numeric ID for this label type if not seen before
                    if current_block_label not in label_to_numeric_text_map:
                        label_to_numeric_text_map[current_block_label] = str(next_numeric_text_id)
                        next_numeric_text_id += 1
                    numeric_text_label = label_to_numeric_text_map[current_block_label]
                    category_ranges[unique_block_key] = (current_block_start_idx, i - 1, current_block_label, numeric_text_label)
                    
                    current_block_label = labels_in_final_order[i]
                    current_block_start_idx = i
            
            # Last block
            block_counter_id += 1
            unique_block_key = f"block_{block_counter_id}_{current_block_label}"
            if current_block_label not in label_to_numeric_text_map:
                 label_to_numeric_text_map[current_block_label] = str(next_numeric_text_id)
                 # next_numeric_text_id += 1 # Not strictly needed for last one
            numeric_text_label = label_to_numeric_text_map.get(current_block_label, "ERR") # Get or error
            category_ranges[unique_block_key] = (current_block_start_idx, len(labels_in_final_order) - 1, current_block_label, numeric_text_label)
            
            if category_ranges: print(f"为顶部注释条准备了 {len(category_ranges)} 个连续的类别区块。")
        
        # Map original labels to a consistent palette index for coloring the category bar
        # unique_original_labels_in_final_order_for_palette contains sorted unique original labels
        label_str_to_palette_idx_map = {lbl_str: k for k, lbl_str in enumerate(unique_original_labels_in_final_order_for_palette)}

        # 3. Set up Figure and Axes (GridSpec)
        fig = plt.figure(figsize=figsize, facecolor='white')
        ax_category, ax_sample_colors_ax = None, None # ax_sample_labels removed as it was duplicative or less informative
        ax_heatmap, ax_dendrogram = None, None

        # Determine GridSpec based on what will be drawn
        # sample_labels is already None if not provided, so check directly
        show_cat_bar = bool(category_ranges and sample_labels is not None) 
        # Show sample_color_bar if col_annotation_colors_reordered exists AND cat_bar is NOT shown (to avoid redundancy)
        show_sample_color_bar = bool(col_annotation_colors_reordered is not None and not show_cat_bar) 
        show_dendro_plot = bool(actual_col_linkage_for_dendro is not None and show_dendrogram)

        gs_layout = [] # List to store (axis_name, height_ratio)
        if show_cat_bar: gs_layout.append(("cat_bar", 0.2))
        if show_sample_color_bar: gs_layout.append(("sample_colors", 0.1))
        gs_layout.append(("heatmap", 4))
        if show_dendro_plot: gs_layout.append(("dendrogram", 0.8))

        if not gs_layout or (len(gs_layout)==1 and gs_layout[0][0]=="heatmap") : # Only heatmap, or empty layout (should not happen)
             gs = fig.add_gridspec(1, 1)
             ax_heatmap = fig.add_subplot(gs[0,0])
        else:
            height_ratios_gs = [item[1] for item in gs_layout]
            gs = fig.add_gridspec(len(gs_layout), 1, height_ratios=height_ratios_gs, width_ratios=[1], hspace=0.05, wspace=0.05)
            
            current_gs_idx = 0
            for item_name, _ in gs_layout:
                if item_name == "cat_bar": ax_category = fig.add_subplot(gs[current_gs_idx, 0])
                elif item_name == "sample_colors": ax_sample_colors_ax = fig.add_subplot(gs[current_gs_idx, 0])
                elif item_name == "heatmap": ax_heatmap = fig.add_subplot(gs[current_gs_idx, 0])
                elif item_name == "dendrogram": ax_dendrogram = fig.add_subplot(gs[current_gs_idx, 0])
                current_gs_idx += 1

        # 4. Plotting Components
        # 4a. Top Category Annotation Bar (ax_category)
        if ax_category is not None:
            ax_category.set_xlim(-0.5, n_samples - 0.5)
            ax_category.set_ylim(0, 1)
            # Iterate through the created category_ranges. Each item is a distinct block.
            # block_enum_for_text_label = 0 # To get numeric label for text "1", "2" from unique_original_labels_for_palette
            # temp_unique_labels_drawn_for_text = []
            # Create a map from actual block label string to its first occurring numeric ID
            # temp_map_block_label_to_numeric_id = {}
            # temp_counter_numeric_id = 1

            for _block_key, (start_idx, end_idx, actual_block_label_str, numeric_text_label_for_block) in category_ranges.items():
                width = (end_idx - start_idx + 1)
                mid_pos = start_idx + width / 2 - 0.5 # Adjusted mid_pos for barh left
                
                # Use the pre-calculated palette index for the block's actual label string
                color_palette_idx = label_str_to_palette_idx_map.get(actual_block_label_str, 0) 
                bar_color = plt.cm.get_cmap('Set3')(color_palette_idx % 12) # Cycle through Set3 colors

                ax_category.barh(0.5, width, left=start_idx - 0.5, height=0.8, alpha=0.7, color=bar_color, edgecolor='black', linewidth=0.5)
                
                # Use the pre-calculated numeric_text_label_for_block
                # if actual_block_label_str not in temp_map_block_label_to_numeric_id:
                #     temp_map_block_label_to_numeric_id[actual_block_label_str] = temp_counter_numeric_id
                #     temp_counter_numeric_id +=1
                # numeric_text_label_for_block = temp_map_block_label_to_numeric_id[actual_block_label_str]

                ax_category.text(mid_pos, 0.9, numeric_text_label_for_block, ha='center', va='bottom', fontsize=9, fontweight='bold')
            
            ax_category.set_xticks([])
            ax_category.set_yticks([])
            # ax_category.set_ylabel('Category', fontsize=10) # Optional: label for the bar row
            for spine in ax_category.spines.values(): spine.set_visible(False)

        # 4b. Sample Colors Bar (ax_sample_colors_ax) - this is for the col_colors passed by user
        if ax_sample_colors_ax is not None: 
            if col_annotation_colors_reordered is not None: # This check is somewhat redundant due to show_sample_color_bar logic
                color_matrix = np.array([mcolors.to_rgb(c) for c in col_annotation_colors_reordered]).reshape(1, n_samples, 3)
                ax_sample_colors_ax.imshow(color_matrix, aspect='auto', extent=(-0.5, n_samples - 0.5, 0, 1))
            ax_sample_colors_ax.set_xlim(-0.5, n_samples - 0.5)
            ax_sample_colors_ax.set_xticks([])
            ax_sample_colors_ax.set_yticks([])
            for spine in ax_sample_colors_ax.spines.values(): spine.set_visible(False)

        # 4c. Main Heatmap (ax_heatmap)
        if vmin is None: vmin = np.percentile(heatmap_df.values, 5)
        if vmax is None: vmax = np.percentile(heatmap_df.values, 95)
        im = ax_heatmap.imshow(heatmap_df.values, aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax, interpolation='nearest')
        ax_heatmap.set_yticks(np.arange(n_genes))
        ax_heatmap.set_yticklabels(reordered_gene_names, fontsize=18) # 修改：Y轴基因标签字体放大
        ax_heatmap.set_xticks([]) # X-ticks (sample names) are usually handled by dendrogram or omitted for space
        ax_heatmap.tick_params(axis='y', length=0, pad=5)

        # 4d. Dendrogram (ax_dendrogram)
        if ax_dendrogram is not None: # This implies show_dendro_plot was true
            print(f"正在绘制 {'类别' if final_linkage_is_category_based else '样本'} 树状图。")
            # 修改：始终不显示树状图的叶子标签
            sch.dendrogram(actual_col_linkage_for_dendro, ax=ax_dendrogram, orientation='bottom',
                           color_threshold=0, above_threshold_color='black',
                           link_color_func=lambda k: 'black', no_labels=True) 
            ax_dendrogram.set_xticks([]) # 确保X轴刻度被移除
            ax_dendrogram.set_yticks([])
            for spine_loc in ['left', 'right', 'top', 'bottom']: # 移除所有边框
                ax_dendrogram.spines[spine_loc].set_visible(False)

        elif show_dendrogram and not actual_col_linkage_for_dendro : # Dendrogram was requested but no linkage available
             print("警告: 请求了树状图但没有可用的聚类连锁。树状图轴将为空。")
             if ax_dendrogram: # If axis was created by chance
                ax_dendrogram.set_xticks([]); ax_dendrogram.set_yticks([])
                for spine in ax_dendrogram.spines.values(): spine.set_visible(False)

        # 5. Gene Group Brackets, Colorbar, Title, Layout, Save
        if gene_group_dict: # Simplified: gene_group_dict uses original gene names/indices
            # This needs to map to reordered_gene_names if genes were clustered/reordered
            pass # Placeholder for gene group bracket logic if needed later

        if ax_heatmap: # Add colorbar relative to heatmap if it exists
             # Position colorbar to the right of the heatmap
            divider = make_axes_locatable(ax_heatmap)
            cax = divider.append_axes("right", size="3%", pad=0.05) # Make colorbar slightly narrower
            cbar = plt.colorbar(im, cax=cax)
            cbar.set_label('Expression Level', rotation=270, labelpad=15, fontsize = 15)
        
        if title: fig.suptitle(title, fontsize=14, fontweight='bold', y=0.98) # 调整 y 以确保标题可见
        
        # plt.tight_layout() # Often conflicts with GridSpec; adjust spacing with hspace/wspace in GridSpec or fig.subplots_adjust
        fig.subplots_adjust(top=0.95 if title else 0.98) # Add some top margin, esp if title is present

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
            print(f"热图已保存到: {save_path}")
        
        plt.show() # Keep for interactive display if not saving or if desired
        return fig
        
    except Exception as e:
        print(f"生成热图时出错: {e}")
        import traceback
        traceback.print_exc()
        return None


def load_hbc_data():
    global adata_global # Keep adata_global as it's modified and used by reference
    print(f"Loading processed HBC data...")
    base_path = "../generate_data/HBC/" # Define base path
    h5ad_path = os.path.join(base_path, "MAFN.h5ad") # Construct path for h5ad
    truth_file_path = os.path.join("..", "Datasets", "Human_Breast_Cancer", "truth.txt") # Construct path for truth.txt

    try:
        adata_global = sc.read_h5ad(h5ad_path)
    except FileNotFoundError:
        print(f"Error: Processed data file not found at {h5ad_path}. Please run HBC_generate_data.py first.")
        raise
    print(f"Loaded AnnData object: {adata_global}")

    # Ensure 'ground' column from H5AD exists for metrics and class_num determination
    if 'ground' not in adata_global.obs.columns:
        print(f"Error: 'ground' column not found in adata_global.obs. This is required for model class number and metrics. Check HBC_generate_data.py.")
        raise ValueError("Missing 'ground' labels in processed AnnData.")
    h5ad_ground_labels = adata_global.obs['ground'].copy() # Use a copy
    # Ensure it's categorical for consistent behavior later with np.unique
    if not pd.api.types.is_categorical_dtype(h5ad_ground_labels):
        h5ad_ground_labels = pd.Categorical(h5ad_ground_labels)
    print(f"Stored 'ground' column from H5AD for metrics. Unique labels: {h5ad_ground_labels.unique().tolist()}")

    # Load truth labels from truth.txt into adata_global.obs['truth_labels_from_file'] for potential visualization use
    truth_labels_loaded_for_viz = False
    if os.path.exists(truth_file_path):
        try:
            # Modified to handle two columns, tab-separated, and use the second column for labels
            truth_df = pd.read_csv(truth_file_path, sep='\t', header=None, names=['identifier', 'truth_labels_from_file'])
            if len(truth_df) == adata_global.n_obs:
                # Use only the second column for the actual labels
                adata_global.obs['truth_labels_from_file'] = truth_df['truth_labels_from_file'].values
                adata_global.obs['truth_labels_from_file'] = pd.Categorical(adata_global.obs['truth_labels_from_file'])
                print(f"Successfully loaded and added truth labels from {truth_file_path} (using second column) to adata_global.obs['truth_labels_from_file'] for visualization purposes.")
                # labels_from_adata = adata_global.obs['truth_labels_from_file'] # No longer setting global labels_from_adata here
                truth_labels_loaded_for_viz = True
            else:
                print(f"Warning: Number of labels in {truth_file_path} ({len(truth_df)}) does not match AnnData observations. 'truth_labels_from_file' will not be used.")
        except Exception as e:
            print(f"Warning: Could not read or process {truth_file_path}: {e}. 'truth_labels_from_file' will not be used.")
    else:
        print(f"Warning: {truth_file_path} not found. 'truth_labels_from_file' will not be used for visualization if it was intended.")

    # Fallback for visualization if truth.txt wasn't loaded or if user wants to ensure 'ground' can be used by viz part
    # The visualization part has its own logic to select between 'truth_labels_from_file' and 'ground'
    # Just ensure 'ground' in adata_global.obs is categorical if it wasn't already made so by h5ad_ground_labels handling
    if 'ground' in adata_global.obs and not pd.api.types.is_categorical_dtype(adata_global.obs['ground']):
        adata_global.obs['ground'] = pd.Categorical(adata_global.obs['ground'])

    # The function now returns h5ad_ground_labels separately for metrics and class_num calculation
    # The rest of the function remains the same, using adata_global which now might have 'truth_labels_from_file'
    if sp.issparse(adata_global.X):
        current_features = torch.FloatTensor(adata_global.X.toarray())
    else:
        current_features = torch.FloatTensor(adata_global.X)
    try:
        current_fadj = adata_global.obsm['fadj']
        current_sadj = adata_global.obsm['sadj']
        current_graph_nei = torch.tensor(adata_global.obsm['graph_nei'], dtype=torch.float32)
        current_graph_neg = torch.tensor(adata_global.obsm['graph_neg'], dtype=torch.float32)
    except KeyError as e:
        print(f"Error: Missing one or more graph components in adata_global.obsm: {e}")
        raise
    if sp.issparse(current_fadj):
        nfadj = normalize_sparse_matrix(current_fadj + sp.eye(current_fadj.shape[0]))
        nfadj = sparse_mx_to_torch_sparse_tensor(nfadj)
    else: 
        print("Warning: fadj is not sparse. Normalization might behave unexpectedly or fail.")
        nfadj = normalize_sparse_matrix(sp.csr_matrix(current_fadj) + sp.eye(current_fadj.shape[0]))
        nfadj = sparse_mx_to_torch_sparse_tensor(nfadj)
    if sp.issparse(current_sadj):
        nsadj = normalize_sparse_matrix(current_sadj + sp.eye(current_sadj.shape[0]))
        nsadj = sparse_mx_to_torch_sparse_tensor(nsadj)
    else: 
        print("Warning: sadj is not sparse. Normalization might behave unexpectedly or fail.")
        nsadj = normalize_sparse_matrix(sp.csr_matrix(current_sadj) + sp.eye(current_sadj.shape[0]))
        nsadj = sparse_mx_to_torch_sparse_tensor(nsadj)
    print(f"Data loading complete.")
    return current_features, nfadj, nsadj, current_graph_nei, current_graph_neg, h5ad_ground_labels


def train_epoch():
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
            if n_clusters_for_kmeans < 2 and kmeans_emb_for_loss_detached.shape[0] > 0:
                print(f"Warning: KMeans for losses running with n_clusters={n_clusters_for_kmeans}")
            if kmeans_emb_for_loss_detached.shape[0] < n_clusters_for_kmeans:
                cluster_labels_np_for_losses = np.zeros(kmeans_emb_for_loss_detached.shape[0], dtype=int)
                print(f"Warning: Not enough samples ({kmeans_emb_for_loss_detached.shape[0]}) for {n_clusters_for_kmeans} clusters. Assigning all to cluster 0 for losses.")
            elif kmeans_emb_for_loss_detached.shape[0] == 0:
                cluster_labels_np_for_losses = np.array([], dtype=int)
            else:
                kmeans_for_losses = KMeans(n_clusters=n_clusters_for_kmeans, n_init='auto' if config.kmeans_n_init == 'auto' else int(config.kmeans_n_init), random_state=config.seed).fit(kmeans_emb_for_loss_detached)
                cluster_labels_np_for_losses = kmeans_for_losses.labels_
        if cluster_labels_np_for_losses.size > 0:
            cluster_labels_for_losses = torch.tensor(cluster_labels_np_for_losses, device=emb_real.device, dtype=torch.long)
    zinb_loss_val = ZINB(pi_real, theta=disp_real, ridge_lambda=config.zinb_ridge_lambda if hasattr(config, 'zinb_ridge_lambda') else 0).loss(features, mean_real, mean=True)
    smooth_loss_val = smoothness_loss_calc(emb_real, graph_nei, cluster_labels_for_losses)
    dcir_loss_val = dicr_loss(emb1_real, emb2_real)
    cluster_loss_val = torch.tensor(0.0, device=emb_real.device)
    if config.cluster_center_loss_weight > 0 and cluster_labels_for_losses is not None and n_clusters_for_kmeans > 0:
        cluster_centers_cc = calculate_cluster_centers(emb_real, cluster_labels_for_losses, n_clusters_for_kmeans)
        cluster_loss_val = cluster_center_loss(emb_real, cluster_labels_for_losses, cluster_centers_cc)
    elif config.cluster_center_loss_weight > 0:
        pass
    total_loss = (config.alpha * zinb_loss_val + 
                 config.smoothness_weight * smooth_loss_val + 
                 config.dcir_loss_weight * dcir_loss_val + 
                 config.cluster_center_loss_weight * cluster_loss_val)
    total_loss.backward()
    optimizer.step()
    emb_np_for_eval = pd.DataFrame(emb_real.cpu().detach().numpy()).fillna(0).values
    # Convert mean_real to numpy array and return it
    mean_np_real = pd.DataFrame(mean_real.cpu().detach().numpy()).fillna(0).values
    return emb_np_for_eval, mean_np_real, zinb_loss_val, smooth_loss_val, dcir_loss_val, cluster_loss_val, loss_D, total_loss


if __name__ == "__main__":
    parse = argparse.ArgumentParser()
    dataset_identifier_for_logging = "Human_Breast_Cancer"
    print(f"===== Processing HBC Dataset: {dataset_identifier_for_logging} =====")
    config_file_path = './config/HBC.ini' 
    try:
        config = Config(config_file_path, dataset_id="HBC")
    except FileNotFoundError:
        print(f"Error: Configuration file {config_file_path} not found. Please create it.")
        print("Exiting due to missing config file.")
        exit()
    seed = config.seed
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    if torch.cuda.is_available() and not config.no_cuda:
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed) 
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False 
    device = torch.device("cuda" if torch.cuda.is_available() and not config.no_cuda else "cpu")
    print(f"Using device: {device}")
    
    h5ad_ground_labels_for_metrics = None # Initialize
    try:
        features_loaded, fadj_loaded, sadj_loaded, graph_nei_loaded, graph_neg_loaded, h5ad_ground_labels_for_metrics = load_hbc_data()
        features = features_loaded.to(device)
        fadj = fadj_loaded.to(device)
        sadj = sadj_loaded.to(device)
        graph_nei = graph_nei_loaded.to(device)
        graph_neg = graph_neg_loaded.to(device)
    except Exception as e:
        print(f"Failed to load data: {e}. Exiting.")
        exit()
    
    # Determine config.n and config.class_num using labels from H5AD's 'ground' column
    if h5ad_ground_labels_for_metrics is None:
        print("Critical Error: Ground labels for metrics were not loaded. Exiting.")
        exit()
        
    unique_str_labels_metrics, ground_truth_numeric_metrics = np.unique(np.array(h5ad_ground_labels_for_metrics, dtype=str), return_inverse=True)
    config.n = len(ground_truth_numeric_metrics)
    config.class_num = len(unique_str_labels_metrics) 
    
    if config.class_num == 0 and config.n > 0:
        print("Warning: config.class_num is 0 after loading data. Setting to 1 for safety.")
        config.class_num = 1
    elif config.n == 0:
        print("Warning: No samples loaded. Setting config.class_num to 1 for safety.")
        config.class_num = 1
    print(f"Dataset {dataset_identifier_for_logging}: {config.n} samples, {config.class_num} classes (based on H5AD 'ground' column).")
    config.fdim = features.shape[1]
    model = MAFN(nfeat=config.fdim, nhid1=config.nhid1, nhid2=config.nhid2, dropout=config.dropout)
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    best_ari = 0
    best_nmi = 0
    best_epoch = 0
    best_emb = None
    best_pred_labels = np.array([], dtype=int)
    best_mean_imputed = None # Initialize best_mean_imputed
    ground_metrics_tensor = torch.LongTensor(ground_truth_numeric_metrics).to(device) 

    for epoch in range(1, config.epochs + 1):
        emb_epoch, mean_epoch, zinb_loss_val, smooth_loss_val, dcir_loss_val, cluster_loss_val, loss_D, total_loss = train_epoch()
        ari_epoch = 0
        nmi_epoch = 0
        if emb_epoch.shape[0] > 0:
            n_clusters_eval = max(1, min(config.class_num, emb_epoch.shape[0]))
            if n_clusters_eval < 2 and emb_epoch.shape[0] > 0:
                print(f"Warning: KMeans for eval running with n_clusters={n_clusters_eval} for epoch {epoch}")
            if emb_epoch.shape[0] < n_clusters_eval:
                print(f"Warning: Not enough samples ({emb_epoch.shape[0]}) for {n_clusters_eval} clusters during eval epoch {epoch}. ARI/NMI will be 0.")
                pred_labels_epoch = np.zeros(emb_epoch.shape[0], dtype=int)
            elif emb_epoch.shape[0] == 0:
                 pred_labels_epoch = np.array([], dtype=int)
            else:
                current_n_init_eval_k = 'auto' if config.kmeans_n_init == 'auto' else int(config.kmeans_n_init)
                if isinstance(current_n_init_eval_k, str) and current_n_init_eval_k.lower() != 'auto':
                    try: current_n_init_eval_k = int(current_n_init_eval_k)
                    except ValueError: current_n_init_eval_k = 10
                elif not isinstance(current_n_init_eval_k, (int, str)): current_n_init_eval_k = 10
                kmeans_eval = KMeans(n_clusters=n_clusters_eval, n_init=current_n_init_eval_k, random_state=config.seed).fit(emb_epoch)
                pred_labels_epoch = kmeans_eval.labels_
            # ARI/NMI calculation using ground_metrics_tensor
            if ground_metrics_tensor.shape[0] == pred_labels_epoch.shape[0] and pred_labels_epoch.size > 0:
                try:
                    ari_epoch = adjusted_rand_score(ground_metrics_tensor.cpu().numpy(), pred_labels_epoch)
                    nmi_epoch = normalized_mutual_info_score(ground_metrics_tensor.cpu().numpy(), pred_labels_epoch, average_method='arithmetic')
                    # Update best_mean_imputed along with other best metrics
                    if ari_epoch > best_ari:
                        best_mean_imputed = mean_epoch
                except ValueError as e:
                    print(f"Epoch {epoch}: Error calculating ARI/NMI: {e}. Setting to 0.")
                    ari_epoch = 0
                    nmi_epoch = 0
            else:
                if emb_epoch.shape[0] > 0:
                    print(f"Epoch {epoch}: ARI/NMI calculation skipped. Label shapes: adata {ground_metrics_tensor.shape if ground_metrics_tensor is not None else 'None'}, pred {pred_labels_epoch.shape}")
        if ari_epoch > best_ari:
            best_ari = ari_epoch
            best_nmi = nmi_epoch
            best_epoch = epoch
            best_emb = emb_epoch
            if best_emb.shape[0] > 0:
                n_clusters_for_best = max(1, min(config.class_num, best_emb.shape[0]))
                current_n_init_eval = 'auto' if config.kmeans_n_init == 'auto' else int(config.kmeans_n_init)
                if isinstance(current_n_init_eval, str) and current_n_init_eval.lower() != 'auto':
                    try: current_n_init_eval = int(current_n_init_eval)
                    except ValueError: current_n_init_eval = 10
                elif not isinstance(current_n_init_eval, (int, str)): current_n_init_eval = 10
                if best_emb.shape[0] >= n_clusters_for_best:
                    kmeans_best = KMeans(n_clusters=n_clusters_for_best, n_init=current_n_init_eval, random_state=config.seed).fit(best_emb)
                    best_pred_labels = kmeans_best.labels_
                else:
                    best_pred_labels = np.zeros(best_emb.shape[0], dtype=int)
            else:
                best_pred_labels = np.array([], dtype=int)
        print(f"Epoch: {epoch:04d}, ZINB: {zinb_loss_val:.4f}, Smooth: {smooth_loss_val:.4f}, "
              f"DICR: {dcir_loss_val:.4f}, Cluster: {cluster_loss_val:.4f}, Total: {total_loss:.4f}, "
              f"ARI: {ari_epoch:.4f}, NMI: {nmi_epoch:.4f}")
    print(f"Optimization Finished! Best Epoch: {best_epoch}, Best ARI: {best_ari:.4f}, NMI at Best ARI: {best_nmi:.4f}")

    # Fallback for best_mean_imputed if best_ari was not improved (e.g. all ARIs were 0)
    if best_mean_imputed is None and 'mean_epoch' in locals() and mean_epoch is not None:
        best_mean_imputed = mean_epoch
        print("Using mean from the last epoch as best_mean_imputed, as no ARI improvement was recorded or best_ari remained 0.")

    # Store best_mean_imputed into adata_global.layers BEFORE visualization
    if best_mean_imputed is not None and adata_global is not None:
        if best_mean_imputed.shape[0] == adata_global.n_obs and best_mean_imputed.shape[1] == adata_global.n_vars:
            adata_global.layers['MAFN_imputed'] = best_mean_imputed
            print(f"Stored best MAFN imputed data in adata_global.layers['MAFN_imputed'] before visualization")
        else:
            print(f"Warning: Shape mismatch for best_mean_imputed. Expected ({adata_global.n_obs}, {adata_global.n_vars}), got {best_mean_imputed.shape}. Not storing MAFN_imputed layer.")
            # Ensure it's not accidentally used later if shapes don't match
            if 'MAFN_imputed' in adata_global.layers: del adata_global.layers['MAFN_imputed'] 
    elif adata_global is not None:
        print("Warning: best_mean_imputed is None. MAFN imputed data layer will not be created.") 

    results_base_dir = f"../results/{dataset_identifier_for_logging}_MAFN_HBC"
    os.makedirs(results_base_dir, exist_ok=True)
    if best_emb is not None:
        print("\nProcessing results for best embedding...")
        emb_csv_path = os.path.join(results_base_dir, f"{dataset_identifier_for_logging}_MAFN_HBC_best_emb.csv")
        pd.DataFrame(best_emb).to_csv(emb_csv_path, index=False)
        print(f"Best embedding saved to {emb_csv_path}")

        method_name_viz = "MAFN_HBC" # Define method name for consistency

        adata_global.obsm['X_MAFN_best_embedding'] = best_emb
        if best_pred_labels.size > 0:
            adata_global.obs[method_name_viz] = pd.Categorical(best_pred_labels.astype(str)) # Use method_name_viz as key
        else:
            print(f"Warning: best_pred_labels is empty, not adding to adata_global.obs[{method_name_viz}]")

        print("Calculating UMAP on adata_global using 'X_MAFN_best_embedding'...")
        sc.pp.neighbors(adata_global, use_rep='X_MAFN_best_embedding', random_state=config.seed)
        sc.tl.umap(adata_global, random_state=config.seed)
        print("UMAP coordinates added to adata_global.obsm['X_umap']")
        plot_output_dir = os.path.join(results_base_dir, "visualizations")
        os.makedirs(plot_output_dir, exist_ok=True)

        # Prepare results dictionary for visualization function
        # The visualization function expects keys like 'METHOD_original_ari', 'METHOD_refined_ari'
        method_results_for_viz = {
            f"{method_name_viz}_original_ari": best_ari,
            f"{method_name_viz}_original_nmi": best_nmi 
            # If a refined version existed, its ARI/NMI would be added here
            # e.g., f"{method_name_viz}_refined_ari": refined_ari_value
        }
        
        # 设置为False，只使用预测标签进行可视化
        has_true_labels_viz = False

        print(f"Calling generate_visualizations for {dataset_identifier_for_logging} with method name {method_name_viz}...")
        generate_visualizations(
            adata_global,
            method_name_viz,
            method_results_for_viz,
            has_true_labels_viz,
            plot_output_dir
        )
        print("General visualizations completed.")

        # Custom visualizations based on user request
        # Determine which label column to use for visualization
        label_column_for_viz = 'ground' # Default
        if 'truth_labels_from_file' in adata_global.obs and adata_global.obs['truth_labels_from_file'].notna().all():
            label_column_for_viz = 'truth_labels_from_file'
            print(f"Using 'truth_labels_from_file' for custom visualizations as it's available.")
        elif 'ground' in adata_global.obs:
            print(f"Using 'ground' for custom visualizations as 'truth_labels_from_file' is not fully available.")
        else:
            print("Error: No suitable label column ('truth_labels_from_file' or 'ground') found in adata_global.obs. Cannot proceed with custom visualizations.")
            # Skip visualization if no labels are found
            # This should be handled or lead to an error earlier if labels are critical

        if adata_global is not None and label_column_for_viz in adata_global.obs:
            # Determine which data layer to use for DEG analysis and plots
            layer_to_use_for_degs_and_plots = None
            if 'MAFN_imputed' in adata_global.layers:
                layer_to_use_for_degs_and_plots = 'MAFN_imputed'
                print(f"Using 'MAFN_imputed' layer for custom DEG analysis and plots.")
                print(f"MAFN_imputed layer shape: {adata_global.layers['MAFN_imputed'].shape}")
                print(f"MAFN_imputed layer data range: {adata_global.layers['MAFN_imputed'].min():.4f} to {adata_global.layers['MAFN_imputed'].max():.4f}")
            else:
                print(f"Warning: 'MAFN_imputed' layer not found in adata_global.layers. Available layers: {list(adata_global.layers.keys())}")
                print(f"Custom DEG analysis and plots will use adata.X (raw/original counts).")
                print(f"adata.X shape: {adata_global.X.shape}")
                if hasattr(adata_global.X, 'min'):
                    print(f"adata.X data range: {adata_global.X.min():.4f} to {adata_global.X.max():.4f}")

            # Ensure the plot_output_dir directory exists before plotting directly into it.
            # plot_output_dir is defined in the main script body as os.path.join(results_base_dir, "visualizations")
            # and results_base_dir is also created there.
            # We just need to make sure plot_output_dir itself is also created if it wasn't already.
            if not os.path.exists(plot_output_dir):
                try:
                    os.makedirs(plot_output_dir)
                    print(f"Created directory for direct plot saving: {plot_output_dir}")
                except OSError as e:
                    print(f"Error creating directory {plot_output_dir} for direct plot saving: {e}. Plots might not be saved.")

            # Set scanpy figure directory to our desired output directory
            original_figdir = sc.settings.figdir  # Save original setting
            sc.settings.figdir = plot_output_dir
            print(f"Set scanpy figure directory to: {plot_output_dir}")

            # Ensure the chosen label column is of categorical type for proper legend in plots
            if not pd.api.types.is_categorical_dtype(adata_global.obs[label_column_for_viz]):
                adata_global.obs[label_column_for_viz] = pd.Categorical(adata_global.obs[label_column_for_viz])

            # Define target groups for DEG analysis
            group1_name = "Healthy_1"
            group2_name = "DCIS/LCIS_5"
            
            # Create safe filenames by replacing problematic characters
            group1_safe = group1_name.replace("/", "_").replace("\\", "_")
            group2_safe = group2_name.replace("/", "_").replace("\\", "_")
            
            available_groups = adata_global.obs[label_column_for_viz].unique()
            print(f"Available groups in adata_global.obs['{label_column_for_viz}']: {available_groups}")

            if group1_name not in available_groups or group2_name not in available_groups:
                print(f"Warning: One or both specified groups ('{group1_name}', '{group2_name}') not found in adata_global.obs['{label_column_for_viz}']. Skipping DEG-based plots.")
            else:
                # 生成两个top10 DEG的层次聚类热图
                print(f"Generating top10 DEG heatmaps between {group1_name} and {group2_name}...")
                # Healthy_1 vs DCIS/LCIS_5
                rank_params_h1 = {'groupby': label_column_for_viz, 'groups':[group1_name], 'reference':group2_name, 'method':'wilcoxon', 'n_genes':10, 'key_added':'rank_genes_h1_vs_d5'}
                if layer_to_use_for_degs_and_plots: rank_params_h1['layer']=layer_to_use_for_degs_and_plots
                sc.tl.rank_genes_groups(adata_global, **rank_params_h1)
                degs_h1_df = pd.DataFrame(adata_global.uns['rank_genes_h1_vs_d5']['names'])
                col_h1 = '0' if '0' in degs_h1_df.columns else degs_h1_df.columns[0]
                degs_h1 = list(degs_h1_df[col_h1].head(10))
                adata_sub = adata_global[:, degs_h1].copy()
                expr = adata_sub.layers[layer_to_use_for_degs_and_plots] if layer_to_use_for_degs_and_plots and layer_to_use_for_degs_and_plots in adata_sub.layers else adata_sub.X
                expr = expr.toarray() if sp.issparse(expr) else expr
                data_h1 = expr.T
                annot = adata_global.obs[label_column_for_viz].astype(str)
                uniq = sorted(annot.unique())
                pal = sns.color_palette('Set3', len(uniq)) if len(uniq)<=10 else sns.color_palette('husl', len(uniq))
                color_map = {v:pal[i%len(pal)] for i,v in enumerate(uniq)}
                sample_colors = annot.map(color_map).tolist()
                path1 = os.path.join(plot_output_dir, f"{dataset_identifier_for_logging}_heatmap_{group1_safe}_vs_{group2_safe}_top10.png")
                create_hierarchical_clustered_heatmap(data_matrix=data_h1, gene_names=degs_h1, sample_names=adata_global.obs_names.tolist(), gene_group_dict={group1_name:degs_h1}, cluster_samples=True, cluster_method='average', cmap='viridis', sample_colors=sample_colors, show_dendrogram=True, figsize=(min(max(6, data_h1.shape[1]*0.04),12),9), save_path=path1, title=None, sample_labels=adata_global.obs[label_column_for_viz])
                print(f"Saved heatmap: {path1}")
                # DCIS/LCIS_5 vs Healthy_1
                rank_params_d5 = {'groupby': label_column_for_viz, 'groups':[group2_name], 'reference':group1_name, 'method':'wilcoxon', 'n_genes':10, 'key_added':'rank_genes_d5_vs_h1'}
                if layer_to_use_for_degs_and_plots: rank_params_d5['layer']=layer_to_use_for_degs_and_plots
                sc.tl.rank_genes_groups(adata_global, **rank_params_d5)
                degs_d5_df = pd.DataFrame(adata_global.uns['rank_genes_d5_vs_h1']['names'])
                col_d5 = '0' if '0' in degs_d5_df.columns else degs_d5_df.columns[0]
                degs_d5 = list(degs_d5_df[col_d5].head(10))
                adata_sub = adata_global[:, degs_d5].copy()
                expr = adata_sub.layers[layer_to_use_for_degs_and_plots] if layer_to_use_for_degs_and_plots and layer_to_use_for_degs_and_plots in adata_sub.layers else adata_sub.X
                expr = expr.toarray() if sp.issparse(expr) else expr
                data_d5 = expr.T
                path2 = os.path.join(plot_output_dir, f"{dataset_identifier_for_logging}_heatmap_{group2_safe}_vs_{group1_safe}_top10.png")
                create_hierarchical_clustered_heatmap(data_matrix=data_d5, gene_names=degs_d5, sample_names=adata_global.obs_names.tolist(), gene_group_dict={group2_name:degs_d5}, cluster_samples=True, cluster_method='average', cmap='viridis', sample_colors=sample_colors, show_dendrogram=True, figsize=(min(max(6, data_d5.shape[1]*0.04),12),9), save_path=path2, title=None, sample_labels=adata_global.obs[label_column_for_viz])
                print(f"Saved heatmap: {path2}")
            
            # Restore original scanpy figure directory
            sc.settings.figdir = original_figdir
            print(f"Restored scanpy figure directory to: {original_figdir}")
            
            # Clean up rank_genes_groups keys if they were added
            for key_to_del in ['rank_genes_h1_vs_d5', 'rank_genes_d5_vs_h1']:
                if key_to_del in adata_global.uns:
                    del adata_global.uns[key_to_del]
        
    else:
            print("Skipping custom visualizations as adata_global is None or 'ground' column is missing.")

        # End of custom visualizations
        
    final_adata_path = os.path.join(results_base_dir, f"adata_results_{dataset_identifier_for_logging}_MAFN_HBC.h5ad")
    try:
        adata_global.write_h5ad(final_adata_path)
        print(f"Final AnnData object saved to {final_adata_path}")
    except Exception as e:
        print(f"Error saving final AnnData: {e}")
    else:
        print("No best embedding found. Skipping saving best embedding, UMAP calculation for adata_global, and visualization.")
    print(f"===== Finished processing HBC Dataset: {dataset_identifier_for_logging} =====") 
