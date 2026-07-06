# Data Preparation

This repository does not include raw datasets, processed `.h5ad` files, model checkpoints, or generated results.

Download the public spatial transcriptomics datasets used in the paper from their original providers, then arrange them as sibling directories of this repository.

## Expected Workspace Layout

```text
workspace/
  CSMVL/
  Datasets/
    DLPFC/
    Human_Breast_Cancer/
    Mouse_Brain_Anterior/
  generate_data/
  results/
```

Run scripts from `workspace/CSMVL/` so paths such as `../Datasets/` and `../generate_data/` resolve correctly.

## DLPFC

Each DLPFC slice should follow this layout:

```text
Datasets/
  DLPFC/
    151673/
      filtered_feature_bc_matrix.h5
      truth.txt
      spatial/
        tissue_positions_list.csv
        tissue_lowres_image.png
        tissue_hires_image.png
        tissue_full_image.tif
        scalefactors_json.json
```

The scripts use the same layout for slices:

```text
151507, 151508, 151509, 151510,
151669, 151670, 151671, 151672,
151673, 151674, 151675, 151676
```

`truth.txt` is expected to contain barcode and layer-label columns separated by tabs.

## Human Breast Cancer

Expected layout:

```text
Datasets/
  Human_Breast_Cancer/
    filtered_feature_bc_matrix.h5
    truth.txt
    spatial/
      tissue_positions_list.csv
      tissue_lowres_image.png
      tissue_hires_image.png
      tissue_full_image.tif
      scalefactors_json.json
```

`truth.txt` is expected to contain barcode and domain-label columns separated by tabs.

## Mouse Brain Anterior

Expected layout:

```text
Datasets/
  Mouse_Brain_Anterior/
    filtered_feature_bc_matrix.h5
    truth.txt
    spatial/
      tissue_positions_list.csv
      tissue_lowres_image.png
      tissue_hires_image.png
      tissue_full_image.tif
      scalefactors_json.json
```

`truth.txt` is expected to contain barcode and domain-label columns separated by tabs.

## Generated Data

Preprocessing scripts write processed AnnData files to:

```text
generate_data/
  DLPFC/<slice_id>/MAFN.h5ad
  HBC/MAFN.h5ad
  MBA/Mouse_Brain_Anterior/MAFN.h5ad
```

Training scripts read from these paths. If a training script cannot find `MAFN.h5ad`, run the corresponding `*_generate_data.py` script first.
