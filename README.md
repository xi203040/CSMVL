# CSMVL

Official code release for **CSMVL: Cluster Structure Aware Multi-View Representation Learning for Domain Identification in Spatial Transcriptomics**.

CSMVL learns spatial transcriptomics spot representations by combining multi-view graph representation learning, cluster structure learning, graph smoothness regularization, cross-view alignment, and ZINB reconstruction.

## Repository Contents

```text
CSMVL/
  config/                 Dataset-specific hyperparameter files
  config.py               Configuration loader
  layers.py               Graph convolution layer
  models.py               CSMVL model components
  utils.py                Graph construction, losses, and visualization helpers
  DLPFC_generate_data.py  DLPFC preprocessing
  DLPFC_test.py           DLPFC training and evaluation
  HBC_generate_data.py    Human breast cancer preprocessing
  HBC_test.py             Human breast cancer training and evaluation
  MBA_generate_data.py    Mouse brain anterior preprocessing
  MBA_test.py             Mouse brain anterior training and evaluation
  search_*.py             Coordinate-descent hyperparameter search scripts
  docs/DATA.md            Data layout instructions
```

Large datasets and generated results are intentionally not included in this repository.

## Installation

Create a Python environment and install dependencies:

```bash
conda create -n csmvl python=3.10
conda activate csmvl
pip install -r requirements.txt
```

Install the PyTorch build that matches your CUDA version if you plan to use GPU acceleration. See the official PyTorch installation instructions for the correct command for your system.

## Data Layout

The scripts expect the repository to sit next to the data, generated-data, and results directories:

```text
workspace/
  CSMVL/
  Datasets/
  generate_data/
  results/
```

See [docs/DATA.md](docs/DATA.md) for the required `Datasets/` structure. Run all commands from the `CSMVL/` directory.

## Usage

### DLPFC

Prepare processed AnnData:

```bash
python DLPFC_generate_data.py
```

Train and evaluate:

```bash
python DLPFC_test.py
```

The current script processes slice `151673` by default. Edit the `datasets` list in `DLPFC_generate_data.py` and `DLPFC_test.py` to run additional DLPFC slices.

### Human Breast Cancer

Prepare processed AnnData:

```bash
python HBC_generate_data.py
```

Train and evaluate:

```bash
python HBC_test.py
```

### Mouse Brain Anterior

Prepare processed AnnData:

```bash
python MBA_generate_data.py
```

Train and evaluate:

```bash
python MBA_test.py
```

### Hyperparameter Search

After preprocessing the corresponding dataset, run:

```bash
python search_DLPFC.py
python search_HBC.py
python search_MBA.py
```

## Outputs

Preprocessed `.h5ad` files are written to `../generate_data/`. Training outputs, embeddings, visualizations, and final AnnData objects are written to `../results/` or `./result/` depending on the script.

## Citation

If this code is useful for your research, please cite:

```bibtex
@article{yang2026csmvl,
  title   = {CSMVL: Cluster Structure Aware Multi-View Representation Learning for Domain Identification in Spatial Transcriptomics},
  author  = {Yang, Xi and Sun, Chengyao and Lu, Xiaohuan and Long, Yun and Wu, Yu-Yao and Xu, Sen and Wen, Jie},
  journal = {IEEE Transactions on Knowledge and Data Engineering},
  year    = {2026}
}
```

Please update the BibTeX entry with the final volume, issue, pages, and DOI when available.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
