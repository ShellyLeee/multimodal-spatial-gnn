# Multimodal Spatial GNN | STP Open Challenge Solution

A competition solution for predicting spatial protein expression from RNA, H&E histology, and estimated cell-type abundance. The model treats each tissue spot as a node and uses graph attention to combine its features with information from nearby spots.

**Leaderboard finish: 1st in development and 2nd in testing.** [STP Open Challenge](https://www.codabench.org/competitions/10696/) · [Leaderboard](https://www.codabench.org/competitions/10696/#/results-tab) · [Reproduce the submission](#reproducing-the-best-submission)

## Task and scoring

The input is a glioma tissue section profiled with Visium HD spatial transcriptomics and matched H&E imagery. At each spot, the model predicts the expression of **44 CODEX protein markers** from roughly **18,000 RNA features**, image features, and cell-composition estimates. The held-out test section comes from a different tissue slice, making cross-slice generalization central to the challenge.

The challenge metric, **Top-10 SCC Mean**, averages the ten highest per-protein Spearman correlations. Mean Spearman across proteins is also reported to show performance beyond the highest-scoring markers.

## Results

| Split | Model | Top-10 SCC Mean | Mean Spearman |
| --- | --- | ---: | ---: |
| STP validation | U-Net | 0.660 | 0.400 |
| STP validation | RNA-only GAT | 0.700 | 0.630 |
| STP validation | Multimodal GAT | **0.747** | **0.6437** |
| STP unseen-slice test | Multimodal GAT | **0.559** | **0.324** |

Adding histology to the graph model improved the validation Top-10 SCC Mean by **0.047** over the RNA-only GAT. The drop from **0.747** on validation to **0.559** on the held-out slice shows how much harder cross-slice prediction was in this setup.

## Solution

```mermaid
flowchart TD
    RNA["RNA expression"] --> Reduce["Supervised MLP reducer"]
    HE["Multi-view H&E patches"] --> Encode["ResNet50 features"]
    Reduce --> Fusion["MLP-based feature fusion"]
    Encode --> Fusion
    Cell["Cell-type abundance estimates"] --> Fusion
    Fusion --> GNN["GATv2 on a spatial radius graph"]
    GNN --> Output["44 protein predictions per spot"]
```

| Component | Implementation |
| --- | --- |
| RNA representation | A [supervised MLP reducer](models/mlp_reducer.py) compresses normalized expression into a smaller feature vector. |
| Histology and cell composition | An ImageNet-pretrained ResNet50 [encodes multi-view H&E patches](datasets/processing/extract_image_features.py). Cell2location abundance estimates add local cell-composition features. |
| Fusion and graph learning | An [MLP fusion module](models/fusion.py) transforms modality features before a two-layer [GATv2](models/gnn.py) aggregates information from neighboring spots. Neighbor sampling limits memory use during training. |
| Objective | Huber regression is paired with cell-composition-aware spatial smoothness and a STRING-derived protein co-expression prior. Modality masking and dropout regularize the multimodal inputs and graph. |

## Environment Setup

The reference experiments used Ubuntu 22.04.5 LTS, Python 3.10, CUDA 12.1, and an NVIDIA RTX 4090 with 24 GB VRAM.

### 1. Clone the repository

```bash
git clone https://github.com/ShellyLeee/multimodal-spatial-gnn.git
cd multimodal-spatial-gnn
```

### 2. Create the environment

For an environment close to the original experiment, use the supplied specification:

```bash
conda env create -f environment.yml
conda activate stp_gnn
```

Alternatively, create a lightweight environment manually:

```bash
conda create -n stp_gnn python=3.10 -y
conda activate stp_gnn

pip install scanpy anndata h5py numpy pandas matplotlib seaborn
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121 --no-cache-dir
pip install scikit-learn tqdm scipy pyyaml joblib timm huggingface_hub
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv torch_geometric \
  -f https://data.pyg.org/whl/torch-2.5.1+cu121.html
```

Verify that PyTorch can access the GPU:

```bash
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

## Dataset Preparation

The STP Challenge dataset contains adjacent glioma tissue sections measured with Visium HD spatial transcriptomics, CODEX spatial proteomics, and matched H&E imaging. Its feature space includes approximately 18,085 genes and 44 protein markers at 16 μm spatial resolution. The internal training/validation split is approximately 19:1, while the held-out challenge test data come from a different tissue slice and therefore measure cross-slice generalization.

Download the STP Challenge data from [Google Drive](https://drive.google.com/drive/folders/1eq6sbTUaWCCOKcnkei6B65rozx-VX70K), then arrange the core files as follows:

```text
data/
├── train_rna.h5ad
├── train_pro.h5ad
├── valid_rna.h5ad
├── test_rna.h5ad
├── HE_image_full_resolution.tif
├── test_HE_image_full_resolution.tif
└── bio_info/
    ├── cell2location_predicted_cell_abundance_mean_train.csv
    ├── cell2location_predicted_cell_abundance_mean_valid.csv
    ├── cell2location_predicted_cell_abundance_mean_test.csv
    └── protein_coexpression_matrix.txt
```

Download the challenge data, extracted image features, and checkpoints separately. See the [data directory guide](data/readme.md) for details.

## Reproducing the Best Submission

Pretrained weights and preprocessed artifacts provide the shortest path to reproducing the testing-phase submission. Model hyperparameters and random seeds are stored in `logs/best_run/config.yaml`.

### 1. Download the pretrained run

Download the `best_run` package from [Google Drive](https://drive.google.com/drive/folders/1ww_mRSO0mRrSCqaWFgvZ9XO7xyPBlUeQ?usp=sharing) and place it under `logs/`:

```text
logs/best_run/
├── checkpoints/
│   ├── gnn_best.pt
│   └── mlp_reducer_best.pt
├── config.yaml
├── he_scaler.joblib
└── cell_mean_scaler.joblib
```

### 2. Prepare test-set H&E features

Recommended: download `test_he_features_robust_all.npy` from the same Google Drive folder and place it at:

```text
data/extracted_features/test_he_features_robust_all.npy
```

To regenerate the features instead, place the [ImageNet-pretrained ResNet50 weights](https://download.pytorch.org/models/resnet50-0676ba61.pth) in `data/pretrained_models/`, then run:

```bash
export CUDA_VISIBLE_DEVICES=0
python datasets/processing/extract_image_features.py \
  --config logs/best_run/config.yaml \
  --mode test
```

Feature extraction typically takes 40–60 minutes on a GPU and longer on a CPU.

### 3. Run inference

```bash
export CUDA_VISIBLE_DEVICES=0
python test_final.py \
  --config logs/best_run/config.yaml \
  --checkpoint logs/best_run/checkpoints/gnn_best.pt \
  --output logs/best_run/predictions_best.csv \
  --exp_name best_run
```

Predictions are written to `logs/best_run/predictions_best.csv`. Inference takes approximately one minute on the reference GPU. Minor numerical variation may occur because of floating-point and GPU-level nondeterminism.

## Training from Scratch

### 1. Extract H&E features

Place `resnet50-0676ba61.pth` under `data/pretrained_models/`, confirm the paths in `cfgs/gnn.yaml`, and run:

```bash
bash scripts/data_processing.sh
```

Generated features are saved in `data/extracted_features/`.

### 2. Train the multimodal GNN

```bash
bash scripts/train.sh
```

By default, experiment artifacts are written to `logs/run_01/`, including checkpoints, the resolved configuration, metrics, fitted scalers, and training-history plots.

### 3. Generate final predictions

```bash
bash scripts/test_final.sh
```

The default output is `logs/run_01/predictions_run_01_final.csv`.

## Experiment configuration

The [main YAML configuration](cfgs/gnn.yaml) controls preprocessing, graph radius, neighborhood size, fusion, training, and regularization. To run an ablation, disable H&E or cell-abundance features, change the graph neighborhood, or remove a regularizer. Set a distinct `EXP_NAME` in the training and prediction scripts for each run to keep checkpoints and predictions separate. The downloaded `best_run` configuration records the settings for the ranked submission.

## Acknowledgements

Thanks to the STP Open Challenge organizers for providing the challenge datasets and evaluation infrastructure.
