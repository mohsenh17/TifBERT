# TifBERT

## Repository Structure

This repository implements **TifBERT**, a transformer-based framework for learning transferable transcriptomic representations from bulk RNA-seq data using TF-IDF-based gene ordering. The codebase is organized to clearly separate data processing, model definition, training, inference, and evaluation.

```bash
.
├── TifBERT/                # Core library
│   ├── config/             # Configuration loading utilities
│   ├── data/               # Data cleaning, preprocessing, splitting, and transformations
│   ├── down_stream/        # All down stream task train, test and eval
│   ├── eval/               # Evaluation and visualization modules
│   ├── inference/          # Inference and downstream evaluation pipelines
│   ├── model/              # Model architectures and dataset definitions
│   ├── notebooks/          # Exploratory and debugging notebooks
│   ├── tokenization/       # Tokenizer training and gene-to-token mapping
│   └── train/              # Pretraining and fine-tuning routines
│
├── configs/                # YAML configuration files for different datasets and tasks
├── scripts/                # Standalone data processing and analysis scripts
└── README.md               # Project documentation
```


### Core Package: `TifBERT/`

#### `config/`
Utilities for loading and managing experiment configurations.

- `load_config.py`: Parses YAML configuration files and initializes runtime settings.

#### `data/`
Modules for preparing transcriptomic data prior to modeling.

- `cleaning.py`: Expression matrix cleaning and filtering  
- `preprocessing.py`: Normalization, log transforms, and feature preparation  
- `splitting.py`: Train/validation/test splits  
- `clustering.py`: Gene or sample clustering utilities  
- `text_processing.py`: Conversion of gene expression to token sequences  
- `transforms.py`: TF-IDF, Z-score, and related transformations  
- `metadata.py`, `utils.py`: Helper functions and metadata handling  

#### `model/`
Model architectures and dataset abstractions.

- `gene_bert.py`: Core TifBERT transformer architecture  
- `gene_bert_feature.py`: Feature-level prediction variant  
- `dataset.py`: PyTorch dataset definitions for gene sequences  

#### `train/`
Training and pretraining pipelines.

- `pretrain_bert.py`: Masked language model pretraining  
- `pretrain_bert_feature.py`: Feature estimation pretraining  
- `train_utils.py`: Training utilities, logging, and checkpointing  

#### `tokenization/`
Gene tokenization and vocabulary construction.

- `train_tokenizer.py`: Learns gene vocabularies and token mappings  

#### `inference/`
Model inference and evaluation pipelines.

- `bert_feature_prediction.py`: Gene-level expression estimation  
- `evaluator.py`: Evaluation utilities for downstream tasks  

#### `eval/`
Quantitative and qualitative evaluation of learned representations, including:
- Manifold visualizations (UMAP, t-SNE, PCA)
- Centroid and Procrustes alignment analyses
- Pearson correlation and variance analyses
- Permutation and gene-order sensitivity studies

---

### Configuration Files: `configs/`
YAML configuration files controlling data sources, model hyperparameters, and training setups.

- `config.yaml`: Default configuration  
- `config_GTEx.yaml`: GTEx-specific configuration  
- `config_feature.yaml`: Feature-estimation setup  

### Scripts: `scripts/`
Standalone scripts for dataset preparation and analysis, particularly for TCGA and GTEx. Includes:
- Gene ID mapping and filtering  
- TF-IDF and Z-score transformations  
- Gene chunking and passage construction  
- Dataset splitting and subsampling  
- Metadata augmentation (e.g., cancer type, tissue labels)

These scripts are intended to be run independently and are not required during model training once datasets are prepared.

## Usage
### Pretraining (Masked Language Modeling)

The transformer is pretrained using a masked gene modeling objective. (We use slurm configurations to run this on cluster here we show a simple way to to train in python)

```bash
python TifBERT/train/pretrain_bert.py \
  --config configs/config.yaml
```

### Fine-Tuning (Expression Estimation)

For feature-level masked modeling:

```bash
python TifBERT/train/pretrain_bert_feature.py \
  --config configs/config_feature.yaml
```

Checkpoints are saved automatically to the output directory specified in the configuration file.

### Prediction

The pretrained model can be fine-tuned to estimate continuous gene-level expression values.

```bash


python TifBERT/inference/bert_feature_prediction.py \
  --config configs/config_feature.yaml \
```

### Data Availability

The dataset and associated files are available on Google Drive:

[https://drive.google.com/drive/folders/1f2HsfaDCi5aMaE6l--bC5Avsf02BE_Ul?usp=drive_link](https://drive.google.com/drive/folders/1f2HsfaDCi5aMaE6l--bC5Avsf02BE_Ul?usp=drive_link)


### Baseline analysis
The code implementing the alternative architectures used for baseline analysis and comparative evaluation is available in the TifBERT Baseline repository. https://github.com/mohsenh17/TifBERT_baseLine
