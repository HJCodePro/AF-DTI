# AF-DTI

AF-DTI is an alignment-then-fusion framework for drug-target interaction prediction. It combines drug sequence, protein sequence, drug molecular graph, and protein contact graph views with cross-view alignment and cross-conditioned fusion.

## Overview

- Drug sequence view: ChemBERTa features from SMILES.
- Protein sequence view: ESM-C residue features.
- Drug graph view: RDKit molecular graph with Uni-Mol atom representations, with an RDKit fallback.
- Protein graph view: ESM2 contact map with ESM-C residue node features.
- Prediction model: Transformer sequence summaries, GATv2 graph summaries, bidirectional cross-attention alignment, and final cross-conditioned fusion.

## Repository Layout

```text
AF-DTI/
  config.py                         Runtime configuration
  dataset.py                        Feature-backed dataset and dataloaders
  train.py                          Main training entry
  utils.py                          Metrics and reproducibility helpers
  prepare_data.py                   Benchmark split conversion
  extract_features.py               ChemBERTa, ESM-C, ESM2, Uni-Mol feature extraction
  extract_features_rdkit.py         Feature extraction with RDKit graph fallback
  model/
    af_dti.py                       AF-DTI model
  data/
    README.md                       Expected data layout
```

Large datasets, pretrained feature caches, checkpoints, and logs are not included.

## Installation

Install PyTorch and PyTorch Geometric according to your CUDA version first, then install the remaining packages:

```bash
pip install -r requirements.txt
```

The feature extraction scripts require local or downloadable ChemBERTa, ESM-C, ESM2, and Uni-Mol dependencies. If these features are already prepared, training only needs PyTorch, PyG, pandas, numpy, scikit-learn, and tqdm.

## Data Layout

AF-DTI expects the following files:

```text
data/
  datasets/
    <dataset>/
      <dataset>_drugs.csv
      <dataset>_prots.csv
      random/
        train.csv
        valid.csv
        test.csv
      cold/
        train.csv
        valid.csv
        test.csv
  pretrained/
    <dataset>/
      <dataset>_chem_pretrained.pkl
      <dataset>_esmc_pretrain.pkl
      <dataset>_esm2_contact_map.pkl
      <dataset>_unimol_h_drug_graphs.pkl
```

Supported dataset names are configured by file layout rather than hard-coded. The original experiments used BindingDB, BioSNAP, C. elegans, and Human.

## Prepare Benchmark Splits

Use this only when starting from a source benchmark directory structure:

```bash
export AFDTI_SOURCE_ROOT=/path/to/source_benchmark_root
python prepare_data.py --datasets bindingdb,biosnap,celegans,human --source-splits random,cold
```

This script preserves existing split files and converts them into the AF-DTI CSV layout.

## Extract Features

Example:

```bash
export AFDTI_DATASET=bindingdb
export AFDTI_SPLIT=random
export AFDTI_DATA_HOME=/path/to/AF-DTI/data

python extract_features_rdkit.py --parts chem,esmc,unimol
python extract_features.py --parts contact
```

Useful environment variables:

```bash
export CHEMBERTA_MODEL=/path/to/ChemBERTa-77M-MTR
export ESMC_MODEL=esmc_600m
export ESM2_MODEL=/path/to/esm2_t36_3B_UR50D.pt
export AFDTI_CONTACT_MAX_LEN=1000
```

If contact maps are unavailable, set `AFDTI_REQUIRE_CONTACT=0`; the protein graph branch will use sequential residue edges.

## Train

```bash
export AFDTI_DATASET=bindingdb
export AFDTI_SPLIT=random
export AFDTI_BATCH_SIZE=64
export AFDTI_EPOCH=100
export AFDTI_GRAPH_LAYERS=4
export CUDA_VISIBLE_DEVICES=0

python train.py
```

Outputs are written to:

```text
outputs/model/
outputs/log/
```

## Common Configuration

```bash
export AFDTI_DATA_HOME=/path/to/AF-DTI/data
export AFDTI_DATA_ROOT=/path/to/AF-DTI/data/datasets
export AFDTI_FEATURE_ROOT=/path/to/AF-DTI/data/pretrained
export AFDTI_OUTPUT_ROOT=/path/to/AF-DTI/outputs
export AFDTI_DRUG_MAX_LEN=100
export AFDTI_PROT_MAX_LEN=1000
export AFDTI_DIM=128
export AFDTI_SEQ_HEADS=8
export AFDTI_GRAPH_LAYERS=4
```

## Citation

The manuscript title currently used for this project is:

```text
AF-DTI: Alignment-then-Fusion of Sequence and Structural Views for Drug-Target Interaction Prediction
```
