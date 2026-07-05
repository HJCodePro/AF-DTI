# Data Directory

This directory is intentionally empty in the open-source release.

Expected layout:

```text
data/
  datasets/
    <dataset>/
      <dataset>_drugs.csv
      <dataset>_prots.csv
      random/train.csv
      random/valid.csv
      random/test.csv
  pretrained/
    <dataset>/
      <dataset>_chem_pretrained.pkl
      <dataset>_esmc_pretrain.pkl
      <dataset>_esm2_contact_map.pkl
      <dataset>_unimol_h_drug_graphs.pkl
```

Use `prepare_data.py` to convert benchmark splits, then run the feature extraction scripts or place precomputed feature caches here.
