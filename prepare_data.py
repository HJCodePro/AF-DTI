import argparse
import json
from collections import OrderedDict
from pathlib import Path

import pandas as pd

from config import Config


DEFAULT_DATASETS = ("bindingdb", "biosnap", "celegans", "human")
DEFAULT_SOURCE_SPLITS = ("random", "cold", "cluster")
SPLIT_NAMES = ("train", "valid", "test")
SPLIT_FILE_CANDIDATES = {
    "train": ("train.csv",),
    "valid": ("valid.csv", "val.csv"),
    "test": ("test.csv",),
}


def parse_csv_list(value):
    if not value:
        return []
    return [item.strip().lower() for item in value.split(",") if item.strip()]


def clean_frame(frame):
    unnamed = [col for col in frame.columns if str(col).lower().startswith("unnamed")]
    if unnamed:
        frame = frame.drop(columns=unnamed)
    return frame


def read_indexed_values(path, value_col):
    frame = clean_frame(pd.read_csv(path))
    columns = {str(col).lower(): col for col in frame.columns}
    index_col = columns.get("index", columns.get("id", frame.columns[0]))
    value_col = columns.get(value_col.lower(), value_col if value_col in frame.columns else frame.columns[-1])
    values = {}
    for _, row in frame.iterrows():
        values[int(row[index_col])] = str(row[value_col])
    return values


def normalize_label(value):
    label = int(float(value))
    if label not in (0, 1):
        raise ValueError(f"Expected binary label 0/1, got {value!r}")
    return label


def find_existing_split_csv(split_dir, split_name):
    for filename in SPLIT_FILE_CANDIDATES[split_name]:
        path = split_dir / filename
        if path.exists():
            return path
    return None


def triples_from_plain_csv(path):
    frame = clean_frame(pd.read_csv(path))
    lower_to_col = {str(col).lower(): col for col in frame.columns}
    smiles_col = lower_to_col.get("smiles", lower_to_col.get("compound_iso_smiles"))
    protein_col = lower_to_col.get("protein", lower_to_col.get("target_sequence"))
    label_col = lower_to_col.get("y", lower_to_col.get("interaction", lower_to_col.get("interactions")))
    if smiles_col is None or protein_col is None or label_col is None:
        raise ValueError(f"Cannot identify SMILES/protein/label columns in {path}: {frame.columns.tolist()}")

    triples = []
    for _, row in frame.iterrows():
        triples.append(
            {
                "smiles": str(row[smiles_col]),
                "sequence": str(row[protein_col]),
                "interaction": normalize_label(row[label_col]),
            }
        )
    return triples


def triples_from_index_files(split_dir):
    samples_path = split_dir / "samples.csv"
    smiles_path = split_dir / "smiles.csv"
    sequence_path = split_dir / "sequence.csv"
    missing = [str(path) for path in (samples_path, smiles_path, sequence_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing indexed split files: {missing}")

    smiles_dict = read_indexed_values(smiles_path, "smiles")
    sequence_dict = read_indexed_values(sequence_path, "sequence")
    samples = clean_frame(pd.read_csv(samples_path))
    lower_to_col = {str(col).lower(): col for col in samples.columns}
    smiles_col = lower_to_col.get("smiles")
    sequence_col = lower_to_col.get("sequence")
    label_col = lower_to_col.get("interactions", lower_to_col.get("interaction", lower_to_col.get("y")))
    if smiles_col is None or sequence_col is None or label_col is None:
        raise ValueError(f"Cannot identify sample columns in {samples_path}: {samples.columns.tolist()}")

    triples = []
    for _, row in samples.iterrows():
        local_smiles_id = int(row[smiles_col])
        local_sequence_id = int(row[sequence_col])
        triples.append(
            {
                "smiles": smiles_dict[local_smiles_id],
                "sequence": sequence_dict[local_sequence_id],
                "interaction": normalize_label(row[label_col]),
                "source_smiles_index": local_smiles_id,
                "source_sequence_index": local_sequence_id,
            }
        )
    return triples


def load_source_split(source_dataset_split_dir, split_name):
    split_dir = source_dataset_split_dir / split_name
    split_csv = find_existing_split_csv(split_dir, split_name)
    if split_csv is not None:
        return triples_from_plain_csv(split_csv), split_csv
    return triples_from_index_files(split_dir), split_dir


def maybe_drop_dot_smiles(source_split_to_triples):
    filtered = {}
    removed = {}
    for source_split, split_to_triples in source_split_to_triples.items():
        filtered[source_split] = {}
        removed[source_split] = {}
        for split_name, triples in split_to_triples.items():
            kept = [item for item in triples if "." not in item["smiles"]]
            filtered[source_split][split_name] = kept
            removed[source_split][split_name] = len(triples) - len(kept)
    return filtered, removed


def assign_global_ids(source_split_to_triples, source_splits):
    drug_ids = OrderedDict()
    protein_ids = OrderedDict()
    output_rows = {}

    for source_split in source_splits:
        output_rows[source_split] = {}
        for split_name in SPLIT_NAMES:
            rows = []
            for item in source_split_to_triples[source_split][split_name]:
                smiles = item["smiles"]
                sequence = item["sequence"]
                if smiles not in drug_ids:
                    drug_ids[smiles] = str(len(drug_ids))
                if sequence not in protein_ids:
                    protein_ids[sequence] = str(len(protein_ids))
                rows.append(
                    {
                        "drug_key": drug_ids[smiles],
                        "compound_iso_smiles": smiles,
                        "target_key": protein_ids[sequence],
                        "target_sequence": sequence,
                        "interaction": item["interaction"],
                        "source_smiles_index": item.get("source_smiles_index", ""),
                        "source_sequence_index": item.get("source_sequence_index", ""),
                    }
                )
            output_rows[source_split][split_name] = rows

    drug_rows = [
        {"drug_key": drug_id, "compound_iso_smiles": smiles}
        for smiles, drug_id in drug_ids.items()
    ]
    protein_rows = [
        {"target_key": protein_id, "target_sequence": sequence}
        for sequence, protein_id in protein_ids.items()
    ]
    return output_rows, drug_rows, protein_rows


def summarize_rows(rows):
    positives = sum(int(row["interaction"]) for row in rows)
    total = len(rows)
    return {"total": total, "positive": positives, "negative": total - positives}


def convert_dataset(dataset, requested_source_splits, args, hp):
    source_root = Path(args.source_root or hp.source_root).resolve()
    output_root = Path(args.output_root or hp.data_root).resolve()
    dataset_source_dir = source_root / dataset
    if not dataset_source_dir.exists():
        raise FileNotFoundError(f"Source dataset directory not found: {dataset_source_dir}")

    available_source_splits = [
        source_split
        for source_split in requested_source_splits
        if (dataset_source_dir / source_split).exists()
    ]
    if not available_source_splits:
        print(f"Skip {dataset}: none of {requested_source_splits} exists under {dataset_source_dir}")
        return None

    source_split_to_triples = {}
    sources = {}
    for source_split in available_source_splits:
        source_dataset_split_dir = dataset_source_dir / source_split
        source_split_to_triples[source_split] = {}
        sources[source_split] = {}
        for split_name in SPLIT_NAMES:
            triples, source = load_source_split(source_dataset_split_dir, split_name)
            source_split_to_triples[source_split][split_name] = triples
            sources[source_split][split_name] = str(source)

    removed_dot_smiles = None
    if args.drop_dot_smiles:
        source_split_to_triples, removed_dot_smiles = maybe_drop_dot_smiles(source_split_to_triples)

    output_rows, drug_rows, protein_rows = assign_global_ids(source_split_to_triples, available_source_splits)
    dataset_dir = output_root / dataset
    dataset_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(drug_rows).to_csv(dataset_dir / f"{dataset}_drugs.csv", index=False)
    pd.DataFrame(protein_rows).to_csv(dataset_dir / f"{dataset}_prots.csv", index=False)

    split_summaries = {}
    for source_split in available_source_splits:
        running_set = source_split
        split_dir = dataset_dir / running_set
        split_dir.mkdir(parents=True, exist_ok=True)
        for split_name, filename in (("train", "train.csv"), ("valid", "valid.csv"), ("test", "test.csv")):
            pd.DataFrame(output_rows[source_split][split_name]).to_csv(split_dir / filename, index=False)

        split_summary = {
            name: summarize_rows(rows)
            for name, rows in output_rows[source_split].items()
        }
        split_summaries[source_split] = split_summary
        metadata = {
            "dataset": dataset,
            "source_split": source_split,
            "running_set": running_set,
            "source_root": str(source_root),
            "source_files": sources[source_split],
            "output_dataset_dir": str(dataset_dir),
            "output_split_dir": str(split_dir),
            "unique_drugs": len(drug_rows),
            "unique_proteins": len(protein_rows),
            "splits": split_summary,
            "drop_dot_smiles": bool(args.drop_dot_smiles),
            "removed_dot_smiles": None if removed_dot_smiles is None else removed_dot_smiles[source_split],
            "note": "Uses existing split files; no new shuffle or split is performed.",
        }
        with open(split_dir / "metadata.json", "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)

    summary = {
        "dataset": dataset,
        "converted_source_splits": available_source_splits,
        "output_dataset_dir": str(dataset_dir),
        "unique_drugs": len(drug_rows),
        "unique_proteins": len(protein_rows),
        "splits": split_summaries,
    }
    with open(dataset_dir / "metadata_all.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Convert benchmark split files to AF-DTI CSV format.")
    parser.add_argument("--dataset", default=None, help="Single dataset name. Default comes from AFDTI_DATASET.")
    parser.add_argument("--datasets", default=None, help="Comma-separated dataset names for batch conversion.")
    parser.add_argument("--all-datasets", action="store_true", help="Convert bindingdb,biosnap,celegans,human.")
    parser.add_argument("--source-split", default="random", help="Single source split for backward-compatible single conversion.")
    parser.add_argument("--source-splits", default=None, help="Comma-separated source splits. Default with --all-datasets: random,cold,cluster.")
    parser.add_argument("--source-root", default=None, help="Path to the source benchmark dataset root.")
    parser.add_argument("--output-root", default=None, help="Output AF-DTI datasets root.")
    parser.add_argument("--drop-dot-smiles", action="store_true", help="Optional filter for SMILES containing '.'. Off by default.")
    return parser.parse_args()


def main():
    hp = Config()
    args = parse_args()

    if args.all_datasets:
        datasets = list(DEFAULT_DATASETS)
    elif args.datasets:
        datasets = parse_csv_list(args.datasets)
    else:
        datasets = [args.dataset or hp.dataset]

    if args.source_splits:
        source_splits = parse_csv_list(args.source_splits)
    elif args.all_datasets or args.datasets:
        source_splits = list(DEFAULT_SOURCE_SPLITS)
    else:
        source_splits = [args.source_split.lower()]

    all_summaries = []
    for dataset in datasets:
        summary = convert_dataset(dataset, source_splits, args, hp)
        if summary is not None:
            all_summaries.append(summary)

    output_root = Path(args.output_root or hp.data_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    with open(output_root / "metadata_all_datasets.json", "w", encoding="utf-8") as handle:
        json.dump(all_summaries, handle, indent=2)


if __name__ == "__main__":
    main()
