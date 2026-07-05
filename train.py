import csv
import os
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from config import Config
from dataset import make_dataloaders
from model.af_dti import AFDTI
from utils import calculate_metrics, metric_value, setup_seed


def move_batch_to_device(batch, device):
    out = {}
    for key, value in batch.items():
        if key in {"drug_key", "target_key"}:
            out[key] = value
        elif hasattr(value, "to"):
            out[key] = value.to(device)
        else:
            out[key] = value
    return out


def evaluate(model, loader, device):
    model.eval()
    all_logits = []
    all_labels = []
    total_loss = 0.0
    criterion = nn.BCEWithLogitsLoss()
    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            logits = model(batch)
            labels = batch["label"].float()
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.shape[0]
            all_logits.extend(logits.detach().cpu().numpy().reshape(-1).tolist())
            all_labels.extend(labels.detach().cpu().numpy().reshape(-1).tolist())

    metrics = calculate_metrics(all_labels, all_logits)
    metrics["loss"] = total_loss / max(1, len(all_labels))
    return metrics


def positive_weight_from_train_csv(hp):
    if not hp.use_pos_weight:
        return None
    frame = pd.read_csv(Path(hp.split_dir) / "train.csv", usecols=[hp.label_col])
    labels = frame[hp.label_col].astype(float)
    positives = float(labels.sum())
    negatives = float(len(labels) - positives)
    if positives <= 0:
        return None
    return torch.tensor([negatives / positives], dtype=torch.float32)


def train():
    hp = Config()
    os.environ["CUDA_VISIBLE_DEVICES"] = hp.cuda
    hp.ensure_output_dirs()
    setup_seed(hp.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, valid_loader, test_loader = make_dataloaders(hp)
    has_valid = valid_loader is not None

    model = AFDTI(
        drug_seq_dim=hp.drug_vec_dim,
        protein_seq_dim=hp.protvec_dim,
        drug_graph_dim=hp.unimol_dim,
        protein_graph_dim=hp.protvec_dim,
        model_dim=hp.model_dim,
        graph_hidden_dim=hp.graph_hidden_dim,
        seq_layers=hp.seq_layers,
        seq_heads=hp.seq_heads,
        graph_layers=hp.graph_layers,
        graph_heads=hp.graph_heads,
        seq_feedforward_dim=hp.seq_feedforward_dim,
        drug_max_len=hp.drug_max_len,
        protein_max_len=hp.prot_max_len,
        dropout=hp.dropout,
        use_global_vectors=hp.use_global_vectors,
    ).to(device)

    pos_weight = positive_weight_from_train_csv(hp)
    if pos_weight is not None:
        pos_weight = pos_weight.to(device)
        print(f"Using BCE pos_weight={pos_weight.item():.4f}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp.Learning_rate, weight_decay=hp.weight_decay)

    config_tag = (
        f"bs{hp.batch_size}"
        f"-d{hp.model_dim}"
        f"-sl{hp.seq_layers}"
        f"-gl{hp.graph_layers}"
        f"-gh{hp.graph_hidden_dim}"
    )
    if hp.run_tag:
        config_tag = f"{config_tag}-{hp.run_tag}"
    run_name = f"{hp.dataset}-{hp.running_set}-af-dti-{config_tag}"
    model_path = Path(hp.model_dir) / f"{run_name}.pth"
    log_path = Path(hp.log_dir) / f"{run_name}.csv"

    best_score = -float("inf")
    patience = 0
    history = []
    print(f"Dataset={hp.dataset}, split={hp.running_set}, device={device}")
    print(
        "AF-DTI model: "
        f"batch={hp.batch_size}, "
        f"workers={hp.num_workers}, "
        f"drug_len={hp.drug_max_len}, "
        f"protein_len={hp.prot_max_len}, "
        f"dim={hp.model_dim}, "
        f"seq_heads={hp.seq_heads}, "
        f"graph_layers={hp.graph_layers}, "
        f"test_each_epoch={hp.eval_test_each_epoch}, "
        f"save_best_by_test={hp.save_best_by_test}"
    )
    if not has_valid:
        print("No valid.csv found for this split. Training for fixed epochs and evaluating test only.")

    for epoch in range(1, hp.Epoch + 1):
        model.train()
        total_loss = 0.0
        total_count = 0
        train_logits = []
        train_labels = []

        for batch in train_loader:
            batch = move_batch_to_device(batch, device)
            labels = batch["label"].float()
            logits = model(batch)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item() * labels.shape[0]
            total_count += labels.shape[0]
            train_logits.extend(logits.detach().cpu().numpy().reshape(-1).tolist())
            train_labels.extend(labels.detach().cpu().numpy().reshape(-1).tolist())

        train_metrics = calculate_metrics(train_labels, train_logits)
        train_metrics["loss"] = total_loss / max(1, total_count)
        valid_metrics = evaluate(model, valid_loader, device) if has_valid else {}
        test_metrics = evaluate(model, test_loader, device) if hp.eval_test_each_epoch else {}
        row = {"epoch": epoch, **{f"train_{key}": value for key, value in train_metrics.items()}}
        if has_valid:
            row.update({f"valid_{key}": value for key, value in valid_metrics.items()})
        if test_metrics:
            row.update({f"test_{key}": value for key, value in test_metrics.items()})
        history.append(row)

        if has_valid:
            message = (
                f"Epoch {epoch:03d} "
                f"train_loss={train_metrics['loss']:.4f} "
                f"valid_loss={valid_metrics['loss']:.4f} "
                f"valid_auc={valid_metrics['auc']:.4f} "
                f"valid_aupr={valid_metrics['aupr']:.4f}"
            )
            if test_metrics:
                message += (
                    f" test_loss={test_metrics['loss']:.4f} "
                    f"test_auc={test_metrics['auc']:.4f} "
                    f"test_aupr={test_metrics['aupr']:.4f} "
                    f"test_precision={test_metrics['precision']:.4f} "
                    f"test_recall={test_metrics['recall']:.4f}"
                )
            print(message)
            score = metric_value(valid_metrics, hp.monitor_metric)
        else:
            message = (
                f"Epoch {epoch:03d} "
                f"train_loss={train_metrics['loss']:.4f} "
                f"train_auc={train_metrics['auc']:.4f} "
                f"train_aupr={train_metrics['aupr']:.4f}"
            )
            if test_metrics:
                message += (
                    f" test_loss={test_metrics['loss']:.4f} "
                    f"test_auc={test_metrics['auc']:.4f} "
                    f"test_aupr={test_metrics['aupr']:.4f} "
                    f"test_precision={test_metrics['precision']:.4f} "
                    f"test_recall={test_metrics['recall']:.4f}"
                )
            print(message)
            score = metric_value(test_metrics, hp.monitor_metric) if hp.save_best_by_test and test_metrics else epoch

        if (has_valid and score > best_score) or (not has_valid):
            best_score = score
            patience = 0
            torch.save(model.state_dict(), model_path)
            if has_valid or hp.save_best_by_test:
                print(f"Saved best model to {model_path}")
        else:
            patience += 1
            if has_valid and patience > hp.max_patience:
                print(f"Early stopping at epoch {epoch}")
                break

    with open(log_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    print(f"Saved training log to {log_path}")

    model.load_state_dict(torch.load(model_path, map_location=device))
    test_metrics = evaluate(model, test_loader, device)
    test_path = Path(hp.log_dir) / f"Test-{run_name}.csv"
    with open(test_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(test_metrics.keys()))
        writer.writeheader()
        writer.writerow(test_metrics)
    print(f"Test metrics: {test_metrics}")
    print(f"Saved test metrics to {test_path}")


if __name__ == "__main__":
    train()
