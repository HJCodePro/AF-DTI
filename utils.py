import random

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def setup_seed(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def calculate_metrics(labels, logits):
    labels = np.asarray(labels).astype(int)
    logits = np.asarray(logits, dtype=np.float32)
    scores = 1.0 / (1.0 + np.exp(-logits))
    preds = (scores >= 0.5).astype(int)

    metrics = {
        "acc": accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, zero_division=0),
        "recall": recall_score(labels, preds, zero_division=0),
        "f1": f1_score(labels, preds, zero_division=0),
    }
    if len(np.unique(labels)) == 2:
        metrics["auc"] = roc_auc_score(labels, scores)
        metrics["aupr"] = average_precision_score(labels, scores)
    else:
        metrics["auc"] = float("nan")
        metrics["aupr"] = float("nan")
    return metrics


def metric_value(metrics, name):
    value = metrics.get(name, float("nan"))
    if np.isnan(value):
        return -float("inf")
    return value
