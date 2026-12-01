"""Evaluation metrics and multi-run aggregation utilities."""

from __future__ import annotations

from typing import Dict, List
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_anomaly_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
) -> Dict[str, object]:
    """Compute ROC-AUC, PR-AUC, F1, Precision, Recall, and Confusion Matrix."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    scores = np.asarray(scores).astype(float)

    unique_classes = np.unique(y_true)
    if len(unique_classes) < 2:
        roc_auc = float("nan")
        pr_auc = float("nan")
    else:
        roc_auc = float(roc_auc_score(y_true, scores))
        pr_auc = float(average_precision_score(y_true, scores))

    f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    precision = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    recall = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "confusion_matrix": cm.tolist(),
    }


def aggregate_run_metrics(runs: List[Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    """Compute mean and standard deviation across multiple independent runs."""
    scalar_keys = ["roc_auc", "pr_auc", "f1", "precision", "recall"]
    summary: Dict[str, Dict[str, float]] = {}

    for key in scalar_keys:
        vals = np.array([float(r[key]) for r in runs], dtype=float)
        valid = vals[np.isfinite(vals)]
        if valid.size == 0:
            summary[key] = {"mean": float("nan"), "std": float("nan")}
        else:
            summary[key] = {
                "mean": float(np.mean(valid)),
                "std": float(np.std(valid, ddof=0)),
            }
    return summary
