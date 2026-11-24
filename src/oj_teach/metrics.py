"""Binary classification metrics, computed from counts."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def wilson(successes: int, total: int, z: float = 1.96) -> list[float] | None:
    """95% Wilson interval for a proportion. None when there is nothing to measure."""
    if total == 0:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def classification_report(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    predicted = scores >= threshold
    actual = labels.astype(bool)
    tp = int(np.sum(predicted & actual))
    tn = int(np.sum(~predicted & ~actual))
    fp = int(np.sum(predicted & ~actual))
    fn = int(np.sum(~predicted & actual))
    total = tp + tn + fp + fn
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {
        "n": total,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": (tp + tn) / total if total else None,
        "accuracy_95ci": wilson(tp + tn, total),
        "precision": precision,
        "precision_95ci": wilson(tp, tp + fp),
        "recall": recall,
        "recall_95ci": wilson(tp, tp + fn),
        "specificity": tn / (tn + fp) if tn + fp else None,
        "f1": f1,
        "threshold": threshold,
    }


def best_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """The threshold with the highest F1. Call this on validation data only."""
    candidates = np.unique(np.round(scores, 3))
    best, best_f1 = 0.5, -1.0
    for candidate in candidates:
        f1 = classification_report(labels, scores, float(candidate))["f1"] or 0.0
        if f1 > best_f1:
            best, best_f1 = float(candidate), f1
    return best
