"""Grouped cross-validation on train and validation images. Never reads test images.

Each fold is scored by a model whose epoch and threshold were chosen on a
different fold, so no scored image took part in any choice about its model.
"""
from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
from PIL import Image

from .evaluate import fit_logistic, metadata_features
from .metrics import classification_report
from .split import dhash, near_duplicate_groups
from .task import Task, read_json, write_json
from .train import fit, load_images, predict_scores

RULES = ("standard", "strict")


def thumbnail(image: Image.Image) -> np.ndarray:
    pixels = np.asarray(image.convert("L").resize((8, 8), Image.BILINEAR), dtype=np.float64).ravel()
    centered = pixels - pixels.mean()
    length = np.sqrt((centered**2).sum())
    return centered / length if length else centered


def grouping(hashes: np.ndarray, thumbs: np.ndarray, bits: int, strict: bool) -> list[int]:
    """Standard: hash only. Strict: also joins looser hash matches with alike thumbnails."""
    parent = near_duplicate_groups(hashes, bits)
    if not strict:
        return parent

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for i in range(len(hashes) - 1):
        near = np.count_nonzero(hashes[i + 1 :] != hashes[i], axis=1) <= 10
        alike = np.einsum("ij,j->i", thumbs[i + 1 :], thumbs[i]) >= 0.98
        for offset in np.flatnonzero(near & alike):
            parent[find(i)] = find(i + 1 + int(offset))
    return [find(i) for i in range(len(hashes))]


def assign_folds(labels: np.ndarray, groups: list[int], folds: int, seed: int) -> np.ndarray:
    """Place whole groups, each in the fold holding fewest images of its label."""
    order = sorted(set(groups))
    random.Random(seed).shuffle(order)
    ids = np.array(groups)
    result = np.full(len(labels), -1)
    counts = np.zeros((folds, 2), dtype=int)
    for group in order:
        index = np.flatnonzero(ids == group)
        fold = int(np.argmin(counts[:, int(labels[index[0]])]))
        result[index] = fold
        for label in labels[index]:
            counts[fold, int(label)] += 1
    return result


def cross_validate(task: Task, folds: int = 5, rule: str = "strict", epochs: int | None = None) -> dict[str, Any]:
    if folds < 3:
        raise ValueError("At least 3 folds are needed: train, choose and score must differ.")
    task.require_rights()
    split = read_json(task.split_path)
    rows = split["splits"]["train"] + split["splits"]["validation"]
    images, labels = load_images(task, rows)
    pictures = [Image.fromarray(image) for image in images]
    groups = grouping(
        np.stack([dhash(p) for p in pictures]), np.stack([thumbnail(p) for p in pictures]),
        task.config["split"]["near_duplicate_bits"], rule == "strict",
    )
    seed = task.config["train"]["seed"]
    fold_of = assign_folds(labels, groups, folds, seed)
    facts = {r["sha256"]: r for r in read_json(task.fetch_report_path)["records"] if r["status"] == "ok"}
    metadata = metadata_features(rows, facts)

    predicted = np.zeros(len(rows), dtype=bool)
    shortcut = np.zeros(len(rows), dtype=bool)
    fold_reports = []
    for fold in range(folds):
        choose = (fold + 1) % folds
        fit_on = (fold_of != fold) & (fold_of != choose)
        model, threshold, _ = fit(
            task, images[fit_on], labels[fit_on], images[fold_of == choose], labels[fold_of == choose],
            epochs, seed + fold, task.checkpoint_dir / f"crossval-{rule}-{folds}-fold{fold}.pt",
        )
        held = fold_of == fold
        scores = predict_scores(model, images[held])
        predicted[held] = scores >= threshold
        fold_reports.append(classification_report(labels[held], scores, threshold))
        mean, std = metadata[fit_on].mean(0), metadata[fit_on].std(0) + 1e-9
        weights = fit_logistic((metadata[fit_on] - mean) / std, labels[fit_on].astype(float))
        design = np.hstack([(metadata[held] - mean) / std, np.ones((int(held.sum()), 1))])
        shortcut[held] = 1 / (1 + np.exp(-np.einsum("ij,j->i", design, weights))) >= 0.5

    misled = shortcut != labels.astype(bool)
    accuracies = [report["accuracy"] for report in fold_reports]
    result = {
        "rule": rule, "folds": folds, "images": len(rows), "groups": len(set(groups)), "seed": seed,
        "epochs": int(epochs or task.config["train"]["epochs"]), "torch": torch.__version__,
        "pooled": classification_report(labels, predicted.astype(float), 0.5),
        "fold_accuracy": {"min": min(accuracies), "max": max(accuracies), "each": accuracies},
        "metadata_only": classification_report(labels, shortcut.astype(float), 0.5),
        "images_where_metadata_is_wrong": classification_report(
            labels[misled], predicted[misled].astype(float), 0.5
        ),
        "test_images_used": 0,
    }
    write_json(task.results_dir / f"crossval-{rule}.json", result)
    return result
