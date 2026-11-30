"""Measure the exported model on held-out images, with checks for shortcut learning."""
from __future__ import annotations

import datetime as dt
import json
import platform
import time
from typing import Any

import numpy as np
from PIL import Image

from .metrics import classification_report
from .predictor import Predictor
from .preprocess import degrade, to_array
from .task import Task, read_json, write_json
from .train import load_images


def metadata_features(rows: list[dict[str, str]], facts: dict[str, dict[str, Any]]) -> np.ndarray:
    values = [
        [
            np.log(facts[row["sha256"]]["width"]),
            np.log(facts[row["sha256"]]["height"]),
            np.log(facts[row["sha256"]]["bytes"]),
        ]
        for row in rows
    ]
    return np.array(values, dtype=np.float64)


def fit_logistic(x: np.ndarray, y: np.ndarray, steps: int = 2000, rate: float = 0.1) -> np.ndarray:
    design = np.hstack([x, np.ones((len(x), 1))])
    weights = np.zeros(design.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.einsum("ij,j->i", design, weights)))
        weights -= rate * np.einsum("ij,i->j", design, p - y) / len(y)
    return weights


def metadata_baseline(task: Task, split: dict[str, Any]) -> dict[str, Any]:
    """How well file size and dimensions alone predict the label, with no pixels."""
    facts = {r["sha256"]: r for r in read_json(task.fetch_report_path)["records"] if r["status"] == "ok"}
    positive = task.labels[1]
    train, test = split["splits"]["train"], split["splits"]["test"]
    train_x, test_x = metadata_features(train, facts), metadata_features(test, facts)
    mean, std = train_x.mean(0), train_x.std(0) + 1e-9
    train_y = np.array([r["label"] == positive for r in train], dtype=np.float64)
    test_y = np.array([r["label"] == positive for r in test], dtype=np.int64)
    weights = fit_logistic((train_x - mean) / std, train_y)
    design = np.hstack([(test_x - mean) / std, np.ones((len(test_x), 1))])
    return classification_report(test_y, 1 / (1 + np.exp(-np.einsum("ij,j->i", design, weights))), 0.5)


def score_all(predictor: Predictor, images: np.ndarray) -> np.ndarray:
    return np.concatenate([predictor.scores(images[i : i + 64]) for i in range(0, len(images), 64)])


def evaluate(task: Task) -> dict[str, Any]:
    split = read_json(task.split_path)
    rows = split["splits"]["test"]
    images, labels = load_images(task, rows)
    predictor = Predictor(task.model_dir)
    threshold = float(predictor.info["threshold"])
    scores = score_all(predictor, images)

    degraded = np.stack([to_array(degrade(Image.fromarray(image))) for image in images])
    degraded_scores = score_all(predictor, degraded)

    timings = []
    for image in images[: min(200, len(images))]:
        started = time.perf_counter()
        predictor.scores(image[None])
        timings.append((time.perf_counter() - started) * 1000)

    majority = int(np.mean(labels) >= 0.5)
    excluded_rows = split.get("excluded_rows", [])
    excluded_report = None
    if excluded_rows:
        excluded_images, excluded_labels = load_images(task, excluded_rows)
        excluded_report = classification_report(excluded_labels, score_all(predictor, excluded_images), threshold)
    result = {
        "excluded_ambiguous_images_never_trained_on": excluded_report,
        "measured_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "onnx_sha256": predictor.info["onnx_sha256"],
        "onnx_bytes": predictor.info["onnx_bytes"],
        "held_out_test": classification_report(labels, scores, threshold),
        "test_images_degraded": classification_report(labels, degraded_scores, threshold),
        "baseline_majority_class_accuracy": float(np.mean(labels == majority)),
        "baseline_file_metadata_only": metadata_baseline(task, split),
        "latency_ms_one_image_one_thread": {
            "n": len(timings),
            "p50": float(np.percentile(timings, 50)),
            "p95": float(np.percentile(timings, 95)),
            "excludes": "image decoding and resizing",
            "machine": f"{platform.system()} {platform.machine()}",
        },
    }
    write_json(task.results_dir / "evaluation.json", result)
    log = task.results_dir / "test_set_runs.jsonl"
    with log.open("a") as handle:
        handle.write(json.dumps({"at": result["measured_at"], "onnx_sha256": result["onnx_sha256"]}) + "\n")
    return result
