"""Score the exported model on photos from outside the dataset."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .metrics import classification_report
from .predictor import Predictor
from .preprocess import BadImage, decode, to_array
from .split import dhash, load_hashes
from .task import Task, read_json, write_json


def evaluate_outside(task: Task, folder: Path, source: str) -> dict[str, Any]:
    """`folder` holds one subfolder per label. Any photo close to a dataset image is excluded and listed."""
    if not source.strip():
        raise ValueError("Say where the photos came from with --source.")
    split = read_json(task.split_path)
    known = [r["sha256"] for rows in split["splits"].values() for r in rows]
    known += [r["sha256"] for r in split.get("excluded_rows", [])]
    missing = [sha for sha in known if not (task.images_dir / f"{sha}.png").is_file()]
    if missing:
        raise ValueError("The dataset images are needed to check for overlap. Run fetch first.")
    known_hashes = np.stack(list(load_hashes(task, known).values()))
    manifest_shas = {entry["sha256"] for entry in read_json(task.manifest_path)["files"]}
    bits = task.config["split"]["near_duplicate_bits"]

    predictor = Predictor(task.model_dir)
    arrays, labels, unreadable, overlapping, repeated = [], [], [], [], []
    seen: set[str] = set()
    for index, label in enumerate(task.labels):
        directory = folder / label
        if not directory.is_dir():
            raise ValueError(f"Missing subfolder: {label}")
        for path in sorted(p for p in directory.iterdir() if p.is_file() and not p.name.startswith(".")):
            data = path.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            name = f"{label}/{path.name}"
            if sha in seen:
                repeated.append(name)
                continue
            seen.add(sha)
            try:
                image = decode(data, task.image_size)
            except BadImage:
                unreadable.append(name)
                continue
            if sha in manifest_shas or (np.count_nonzero(known_hashes != dhash(image), axis=1) <= bits).any():
                overlapping.append(name)
                continue
            arrays.append(to_array(image))
            labels.append(index)
    if not arrays:
        raise ValueError("No usable outside photos were found.")
    scores = predictor.scores(np.stack(arrays))
    result = {
        "source": source, "onnx_sha256": predictor.info["onnx_sha256"],
        "metrics": classification_report(np.array(labels), scores, float(predictor.info["threshold"])),
        "unreadable": unreadable, "excluded_overlap": overlapping, "excluded_repeats": repeated,
    }
    write_json(task.results_dir / "outside.json", result)
    return result


def decide(task: Task, min_recall: float, max_accuracy_loss: float, min_images: int) -> dict[str, Any]:
    """Apply limits the operator chose before seeing results. Missing evidence means no decision."""
    outside_path = task.results_dir / "outside.json"
    comparison_path = task.results_dir / "comparison.json"
    missing = [path.name for path in (outside_path, comparison_path) if not path.exists()]
    limits = {"min_recall": min_recall, "max_accuracy_loss": max_accuracy_loss, "min_images": min_images}
    if missing:
        return {"decision": "CANNOT DECIDE", "missing": missing, "limits": limits}
    outside, comparison = read_json(outside_path), read_json(comparison_path)
    evaluation = read_json(task.results_dir / "evaluation.json")
    onnx = read_json(task.model_dir / "model.json")["onnx_sha256"]
    test_size = evaluation["held_out_test"]["n"]
    problems = []
    if outside["onnx_sha256"] != onnx or evaluation["onnx_sha256"] != onnx:
        problems.append("a result belongs to a different model file")
    if outside["metrics"]["n"] < min_images:
        problems.append("too few outside photos")
    if outside["metrics"]["recall"] is None or outside["metrics"]["specificity"] is None:
        problems.append("outside photos do not cover both labels")
    if comparison["images"] != test_size:
        problems.append("the large model was not run on the whole test set")
    if problems:
        return {"decision": "CANNOT DECIDE", "problems": problems, "limits": limits}
    loss = comparison["metrics"]["accuracy"] - evaluation["held_out_test"]["accuracy"]
    checks = {
        "outside_recall": outside["metrics"]["recall"] >= min_recall,
        "accuracy_loss": loss <= max_accuracy_loss,
    }
    return {
        "decision": "SMALL MODEL MEETS THE LIMITS" if all(checks.values()) else "KEEP THE LARGE MODEL",
        "checks": checks, "accuracy_loss": loss, "limits": limits,
    }
