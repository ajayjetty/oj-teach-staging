"""Compare new, unlabeled photos with the validation images. Reports difference, not accuracy."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .evaluate import score_all
from .predictor import Predictor
from .preprocess import BadImage, decode, to_array
from .task import Task, read_json, write_json
from .train import load_images

MIN_IMAGES = 30
SIGNIFICANCE = 0.01


def signals(predictor: Predictor, images: np.ndarray) -> dict[str, np.ndarray]:
    gray = images.astype(np.float32).mean(axis=3)
    return {
        "score": score_all(predictor, images),
        "brightness": gray.mean(axis=(1, 2)),
        "contrast": gray.std(axis=(1, 2)),
        "detail": np.abs(np.diff(gray, axis=2)).mean(axis=(1, 2)),
    }


def ks(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov distance and its large-sample p-value."""
    points = np.concatenate([a, b])
    cdf_a = np.searchsorted(np.sort(a), points, side="right") / len(a)
    cdf_b = np.searchsorted(np.sort(b), points, side="right") / len(b)
    distance = float(np.abs(cdf_a - cdf_b).max())
    root = math.sqrt(len(a) * len(b) / (len(a) + len(b)))
    x = (root + 0.12 + 0.11 / root) * distance
    if x < 0.3:
        return distance, 1.0
    p = 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * x * x) for k in range(1, 101))
    return distance, min(1.0, max(0.0, p))


def drift(task: Task, folder: Path) -> dict[str, Any]:
    if not folder.is_dir():
        raise ValueError("The photo folder was not found.")
    rows = read_json(task.split_path)["splits"]["validation"]
    if any(not (task.images_dir / f"{r['sha256']}.png").is_file() for r in rows):
        raise ValueError("The dataset images are needed as the reference. Run fetch first.")
    arrays, unreadable = [], []
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and not p.name.startswith(".")):
        try:
            arrays.append(to_array(decode(path.read_bytes(), task.image_size)))
        except BadImage:
            unreadable.append(str(path.relative_to(folder)))
    if len(arrays) < MIN_IMAGES:
        raise ValueError(f"At least {MIN_IMAGES} readable photos are needed; found {len(arrays)}.")
    predictor = Predictor(task.model_dir)
    reference = signals(predictor, load_images(task, rows)[0])
    current = signals(predictor, np.stack(arrays))
    checks = {}
    for name in reference:
        distance, p = ks(reference[name], current[name])
        checks[name] = {"distance": distance, "p": p, "shifted": p < SIGNIFICANCE / len(reference)}
    threshold = float(predictor.info["threshold"])
    result = {
        "onnx_sha256": predictor.info["onnx_sha256"], "reference_images": len(rows),
        "new_images": len(arrays), "unreadable": unreadable, "checks": checks,
        "positive_rate": {k: float((v["score"] >= threshold).mean()) for k, v in (("reference", reference), ("new", current))},
        "drift": any(c["shifted"] for c in checks.values()),
        "meaning": "Drift means these photos differ from the validation images. No drift is not proof of accuracy.",
    }
    write_json(task.results_dir / "drift.json", result)
    return result
