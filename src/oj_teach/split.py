"""Train, validation and test split that keeps near-duplicates together."""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Iterable

import numpy as np
from PIL import Image

from .task import Task, read_json, write_json

SPLITS = ("train", "validation", "test")


def dhash(image: Image.Image) -> np.ndarray:
    """A 64-bit difference hash, as a boolean array."""
    pixels = np.asarray(image.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return (pixels[:, 1:] > pixels[:, :-1]).ravel()


def near_duplicate_groups(hashes: np.ndarray, max_bits: int) -> list[int]:
    """Union-find over pairs within `max_bits`. Returns a group id per item."""
    parent = list(range(len(hashes)))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for index in range(len(hashes) - 1):
        distances = np.count_nonzero(hashes[index + 1:] != hashes[index], axis=1)
        for offset in np.flatnonzero(distances <= max_bits):
            parent[find(index)] = find(index + 1 + int(offset))
    return [find(index) for index in range(len(hashes))]


def assign_groups(
    items: list[dict[str, Any]], groups: list[int], seed: int, val: float, test: float
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Place whole groups per label. Groups holding both labels are excluded."""
    members: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item, group in zip(items, groups):
        members[group].append(item)

    excluded: list[dict[str, Any]] = []
    by_label: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    for group in sorted(members, key=lambda key: min(m["sha256"] for m in members[key])):
        labels = {member["label"] for member in members[group]}
        if len(labels) > 1:
            excluded.extend(members[group])
        else:
            by_label[labels.pop()].append(members[group])

    result: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLITS}
    rng = random.Random(seed)
    for label in sorted(by_label):
        label_groups = by_label[label]
        rng.shuffle(label_groups)
        total = sum(len(group) for group in label_groups)
        targets = {"test": round(total * test), "validation": round(total * val)}
        placed = {"test": 0, "validation": 0}
        for group in label_groups:
            name = next((s for s in ("test", "validation") if placed[s] < targets[s]), "train")
            result[name].extend(group)
            if name != "train":
                placed[name] += len(group)
    return result, excluded


def leakage_problems(
    split: dict[str, Iterable[dict[str, Any]]], hashes: dict[str, np.ndarray], max_bits: int
) -> list[str]:
    """Every exact or near-duplicate pair that crosses two splits."""
    problems: list[str] = []
    names = list(SPLITS)
    for left_index, left in enumerate(names):
        left_items = list(split[left])
        for right in names[left_index + 1:]:
            right_items = list(split[right])
            shared = {i["sha256"] for i in left_items} & {i["sha256"] for i in right_items}
            problems.extend(f"exact:{left}:{right}:{sha}" for sha in sorted(shared))
            if not left_items or not right_items:
                continue
            right_hashes = np.stack([hashes[i["sha256"]] for i in right_items])
            for item in left_items:
                distances = np.count_nonzero(right_hashes != hashes[item["sha256"]], axis=1)
                for offset in np.flatnonzero(distances <= max_bits):
                    other = right_items[int(offset)]["sha256"]
                    if other != item["sha256"]:
                        problems.append(f"near:{left}:{right}:{item['sha256']}:{other}")
    return problems


def load_hashes(task: Task, shas: Iterable[str]) -> dict[str, np.ndarray]:
    result = {}
    for sha in shas:
        with Image.open(task.images_dir / f"{sha}.png") as image:
            result[sha] = dhash(image)
    return result


def make_split(task: Task) -> dict[str, Any]:
    """Build the split from fetched images and refuse to save one that leaks."""
    report = read_json(task.fetch_report_path)
    settings = task.config["split"]
    unique: dict[str, dict[str, Any]] = {}
    conflicts: set[str] = set()
    for record in report["records"]:
        if record["status"] != "ok":
            continue
        seen = unique.get(record["sha256"])
        if seen and seen["label"] != record["label"]:
            conflicts.add(record["sha256"])
        unique.setdefault(record["sha256"], record)
    items = [unique[sha] for sha in sorted(unique) if sha not in conflicts]
    hashes = load_hashes(task, [item["sha256"] for item in items])
    matrix = np.stack([hashes[item["sha256"]] for item in items])
    groups = near_duplicate_groups(matrix, settings["near_duplicate_bits"])
    split, excluded = assign_groups(
        items, groups, settings["seed"], settings["validation_fraction"], settings["test_fraction"]
    )
    problems = leakage_problems(split, hashes, settings["near_duplicate_bits"])
    if problems:
        raise RuntimeError(f"Leakage found across splits: {len(problems)} pairs. First: {problems[0]}")

    def row(item: dict[str, Any]) -> dict[str, str]:
        return {"sha256": item["sha256"], "label": item["label"]}

    value = {
        "counts": {
            name: {label: sum(1 for i in split[name] if i["label"] == label) for label in task.labels}
            for name in SPLITS
        },
        "manifest_files": report["total"],
        "fetched_ok": report["ok"],
        "unique_images": len(unique),
        "exact_duplicates_removed": report["ok"] - len(unique),
        "same_file_in_both_classes": len(conflicts),
        "excluded_near_duplicates_with_both_labels": len(excluded),
        "near_duplicate_groups_over_one_image": sum(
            1 for count in np.unique(groups, return_counts=True)[1] if count > 1
        ),
        "leakage_pairs_found": 0,
        "excluded_rows": sorted((row(i) for i in excluded), key=lambda r: r["sha256"]),
        "splits": {name: sorted((row(i) for i in split[name]), key=lambda r: r["sha256"]) for name in SPLITS},
    }
    write_json(task.split_path, value)
    return value
