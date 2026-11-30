"""Use a local folder as a task's dataset, with the same hash pinning as a download."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .data import fetch
from .task import Task, write_json


def import_folder(task: Task, source: Path) -> dict[str, Any]:
    """`source` holds one subfolder per label. Only relative names are stored."""
    task.require_rights()
    dataset = task.config["dataset"]
    if not dataset.get("license"):
        raise ValueError("The task's dataset license is not recorded.")
    files = []
    for label in task.labels:
        directory = source / label
        if not directory.is_dir():
            raise ValueError(f"Missing subfolder: {label}")
        for path in sorted(p for p in directory.iterdir() if p.is_file() and not p.name.startswith(".")):
            data = path.read_bytes()
            name = f"{label}/{path.name}"
            files.append({
                "file_id": name, "filename": path.name, "label": label, "size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(), "url": name,
            })
    absent = [label for label in task.labels if not any(f["label"] == label for f in files)]
    if absent:
        raise ValueError(f"No files for: {', '.join(absent)}")
    write_json(task.manifest_path, {"license": dataset["license"], "source": "local folder", "files": files})
    return fetch(task, get=lambda name: (source / name).read_bytes(), workers=1)
