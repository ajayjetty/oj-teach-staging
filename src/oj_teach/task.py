"""A task folder: its settings and where its files live."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Task:
    root: Path
    config: dict[str, Any]

    @classmethod
    def load(cls, root: str | Path) -> "Task":
        path = Path(root).resolve()
        return cls(path, json.loads((path / "task.json").read_text()))

    @property
    def name(self) -> str:
        return self.config["name"]

    @property
    def image_size(self) -> int:
        return int(self.config["image_size"])

    @property
    def labels(self) -> tuple[str, str]:
        """Index 0 is the negative label, index 1 the positive label."""
        return self.config["negative_label"], self.config["positive_label"]

    @property
    def manifest_path(self) -> Path:
        return self.root / "manifest.json"

    @property
    def split_path(self) -> Path:
        return self.root / "split.json"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    @property
    def model_dir(self) -> Path:
        return self.root / "model"

    @property
    def data_dir(self) -> Path:
        return self.root.parent.parent / "data" / self.name

    @property
    def images_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def fetch_report_path(self) -> Path:
        return self.data_dir / "fetch_report.json"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())
