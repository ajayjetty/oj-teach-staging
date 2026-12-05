"""A task folder: its settings and where its files live."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict


RIGHTS_FIELDS = ("commercial_use", "resale_of_trained_model", "attribution", "checked_on", "basis")


class Settings(Dict[str, Any]):
    """Task settings. Reading a setting that is not there names it."""

    def __missing__(self, key: str) -> Any:
        raise ValueError(f"task.json is missing the setting {key!r}.")


@dataclass(frozen=True)
class Task:
    root: Path
    config: dict[str, Any]

    @classmethod
    def load(cls, root: str | Path) -> "Task":
        path = Path(root).resolve()
        try:
            return cls(path, json.loads((path / "task.json").read_text(), object_hook=Settings))
        except json.JSONDecodeError as error:
            raise ValueError(f"task.json is not valid JSON: {error}") from error

    def require_rights(self) -> None:
        """Refuse to train on a dataset whose usage rights are not recorded."""
        rights = self.config.get("dataset", {}).get("rights", {})
        missing = [key for key in RIGHTS_FIELDS if not rights.get(key)]
        if missing:
            raise ValueError(f"The task's dataset rights are not recorded: {', '.join(missing)}.")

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
    def checkpoint_dir(self) -> Path:
        """Training checkpoints. Outside git, beside the images."""
        return self.data_dir / "checkpoints"

    @property
    def fetch_report_path(self) -> Path:
        return self.data_dir / "fetch_report.json"


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())
