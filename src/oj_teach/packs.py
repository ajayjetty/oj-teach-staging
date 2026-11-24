"""The add-on boundary. A pack is an installed package that names task folders.

A pack declares, in its own pyproject.toml:

    [project.entry-points."oj_teach.packs"]
    my-task = "my_pack:task_path"

`task_path` takes no arguments and returns the task folder. The core never
imports a pack by name, and a pack needs no change to the core.
"""
from __future__ import annotations

from importlib.metadata import entry_points
from pathlib import Path

GROUP = "oj_teach.packs"


def installed() -> dict[str, object]:
    found = entry_points()
    items = found.select(group=GROUP) if hasattr(found, "select") else found.get(GROUP, [])
    return {item.name: item for item in items}


def resolve_task(value: str) -> Path:
    """A task is a folder path, or the name of a task from an installed pack."""
    path = Path(value)
    if (path / "task.json").is_file():
        return path
    packs = installed()
    if value in packs:
        return Path(packs[value].load()())
    raise ValueError(
        f"No task folder or installed pack task named {value!r}. Pass --task, or run from the repo folder "
        "(an editable install, pip install -e ., finds Image Check from anywhere)."
    )
