"""Drift check. All images are generated."""
import io

import numpy as np
import pytest
from PIL import Image

from oj_teach.cli import main
from oj_teach.drift import drift, ks
from oj_teach.task import read_json
from test_toolkit import copy_task, trained  # noqa: F401


def test_ks_known_values():
    a = np.arange(100.0)
    assert ks(a, a) == (0.0, 1.0)
    distance, p = ks(a, a + 1000)
    assert distance == 1.0 and p < 1e-6
    # Reference: distance 0.2 with n=m=100 is about p 0.03.
    distance, p = ks(a, a + 20)
    assert distance == pytest.approx(0.2) and 0.02 < p < 0.05


def test_drift_flags_dark_photos_but_not_the_reference(trained, tmp_path):
    task = copy_task(trained[0], tmp_path)
    rows = read_json(task.split_path)["splits"]["validation"]
    same, dark = tmp_path / "same", tmp_path / "dark"
    same.mkdir(); dark.mkdir()
    for i in range(40):
        data = (task.images_dir / f"{rows[i % len(rows)]['sha256']}.png").read_bytes()
        if len(rows) >= 30 and i >= len(rows):
            break
        (same / f"{i}.png").write_bytes(data)
        out = io.BytesIO(); Image.open(io.BytesIO(data)).convert("RGB").point(lambda v: v // 10).save(out, "PNG")
        (dark / f"{i}.png").write_bytes(out.getvalue())
    (dark / "bad.png").write_bytes(b"no")
    result = drift(task, dark)
    assert result["drift"] and result["checks"]["brightness"]["shifted"] and result["unreadable"] == ["bad.png"]
    assert not drift(task, same)["drift"]


def test_drift_needs_enough_photos(trained, tmp_path, capsys):
    task = copy_task(trained[0], tmp_path)
    (tmp_path / "few").mkdir()
    with pytest.raises(ValueError, match="30"):
        drift(task, tmp_path / "few")
    assert main(["--task", str(task.root), "drift", str(tmp_path / "missing")]) == 2
    assert "not found" in capsys.readouterr().err
