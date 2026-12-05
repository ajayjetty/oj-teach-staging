"""V2 work. All images are generated."""
from __future__ import annotations

import io
import json

import numpy as np
import pytest

from oj_teach import crossval
from oj_teach.evaluate import fit_logistic
from oj_teach.folder import import_folder
from oj_teach.outside import decide, evaluate_outside
from oj_teach.task import RIGHTS_FIELDS, Task, read_json, write_json
from test_toolkit import copy_task, picture, trained  # noqa: F401


def write_photos(folder, start, count):
    for i in range(count):
        label = "pothole" if i % 2 == 0 else "no_pothole"
        (folder / label).mkdir(parents=True, exist_ok=True)
        (folder / label / f"{i}.png").write_bytes(picture(start + i, i % 2 == 0))


def test_strict_rule_joins_what_hash_alone_misses():
    a = np.zeros(64, dtype=bool); b = a.copy(); b[:8] = True; c = ~a
    thumbs = np.eye(3, 64); thumbs[1] = thumbs[0]
    hashes = np.stack([a, b, c])
    loose = crossval.grouping(hashes, thumbs, 6, False)
    strict = crossval.grouping(hashes, thumbs, 6, True)
    assert loose[0] != loose[1]
    assert strict[0] == strict[1] != strict[2]
    thumbs[1] = np.eye(64)[5]
    other = crossval.grouping(hashes, thumbs, 6, True)
    assert other[0] != other[1]


def test_folds_keep_groups_whole_and_cover_everything():
    labels = np.array([i % 2 for i in range(60)])
    groups = [(i // 4) * 2 + i % 2 for i in range(60)]
    folds = crossval.assign_folds(labels, groups, 5, 1)
    assert set(folds) == set(range(5))
    for group in set(groups):
        assert len({folds[i] for i in range(60) if groups[i] == group}) == 1


def test_crossval_never_uses_test_or_scored_fold_in_choices(trained, tmp_path, monkeypatch):
    task = copy_task(trained[0], tmp_path)
    split = read_json(task.split_path)
    test = {r["sha256"] for r in split["splits"]["test"]}
    loaded, scored, chosen = [], [], []
    real_load, real_fit, real_predict = crossval.load_images, crossval.fit, crossval.predict_scores

    def load(task_, rows):
        loaded.extend(r["sha256"] for r in rows)
        return real_load(task_, rows)

    def fit(task_, tx, ty, vx, vy, epochs, seed, checkpoint=None):
        chosen.append({x.tobytes() for x in np.concatenate([tx, vx])})
        return real_fit(task_, tx, ty, vx, vy, epochs, seed, checkpoint)

    def predict(model, images):
        scored.append({x.tobytes() for x in images})
        return real_predict(model, images)

    monkeypatch.setattr(crossval, "load_images", load)
    monkeypatch.setattr(crossval, "fit", fit)
    monkeypatch.setattr(crossval, "predict_scores", predict)
    result = crossval.cross_validate(task, 3, "strict", 1)
    assert not test & set(loaded)
    assert all(not a & b for a, b in zip(chosen, scored))
    assert result["pooled"]["n"] == result["images"] == len(loaded)
    with pytest.raises(ValueError):
        crossval.cross_validate(task, 2, "strict", 1)


def test_outside_excludes_dataset_and_reports_bad_files(trained, tmp_path):
    task = copy_task(trained[0], tmp_path)
    folder = tmp_path / "photos"
    write_photos(folder, 900, 10)
    (folder / "pothole" / "known.png").write_bytes(picture(0, True))
    (folder / "pothole" / "bad.txt").write_bytes(b"no")
    (folder / "no_pothole" / "copy.png").write_bytes(picture(901, False))
    result = evaluate_outside(task, folder, "made up")
    assert result["excluded_overlap"] == ["pothole/known.png"]
    assert result["unreadable"] == ["pothole/bad.txt"]
    assert len(result["excluded_repeats"]) == 1
    assert result["metrics"]["n"] == 10


def test_decision_needs_evidence_then_follows_limits(trained, tmp_path):
    task = copy_task(trained[0], tmp_path)
    assert decide(task, 0.9, 0.02, 10)["decision"] == "CANNOT DECIDE"
    onnx = read_json(task.model_dir / "model.json")["onnx_sha256"]
    write_json(task.results_dir / "evaluation.json", {"onnx_sha256": onnx, "held_out_test": {"n": 24, "accuracy": 0.95}})
    write_json(task.results_dir / "outside.json", {"onnx_sha256": onnx, "metrics": {"n": 20, "recall": 0.92, "specificity": 0.9}})
    write_json(task.results_dir / "comparison.json", {"images": 24, "metrics": {"accuracy": 0.96}})
    assert decide(task, 0.9, 0.02, 10)["decision"] == "SMALL MODEL MEETS THE LIMITS"
    assert decide(task, 0.95, 0.02, 10)["decision"] == "KEEP THE LARGE MODEL"
    assert decide(task, 0.9, 0.001, 10)["decision"] == "KEEP THE LARGE MODEL"
    assert "too few outside photos" in decide(task, 0.9, 0.02, 100)["problems"]
    write_json(task.results_dir / "comparison.json", {"images": 4, "metrics": {"accuracy": 0.5}})
    assert decide(task, 0.9, 0.02, 10)["decision"] == "CANNOT DECIDE"


def test_folder_dataset_runs_split_and_requires_rights(tmp_path):
    root = tmp_path / "tasks" / "mine"; root.mkdir(parents=True)
    config = {"name": "mine", "positive_label": "pothole", "negative_label": "no_pothole", "image_size": 48,
              "dataset": {"license": "made up", "rights": {k: "made up" for k in RIGHTS_FIELDS}},
              "split": {"seed": 1, "validation_fraction": 0.2, "test_fraction": 0.2, "near_duplicate_bits": 2}}
    (root / "task.json").write_text(json.dumps(config))
    task = Task.load(root)
    write_photos(tmp_path / "src", 0, 40)
    assert import_folder(task, tmp_path / "src")["ok"] == 40
    assert str(tmp_path) not in task.manifest_path.read_text()
    from oj_teach.split import make_split
    assert make_split(task)["unique_images"] == 40
    config["dataset"]["rights"] = {}
    (root / "task.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="rights"):
        import_folder(Task.load(root), tmp_path / "src")


def test_metadata_fit_has_no_numeric_warnings():
    x = np.random.default_rng(0).normal(size=(200, 3)); y = (x[:, 0] > 0).astype(float)
    with np.errstate(all="raise"):
        weights = fit_logistic(x, y)
    assert np.isfinite(weights).all() and weights[0] > 0
