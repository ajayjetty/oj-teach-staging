"""Offline tests. No network, no key, no real dataset. All images are generated."""
from __future__ import annotations

import hashlib
import io
import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
from PIL import Image, ImageDraw

from oj_teach import compare, data
from oj_teach.evaluate import evaluate
from oj_teach.export import export
from oj_teach.metrics import best_threshold, classification_report, wilson
from oj_teach.predictor import Predictor
from oj_teach.preprocess import BadImage, decode
from oj_teach.serve import make_server
from oj_teach.split import assign_groups, dhash, leakage_problems, make_split, near_duplicate_groups
from oj_teach.packs import resolve_task
from oj_teach.task import RIGHTS_FIELDS, Task, read_json
from oj_teach.train import train


def picture(seed: int, positive: bool) -> bytes:
    rng = np.random.default_rng(seed)
    base = rng.integers(70, 150, (8, 8, 3), dtype=np.uint8)
    image = Image.fromarray(base).resize((96, 96), Image.BICUBIC)
    if positive:
        draw = ImageDraw.Draw(image)
        x, y = rng.integers(15, 55, 2).tolist()
        draw.ellipse((x, y, x + 30, y + 24), fill=(8, 8, 8))
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("repo") / "tasks" / "toy"
    root.mkdir(parents=True)
    config = {
        "name": "toy", "question": "Dark blob?", "positive_label": "pothole", "negative_label": "no_pothole",
        "dataset": {"license": "CC BY 4.0", "doi": "x", "mendeley_id": "x", "version": 1, "rights": {k: "made up" for k in RIGHTS_FIELDS},
                    "positive_folder_id": "p", "negative_folder_id": "n"},
        "image_size": 48,
        "split": {"seed": 1, "validation_fraction": 0.2, "test_fraction": 0.2, "near_duplicate_bits": 2},
        "train": {"seed": 1, "epochs": 24, "batch_size": 16, "learning_rate": 0.003, "weight_decay": 0.0, "threads": 1},
    }
    (root / "task.json").write_text(json.dumps(config))
    task = Task.load(root)
    blobs, files = {}, []
    for index in range(120):
        positive = index % 2 == 0
        blob = picture(index, positive)
        url = f"mem://{index}"
        blobs[url] = blob
        files.append({"file_id": str(index), "filename": f"{index}.png",
                      "label": "pothole" if positive else "no_pothole",
                      "sha256": hashlib.sha256(blob).hexdigest(), "size": len(blob), "url": url})
    task.manifest_path.write_text(json.dumps({"files": files}))
    report = data.fetch(task, get=blobs.__getitem__, workers=1)
    assert report["ok"] == 120
    make_split(task)
    train(task)
    export(task)
    return task, blobs


def test_manifest_refuses_changed_license(tmp_path):
    (tmp_path / "task.json").write_text(json.dumps({
        "name": "t", "positive_label": "a", "negative_label": "b",
        "dataset": {"license": "CC BY 4.0", "positive_folder_id": "p", "negative_folder_id": "n", "doi": "d"},
    }))
    record = {"data_licence": {"short_name": "CC BY-NC 4.0", "url": "u"}, "version": 1, "files": []}
    with pytest.raises(ValueError, match="License changed"):
        data.manifest_from_record(Task.load(tmp_path), record)


def test_fetch_rejects_tampered_file(tmp_path):
    root = tmp_path / "tasks" / "t"
    root.mkdir(parents=True)
    (root / "task.json").write_text(json.dumps({"name": "t", "image_size": 16}))
    task = Task.load(root)
    entry = {"file_id": "1", "label": "a", "sha256": "0" * 64, "url": "x"}
    task.images_dir.mkdir(parents=True)
    result = data.fetch_one(task, entry, lambda url: picture(1, True))
    assert result["status"] == "hash_mismatch"
    assert not list(task.images_dir.glob("*.png"))


def test_near_duplicates_stay_in_one_split():
    base = Image.open(io.BytesIO(picture(3, True)))
    copy = base.point(lambda value: min(255, value + 2))
    hashes = np.stack([dhash(base), dhash(copy), dhash(Image.open(io.BytesIO(picture(9, False))))])
    groups = near_duplicate_groups(hashes, 4)
    assert groups[0] == groups[1] != groups[2]


def test_group_with_both_labels_is_excluded():
    items = [{"sha256": "a", "label": "x"}, {"sha256": "b", "label": "y"}, {"sha256": "c", "label": "x"}]
    split, excluded = assign_groups(items, [0, 0, 2], 1, 0.0, 0.0)
    assert {item["sha256"] for item in excluded} == {"a", "b"}
    assert [item["sha256"] for item in split["train"]] == ["c"]


def test_leakage_check_finds_planted_near_duplicate():
    near = np.zeros(64, dtype=bool)
    other = near.copy()
    other[0] = True
    far = ~near
    hashes = {"a": near, "b": other, "c": far}
    split = {"train": [{"sha256": "a"}], "validation": [{"sha256": "c"}], "test": [{"sha256": "b"}]}
    assert any(problem.startswith("near:train:test") for problem in leakage_problems(split, hashes, 2))


def test_metrics_from_known_counts():
    labels = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    scores = np.array([.9, .8, .1, .7, .2, .2, .1, .1])
    report = classification_report(labels, scores, 0.5)
    assert (report["tp"], report["fn"], report["fp"], report["tn"]) == (2, 1, 1, 4)
    assert report["accuracy"] == 0.75 and report["precision"] == pytest.approx(2 / 3)
    assert wilson(0, 0) is None
    assert best_threshold(np.array([0, 1]), np.array([0.2, 0.8])) == pytest.approx(0.8)


def test_bad_image_refused():
    with pytest.raises(BadImage):
        decode(b"not an image", 32)


def test_pipeline_learns_and_holds_out(trained):
    task, _ = trained
    split = read_json(task.split_path)
    sets = {name: {row["sha256"] for row in rows} for name, rows in split["splits"].items()}
    assert not (sets["train"] & sets["test"] or sets["train"] & sets["validation"] or sets["validation"] & sets["test"])
    assert read_json(task.results_dir / "train.json")["checkpoint"].startswith("data/toy/checkpoints/train-")
    result = evaluate(task)
    assert result["held_out_test"]["n"] == len(sets["test"])
    assert result["held_out_test"]["accuracy"] >= 0.8


def test_export_matches_recorded_hash(trained):
    task, _ = trained
    info = read_json(task.model_dir / "model.json")
    assert hashlib.sha256((task.model_dir / "model.onnx").read_bytes()).hexdigest() == info["onnx_sha256"]


def test_compare_plan_calls_nothing(trained):
    task, _ = trained
    assert compare.plan(task, 5)["status"] == "NOT RUN"
    assert not (task.results_dir / "comparison.json").exists()


def test_compare_uses_typed_answer_and_measured_tokens(trained, tmp_path):
    task, _ = trained
    def fake(body):
        assert body["tool_choice"]["name"] == "record_answer"
        return {"content": [{"type": "tool_use", "input": {"label": "pothole"}}],
                "usage": {"input_tokens": 1000, "output_tokens": 10}}
    result = compare.run(task, "stand-in", 2.0, 10.0, limit=4, transport=fake)
    assert result["input_tokens"] == 4000 and result["cost_usd"] == pytest.approx(0.0084)
    (task.results_dir / "comparison.json").unlink()


def test_compare_refuses_free_text_answer(trained):
    task, _ = trained
    with pytest.raises(ValueError):
        compare.read_label(task, {"content": [{"type": "text", "text": "pothole"}]})


def post(url, body, content_type="application/octet-stream"):
    request = urllib.request.Request(url, data=body, headers={"Content-Type": content_type})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def test_server_answers_and_refuses(trained):
    task, _ = trained
    server = make_server(Predictor(task.model_dir), 0)
    assert server.server_address[0] == "127.0.0.1"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(base + "/health", timeout=10) as response:
            assert json.load(response)["status"] == "ok"
        with urllib.request.urlopen(base + "/", timeout=10) as response:
            assert b"Image Check" in response.read()
        status, body = post(base + "/predict", picture(500, True))
        assert status == 200 and body["label"] in ("pothole", "no_pothole")
        status, body = post(base + "/predict", b"junk")
        assert status == 400 and "Traceback" not in body["error"]
        assert post(base + "/predict", b"x", "text/plain")[0] == 415
    finally:
        server.shutdown()
        server.server_close()


def test_training_refuses_unrecorded_rights(tmp_path):
    (tmp_path / "task.json").write_text(json.dumps({"name": "t", "dataset": {"rights": {"commercial_use": "yes"}}}))
    with pytest.raises(ValueError, match="resale_of_trained_model"):
        train(Task.load(tmp_path))


def test_pack_task_resolves_without_core_change(tmp_path, monkeypatch):
    class Entry:
        def load(self):
            return lambda: tmp_path
    monkeypatch.setattr("oj_teach.packs.installed", lambda: {"road-pack": Entry()})
    assert resolve_task("road-pack") == tmp_path
    with pytest.raises(ValueError, match="No task"):
        resolve_task("missing")


def test_best_threshold_tries_unrounded_scores():
    threshold = best_threshold(np.array([1, 1, 0, 0]), np.array([0.9996, 0.9997, 0.2, 0.1]))
    assert threshold == pytest.approx(0.9996)


def test_predictor_applies_stored_threshold(trained):
    task, _ = trained
    predictor = Predictor(task.model_dir)
    assert predictor.predict_bytes(picture(500, True))["label"] == "pothole"
    assert predictor.predict_bytes(picture(501, False))["label"] == "no_pothole"
    result = predictor.predict_bytes(picture(502, True))
    assert (result["label"] == "pothole") == (result["score"] >= predictor.info["threshold"])
    predictor.info = dict(predictor.info, threshold=result["score"] + 1e-6)
    assert predictor.predict_bytes(picture(502, True))["label"] == "no_pothole"


def copy_task(task, tmp_path):
    import shutil
    shutil.copytree(task.root.parent.parent, tmp_path / "repo")
    return Task.load(tmp_path / "repo" / "tasks" / task.name)


def test_training_never_loads_test_rows(trained, tmp_path, monkeypatch):
    import oj_teach.train as train_module
    task = copy_task(trained[0], tmp_path)
    test_rows = {row["sha256"] for row in read_json(task.split_path)["splits"]["test"]}
    real = train_module.load_images
    requested = set()
    def spy(task, rows):
        requested.update(row["sha256"] for row in rows)
        return real(task, rows)
    monkeypatch.setattr(train_module, "load_images", spy)
    train(task, 1)
    assert requested and not requested & test_rows


def test_make_split_refuses_leaking_split(trained, tmp_path, monkeypatch):
    task = copy_task(trained[0], tmp_path)
    task.split_path.unlink()
    monkeypatch.setattr("oj_teach.split.leakage_problems", lambda *args: ["near:train:test:a:b"])
    with pytest.raises(RuntimeError, match="Leakage found"):
        make_split(task)
    assert not task.split_path.exists()


def test_server_drops_slow_upload(trained, monkeypatch):
    import socket
    import time
    monkeypatch.setattr("oj_teach.serve.READ_TIMEOUT_SECONDS", 1)
    server = make_server(Predictor(trained[0].model_dir), 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = socket.create_connection(server.server_address, timeout=8)
        client.sendall(b"POST /predict HTTP/1.1\r\nHost: x\r\nContent-Type: application/octet-stream\r\n"
                       b"Content-Length: 1000\r\n\r\nabc")
        start = time.monotonic()
        reply = client.recv(1000)
        assert time.monotonic() - start < 5
        assert reply == b"" or b" 408 " in reply
        client.close()
    finally:
        server.shutdown()
        server.server_close()


def test_default_task_without_editable_install(tmp_path, monkeypatch):
    from oj_teach import cli
    (tmp_path / "tasks" / "image-check").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    fake = tmp_path / "lib" / "python3.9" / "site-packages" / "oj_teach" / "cli.py"
    assert cli.default_task(fake) == tmp_path / "tasks" / "image-check"
    assert cli.main(["--task", str(tmp_path / "nowhere"), "serve"]) == 2


def test_python_range_matches_pinned_wheels():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    assert 'requires-python = ">=3.9,<3.13"' in (root / "pyproject.toml").read_text()
    assert "3.9 to 3.12" in (root / "README.md").read_text()
