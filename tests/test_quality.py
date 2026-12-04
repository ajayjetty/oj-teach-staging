"""Checks behind quality/EVIDENCE.md."""
import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from oj_teach import cli, compare
from oj_teach.predictor import Predictor
from test_toolkit import copy_task, picture, trained  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
PRICES = ["--input-price", "2", "--output-price", "10"]


def answer(label="pothole"):
    return {"content": [{"type": "tool_use", "input": {"label": label}}],
            "usage": {"input_tokens": 1000, "output_tokens": 10}}


def test_build_rules_pass():
    result = subprocess.run([sys.executable, str(ROOT / "scripts/check_rules.py")], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("rule, code", [
    ("A2", "import some_pack"),
    ("A4", "def f(reply): return reply.startswith('yes')"),
    ("A6", "from urllib.request import urlopen"),
    ("B5", "def f():\n try: g()\n except ValueError: pass"),
    ("K3", "def f(path): path.unlink()"),
])
def test_build_rules_can_fail(rule, code, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import check_rules
    ast.parse(code)
    planted = tmp_path / "planted.py"
    planted.write_text(code)
    assert [p for p in check_rules.problems_in(planted) if p.startswith(rule)]


def test_every_paid_call_is_recorded_and_none_is_repeated(trained, tmp_path, capsys):
    task = copy_task(trained[0], tmp_path)
    sent = []

    def breaks_on_third(body):
        sent.append(body)
        return answer("not a label" if len(sent) == 3 else "pothole")

    with pytest.raises(ValueError):
        compare.run(task, "stand-in", 2.0, 10.0, limit=4, transport=breaks_on_third)
    calls = compare.recorded_calls(task)
    assert [c["status"] for c in calls] == ["answered", "answered", "failed"]
    assert all(c["request_bytes"] > 0 and c["ms"] >= 0 and c["cost_usd"] == pytest.approx(0.0021) for c in calls)

    result = compare.run(task, "stand-in", 2.0, 10.0, limit=4, transport=breaks_on_third)
    assert result["answers_reused_from_earlier_runs"] == 2 and len(sent) == 5
    compare.run(task, "stand-in", 2.0, 10.0, limit=4, transport=breaks_on_third)
    assert len(sent) == 5
    assert cli.main(["--task", str(task.root), "calls"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 5


def test_nothing_is_sent_without_an_explicit_paid_run(trained, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("an outside call was made")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "made-up")
    monkeypatch.setattr(compare.urllib.request, "urlopen", refuse)
    task = ["--task", str(trained[0].root), "compare"]
    assert cli.main(task) == 0
    assert cli.main(task + ["--model", "m", *PRICES]) == 0
    assert cli.main(task + ["--run"]) == 2
    for limit in ("0", "-1"):
        with pytest.raises(SystemExit):
            cli.main(task + ["--run", "--model", "m", *PRICES, "--limit", limit])


def test_committed_v1_model_still_answers():
    folder = ROOT / "tasks/image-check/model"
    predictor = Predictor(folder)
    assert hashlib.sha256((folder / "model.onnx").read_bytes()).hexdigest() == predictor.info["onnx_sha256"]
    assert predictor.predict_bytes(picture(1, True))["label"] in predictor.info["labels"]


def test_folder_import_never_replaces_a_downloaded_datasets_list(tmp_path, capsys):
    task = tmp_path / "tasks" / "image-check"
    task.mkdir(parents=True)
    for name in ("task.json", "manifest.json"):
        (task / name).write_bytes((ROOT / "tasks/image-check" / name).read_bytes())
    before = (task / "manifest.json").read_bytes()
    for label in ("pothole", "no_pothole"):
        (tmp_path / "photos" / label).mkdir(parents=True)
        (tmp_path / "photos" / label / "a.png").write_bytes(picture(1, label == "pothole"))
    assert cli.main(["--task", str(task), "import-folder", str(tmp_path / "photos")]) == 2
    assert (task / "manifest.json").read_bytes() == before
    message = capsys.readouterr().err
    assert "already has a file list from a downloaded dataset" in message and "--task" in message


@pytest.mark.parametrize("command", [["train"], ["split"], ["evaluate"], ["compare"], ["crossval"], ["fetch"]])
def test_a_known_failure_is_one_plain_line(command, tmp_path, capsys):
    (tmp_path / "task.json").write_bytes((ROOT / "tasks/_template/task.json").read_bytes())
    assert cli.main(["--task", str(tmp_path), *command]) == 2
    message = capsys.readouterr().err
    assert "Traceback" not in message and len(message.strip().splitlines()) == 1


def test_documents_match_the_repo(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import check_docs
    assert check_docs.main() == 0
    claims = check_docs.readme_claims()
    readme = (ROOT / "README.md").read_text()
    assert check_docs.readme_problems(readme.replace("96.4%", "97.4%"), claims)
    assert check_docs.readme_problems(readme + "\nNow 99.9% accurate.", claims)


@pytest.mark.parametrize("text, says", [("{", "not valid JSON"), ('{"name": "x", "dataset": {}}', "missing")])
def test_a_broken_task_file_is_named(text, says, tmp_path, capsys):
    (tmp_path / "task.json").write_text(text)
    (tmp_path / "manifest.json").write_text('{"files": []}')
    assert cli.main(["--task", str(tmp_path), "manifest"]) == 2
    message = capsys.readouterr().err
    assert "task.json" in message and says in message and len(message.strip().splitlines()) == 1
