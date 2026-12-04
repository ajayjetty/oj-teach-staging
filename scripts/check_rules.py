"""Build checks for the quality standard. Exits 1 and lists every problem it finds.

Run from the repo folder: python scripts/check_rules.py
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "src" / "oj_teach"

# A2: the core may import only these, plus its own modules. A pack is never on this list.
ALLOWED_IMPORTS = set(
    "__future__ argparse base64 collections concurrent dataclasses datetime hashlib http importlib io json math os "
    "pathlib platform random socket sys time typing urllib numpy PIL onnxruntime torch".split()
)
# A4: text matching allowed for formats only. Each entry was read by hand.
TEXT_MATCHES = {
    ("outside.py", "startswith"): "skips hidden files by their leading dot",
    ("folder.py", "startswith"): "skips hidden files by their leading dot",
    ("drift.py", "startswith"): "skips hidden files by their leading dot",
}
# B5: each handler that neither raises nor returns, and how the failure stays visible.
REVIEWED_HANDLERS = {
    ("outside.py", "evaluate_outside"): "the file is listed as unreadable in the result",
    ("drift.py", "drift"): "the file is listed as unreadable in the result",
    ("cli.py", "main"): "the reason is printed and the exit code is 2",
    ("cli.py", "run_command"): "Ctrl-C stops the demo server",
    ("serve.py", "do_POST"): "the caller gets a 400 with the reason",
}
# A6: one place per kind of outside call.
ONE_PLACE = {"https://api.anthropic.com": {"compare.py"}, "urlopen": {"compare.py", "data.py"}}
MATCHERS = {"startswith", "endswith", "match", "search", "fullmatch", "findall", "find", "index", "count"}
DELETES = {"unlink", "rmtree", "rmdir", "remove", "truncate"}


def problems_in(path: Path) -> list[str]:
    found = []
    text = path.read_text()
    tree = ast.parse(text)
    for needle, homes in ONE_PLACE.items():
        if needle in text and path.name not in homes:
            found.append(f"A6 {path.name}: {needle} belongs only in {', '.join(sorted(homes))}")
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names = [node.module or ""]
        for name in names:
            if name.split(".")[0] not in ALLOWED_IMPORTS:
                found.append(f"A2 {path.name}:{node.lineno}: imports {name}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in MATCHERS and (path.name, node.func.attr) not in TEXT_MATCHES:
                found.append(f"A4 {path.name}:{node.lineno}: .{node.func.attr}( is not on the reviewed list")
            if node.func.attr in DELETES:
                found.append(f"K3 {path.name}:{node.lineno}: .{node.func.attr}( deletes")
    for function in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        for handler in [n for n in ast.walk(function) if isinstance(n, ast.ExceptHandler)]:
            visible = any(isinstance(n, (ast.Raise, ast.Return)) for n in ast.walk(handler))
            nested = any(
                handler in ast.walk(inner) for inner in ast.walk(function)
                if isinstance(inner, ast.FunctionDef) and inner is not function
            )
            if not visible and not nested and (path.name, function.name) not in REVIEWED_HANDLERS:
                found.append(f"B5 {path.name}:{handler.lineno}: {function.name} may hide a failure")
    return found


def main() -> int:
    found = [problem for path in sorted(SOURCE.glob("*.py")) for problem in problems_in(path)]
    # A2: answering an image must never need the training libraries.
    probe = "import sys, oj_teach.serve, oj_teach.cli; sys.exit('torch' in sys.modules)"
    if subprocess.run([sys.executable, "-c", probe], env={"PYTHONPATH": str(SOURCE.parent)}).returncode:
        found.append("A2 serving failed to load, or loads the training library")
    print("\n".join(found) or "No problems found.")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
