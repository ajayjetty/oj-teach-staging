"""Check the documents against the repo. Exits 1 and lists every problem it finds.

Every README figure must match a stored result, and every link and named file must exist.
Run from the repo folder: python scripts/check_docs.py
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "tasks/image-check/results"
REQUIRED = ("LICENSE", "SECURITY.md", "CONTRIBUTING.md", "CODE_OF_CONDUCT.md", "CHANGELOG.md", "KNOWN_ISSUES.md")


def load(name: str) -> Any:
    return json.loads((RESULTS / name).read_text())


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def interval(report: dict[str, Any]) -> str:
    low, high = report["accuracy_95ci"]
    return f"{low * 100:.1f} to {high * 100:.1f}"


def readme_claims() -> list[str]:
    """Each measured README statement, rebuilt from the stored results."""
    e, train, large = load("evaluation.json"), load("train.json"), load("latency-large.json")
    test, worse, meta = e["held_out_test"], e["test_images_degraded"], e["baseline_file_metadata_only"]
    strict, standard = load("crossval-strict.json"), load("crossval-standard.json")
    wrong = [r["images_where_metadata_is_wrong"] for r in (strict, standard)]
    claims = [
        f"{test['n']} held-out images",
        f"**{pct(test['accuracy'])}** (95% interval {interval(test)}) | {pct(test['recall'])} | {pct(test['precision'])} |",
        f"deliberately degraded | {pct(worse['accuracy'])} | {pct(worse['recall'])} | {pct(worse['precision'])} |",
        f'always answer "no pothole" | {pct(e["baseline_majority_class_accuracy"])} | 0% |',
        f"no pixels | {pct(meta['accuracy'])} | {pct(meta['recall'])} | {pct(meta['precision'])} |",
        f"never sees the picture reaches {pct(meta['accuracy'])}",
        f"The {pct(test['accuracy'])} is therefore not an estimate",
        f"{train['parameters']:,} parameters and is {e['onnx_bytes']:,} bytes",
        f"median of {e['latency_ms_one_image_one_thread']['p50']:.2f} ms",
        f"over the {strict['images']:,} training and validation images",
        f"right on {pct(wrong[0]['accuracy'])} of {wrong[0]['n']} (strict) and {pct(wrong[1]['accuracy'])} of {wrong[1]['n']}",
        f"{large['JPEG']['median_ms']:.0f} ms as JPEG and {large['PNG']['median_ms']:.0f} ms as PNG",
    ]
    for name, r in (("Strict", strict), ("Standard", standard)):
        p, f = r["pooled"], r["fold_accuracy"]
        claims.append(
            f"| {name} | {pct(p['accuracy'])} ({interval(p)}) | {pct(f['min'])} to {pct(f['max'])} | "
            f"{pct(p['recall'])} | {pct(p['precision'])} | {pct(r['metadata_only']['accuracy'])} |"
        )
    return claims


def readme_problems(readme: str, claims: list[str]) -> list[str]:
    found = [f"README does not say: {claim}" for claim in claims if claim not in readme]
    rest = readme
    for claim in claims:
        rest = rest.replace(claim, "")
    return found + [f"README figure with no stored result: {figure}" for figure in re.findall(r"\d+\.\d+%", rest)]


def claim_problems(readme: str, measured: list[str], table: str) -> list[str]:
    """Every README sentence needs a row in quality/CLAIMS.md, and every row needs a proof that exists."""
    rows = [line.strip("| ").split(" | ") for line in table.splitlines() if line.startswith("| ")][1:]
    tests = "\n".join(p.read_text() for p in (ROOT / "tests").glob("*.py"))
    found = [f"CLAIMS.md quotes text not in the README: {quote}" for quote, _ in rows if quote not in readme]
    for quote, proof in rows:
        named = re.findall(r"`([^`]+)`", proof)
        if not named and proof not in ("Limit", "Instruction", "Status"):
            found.append(f"CLAIMS.md has no proof for: {quote}")
        for name in named:
            if not (f"def {name}(" in tests or (ROOT / name).is_file()):
                found.append(f"CLAIMS.md names a missing proof: {name}")
    prose = re.sub(r"```.*?```", "", readme.split("## Documentation")[0], flags=re.S)
    lines = [line.lstrip("> ") for line in prose.splitlines() if line.strip() and line[0] not in "#|"]
    known = [quote for quote, _ in rows] + measured
    for sentence in (s for line in lines for s in re.split(r"\.\**\s+(?=[A-Z*`])", line)):
        if not any(quote in sentence for quote in known):
            found.append(f"README sentence with no row in CLAIMS.md: {sentence}")
    return found


def link_problems() -> list[str]:
    found = []
    documents = [*ROOT.glob("*.md"), *ROOT.glob("docs/*.md"), *ROOT.glob("quality/*.md"), *ROOT.glob("tasks/*/*.md")]
    for path in documents:
        for target in re.findall(r"\]\(([^)#]+)", path.read_text()):
            if "://" not in target and not (path.parent / target).exists():
                found.append(f"{path.name}: broken link {target}")
    for name in re.findall(r"`([\w/.-]+\.(?:py|json|html|md))`", (ROOT / "ARCHITECTURE.md").read_text()):
        if "/" in name and not (ROOT / name).exists():
            found.append(f"ARCHITECTURE.md: no such file {name}")
    return found + [f"missing {name}" for name in REQUIRED if not (ROOT / name).is_file()]


def settings_problems() -> list[str]:
    code = "\n".join(p.read_text() for p in (ROOT / "src").rglob("*.py"))
    read = set(re.findall(r"environ(?:\.get\(|\[)[\"'](\w+)", code))
    listed = set(re.findall(r"^(\w+)=", (ROOT / ".env.example").read_text(), re.M))
    return [f".env.example and the code disagree on {name}" for name in sorted(read ^ listed)]


def unused_code() -> list[str]:
    trees = [ast.parse(p.read_text()) for p in (*ROOT.glob("src/oj_teach/*.py"), *ROOT.glob("scripts/*.py"))]
    defined = {n.name for t in trees for n in t.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    used = {n.id for t in trees for n in ast.walk(t) if isinstance(n, ast.Name)}
    used |= {n.attr for t in trees for n in ast.walk(t) if isinstance(n, ast.Attribute)}
    used |= {a.name for t in trees for n in ast.walk(t) if isinstance(n, ast.ImportFrom) for a in n.names}
    return [f"unused: {name}" for name in sorted(defined - used)]


def main() -> int:
    readme = (ROOT / "README.md").read_text()
    claims = readme_claims()
    found = readme_problems(readme, claims) + claim_problems(readme, claims, (ROOT / "quality/CLAIMS.md").read_text())
    found += link_problems() + settings_problems() + unused_code()
    print("\n".join(found) or "No problems found.")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
