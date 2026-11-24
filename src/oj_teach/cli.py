"""The oj-teach command."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .packs import resolve_task
from .preprocess import BadImage
from .task import Task



def default_task(here: Path = Path(__file__)) -> Path:
    """The Image Check folder in the source tree, or under the current folder for a non-editable install."""
    source = here.resolve().parents[2] / "tasks" / "image-check"
    if (source / "task.json").is_file():
        return source
    return Path.cwd() / "tasks" / "image-check"


DEFAULT_TASK = default_task()


def show(value: Any) -> None:
    print(json.dumps(value, indent=1, sort_keys=True))


def parser() -> argparse.ArgumentParser:
    main = argparse.ArgumentParser(prog="oj-teach", description="Train, evaluate and serve a small one-job model.")
    main.add_argument("--task", default=str(DEFAULT_TASK), help="task folder (default: Image Check)")
    commands = main.add_subparsers(dest="command", required=True)
    commands.add_parser("manifest", help="pin the dataset's files and hashes")
    commands.add_parser("fetch", help="download and verify the images")
    commands.add_parser("split", help="make a train, validation and test split with no leakage")
    train = commands.add_parser("train", help="train on CPU")
    train.add_argument("--epochs", type=int)
    commands.add_parser("export", help="export to ONNX")
    commands.add_parser("evaluate", help="measure on the held-out test images")
    compare = commands.add_parser("compare", help="plan or run the large-model comparison")
    compare.add_argument("--run", action="store_true", help="send images to the hosted model (paid)")
    compare.add_argument("--model")
    compare.add_argument("--input-price", type=float, help="dollars per million input tokens")
    compare.add_argument("--output-price", type=float, help="dollars per million output tokens")
    compare.add_argument("--limit", type=int)
    predict = commands.add_parser("predict", help="check one image")
    predict.add_argument("image")
    serve = commands.add_parser("serve", help="start the local demo page")
    serve.add_argument("--port", type=int, default=8765)
    return main


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        task = Task.load(resolve_task(args.task))
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    if args.command == "manifest":
        from .data import build_manifest
        manifest = build_manifest(task)
        show({"files": len(manifest["files"]), "license": manifest["license"], "doi": manifest["doi"]})
    elif args.command == "fetch":
        from .data import fetch
        report = fetch(task)
        show({"total": report["total"], "ok": report["ok"], "failed": len(report["failed"])})
        return 1 if report["failed"] else 0
    elif args.command == "split":
        from .split import make_split
        show({key: value for key, value in make_split(task).items() if key not in ("splits", "excluded_rows")})
    elif args.command == "train":
        from .train import train
        show({key: value for key, value in train(task, args.epochs).items() if key != "history"})
    elif args.command == "export":
        from .export import export
        show(export(task))
    elif args.command == "evaluate":
        from .evaluate import evaluate
        show(evaluate(task))
    elif args.command == "compare":
        from . import compare
        if not args.run:
            show(compare.plan(task, args.limit))
            return 0
        if not args.model or args.input_price is None or args.output_price is None:
            print("A paid run needs --model, --input-price and --output-price.", file=sys.stderr)
            return 2
        show(compare.run(task, args.model, args.input_price, args.output_price, args.limit))
    elif args.command == "predict":
        from .predictor import Predictor
        try:
            show(Predictor(task.model_dir).predict_bytes(Path(args.image).read_bytes()))
        except (BadImage, OSError) as error:
            print(f"Could not check that file: {error}", file=sys.stderr)
            return 1
    elif args.command == "serve":
        from .predictor import Predictor
        from .serve import make_server
        server = make_server(Predictor(task.model_dir), args.port)
        print(f"Image Check is running at http://127.0.0.1:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
