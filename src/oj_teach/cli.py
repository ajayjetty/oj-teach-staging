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


def at_least_one(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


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
    train.add_argument("--epochs", type=at_least_one)
    commands.add_parser("export", help="export to ONNX")
    commands.add_parser("evaluate", help="measure on the held-out test images")
    compare = commands.add_parser("compare", help="plan or run the large-model comparison")
    compare.add_argument("--run", action="store_true", help="send images to the hosted model (paid)")
    compare.add_argument("--model")
    compare.add_argument("--input-price", type=float, help="dollars per million input tokens")
    compare.add_argument("--output-price", type=float, help="dollars per million output tokens")
    compare.add_argument("--limit", type=at_least_one)
    commands.add_parser("calls", help="show the last 10 paid model calls: size, time and cost")
    cross = commands.add_parser("crossval", help="grouped cross-validation, never reads test images")
    cross.add_argument("--folds", type=int, default=5)
    cross.add_argument("--rule", choices=["standard", "strict"], default="strict")
    cross.add_argument("--epochs", type=at_least_one)
    outside = commands.add_parser("outside", help="score your own labeled photos")
    outside.add_argument("folder")
    outside.add_argument("--source", required=True, help="where the photos came from")
    decide = commands.add_parser("decide", help="apply your limits to the recorded evidence")
    decide.add_argument("--min-recall", type=float, required=True)
    decide.add_argument("--max-accuracy-loss", type=float, required=True)
    decide.add_argument("--min-images", type=int, required=True)
    folder = commands.add_parser("import-folder", help="use a local folder as the dataset")
    folder.add_argument("folder")
    drifted = commands.add_parser("drift", help="compare new unlabeled photos with the validation images")
    drifted.add_argument("folder")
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
    elif args.command == "calls":
        from .compare import recorded_calls
        show(recorded_calls(task)[-10:])
    elif args.command == "crossval":
        from .crossval import cross_validate
        show(cross_validate(task, args.folds, args.rule, args.epochs))
    elif args.command == "drift":
        from .drift import drift
        try:
            show(drift(task, Path(args.folder)))
        except ValueError as error:
            print(error, file=sys.stderr)
            return 2
    elif args.command in ("outside", "decide", "import-folder"):
        from .folder import import_folder
        from .outside import decide, evaluate_outside
        try:
            if args.command == "outside":
                show(evaluate_outside(task, Path(args.folder), args.source))
            elif args.command == "decide":
                show(decide(task, args.min_recall, args.max_accuracy_loss, args.min_images))
            else:
                report = import_folder(task, Path(args.folder))
                show({"total": report["total"], "ok": report["ok"], "failed": report["failed"]})
                return 1 if report["failed"] else 0
        except ValueError as error:
            print(error, file=sys.stderr)
            return 2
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
