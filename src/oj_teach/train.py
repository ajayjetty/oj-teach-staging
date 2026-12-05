"""Train a small CNN from scratch on CPU. No pretrained weights."""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn

from .metrics import best_threshold, classification_report
from .preprocess import normalize, to_array
from .task import Task, read_json, write_json


def block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Depthwise separable convolution, then downsample."""
    return nn.Sequential(
        nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False),
        nn.BatchNorm2d(in_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(in_channels, out_channels, 1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(16), nn.ReLU(inplace=True)
        )
        self.body = nn.Sequential(block(16, 32), block(32, 64), block(64, 128), block(128, 192))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(192, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(self.stem(x))).squeeze(1)


def load_images(task: Task, rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    """Fill one array image by image, so memory holds the images once, not twice."""
    if not rows:
        raise ValueError("There are no images to load.")
    images: np.ndarray | None = None
    for index, row in enumerate(rows):
        with Image.open(task.images_dir / f"{row['sha256']}.png") as image:
            pixels = to_array(image)
        if images is None:
            images = np.empty((len(rows), *pixels.shape), dtype=np.uint8)
        images[index] = pixels
    positive = task.labels[1]
    labels = np.array([1 if row["label"] == positive else 0 for row in rows], dtype=np.int64)
    return images, labels


def equalize_quality(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Randomly shrink and JPEG-compress, so image quality stops predicting the class."""
    if rng.random() >= 0.6:
        return image
    height, width = image.shape[:2]
    side = int(rng.integers(40, 110))
    small = Image.fromarray(image).resize((side, side), Image.BILINEAR)
    buffer = io.BytesIO()
    small.save(buffer, format="JPEG", quality=int(rng.integers(30, 85)))
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        return np.asarray(compressed.convert("RGB").resize((width, height), Image.BILINEAR), dtype=np.uint8)


def augment(batch: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    output = []
    size = batch.shape[1]
    for image in batch:
        current = equalize_quality(image, rng)
        if rng.random() < 0.5:
            current = current[:, ::-1]
        pad = size // 8
        padded = np.pad(current, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        top, left = rng.integers(0, 2 * pad + 1, size=2)
        current = padded[top : top + size, left : left + size]
        gain = rng.uniform(0.75, 1.25)
        output.append(np.clip(current.astype(np.float32) * gain, 0, 255).astype(np.uint8))
    return np.stack(output)


@torch.no_grad()
def predict_scores(model: nn.Module, images: np.ndarray, batch_size: int = 64) -> np.ndarray:
    model.eval()
    scores = [
        torch.sigmoid(model(torch.from_numpy(normalize(images[start : start + batch_size])))).numpy()
        for start in range(0, len(images), batch_size)
    ]
    return np.concatenate(scores)


def run_key(
    settings: dict[str, Any], seed: int, epochs: int,
    train_x: np.ndarray, train_y: np.ndarray, val_x: np.ndarray, val_y: np.ndarray,
) -> str:
    """Identifies one training run: its settings, seed, length, training code and exact images and labels."""
    digest = hashlib.sha256(json.dumps([settings, seed, epochs, torch.__version__], sort_keys=True).encode())
    digest.update(Path(__file__).read_bytes())
    for array in (train_x, train_y, val_x, val_y):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def save_atomically(path: Path, state: dict[str, Any]) -> None:
    """A stop during saving leaves the previous checkpoint whole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    torch.save(state, partial)
    os.replace(partial, path)


def fit(
    task: Task, train_x: np.ndarray, train_y: np.ndarray, val_x: np.ndarray, val_y: np.ndarray,
    epochs: int | None, seed: int, checkpoint: Path | None = None,
) -> tuple[SmallNet, float, dict[str, Any]]:
    """Train, keep the best validation epoch, pick the threshold on validation only.

    With `checkpoint`, the whole training state is saved after every epoch, and a stopped run
    continues from its last saved epoch to the same model an unstopped run would give. The file
    name gets the run's key added, so a different run never reuses or blocks another's state.
    """
    settings = task.config["train"]
    torch.set_num_threads(int(settings["threads"]))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = SmallNet()
    total_epochs = int(epochs or settings["epochs"])
    batch_size = int(settings["batch_size"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    steps = max(1, len(train_x) // batch_size) * total_epochs
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, settings["learning_rate"], total_steps=steps)
    positive_weight = torch.tensor((train_y == 0).sum() / max(1, (train_y == 1).sum()), dtype=torch.float32)
    loss_function = nn.BCEWithLogitsLoss(pos_weight=positive_weight)

    best_state, best_f1, best_epoch = None, -1.0, -1
    history: list[dict[str, Any]] = []
    first_epoch, earlier_seconds, resumed_after = 0, 0.0, None
    run = run_key(settings, seed, total_epochs, train_x, train_y, val_x, val_y)
    if checkpoint is not None:
        checkpoint = checkpoint.with_name(f"{checkpoint.stem}-{run[:16]}{checkpoint.suffix}")
    if checkpoint is not None and checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu")
        if state["run"] != run:
            raise ValueError(f"The checkpoint {checkpoint} does not match its own run key.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        best_state, best_f1, best_epoch = state["best_state"], state["best_f1"], state["best_epoch"]
        history, first_epoch, earlier_seconds = state["history"], state["epoch"], state["seconds"]
        resumed_after = first_epoch
        print(json.dumps({"resumed_after_epoch": first_epoch}), flush=True)
    started = time.perf_counter()
    for epoch in range(first_epoch, total_epochs):
        model.train()
        order = rng.permutation(len(train_x))
        losses = []
        for start in range(0, len(order) - batch_size + 1, batch_size):
            index = order[start : start + batch_size]
            inputs = torch.from_numpy(normalize(augment(train_x[index], rng)))
            targets = torch.from_numpy(train_y[index]).float()
            optimizer.zero_grad()
            loss = loss_function(model(inputs), targets)
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        scores = predict_scores(model, val_x)
        threshold = best_threshold(val_y, scores)
        report = classification_report(val_y, scores, threshold)
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), "val_f1": report["f1"]})
        print(json.dumps(history[-1]), flush=True)
        if (report["f1"] or 0.0) > best_f1:
            best_f1 = report["f1"] or 0.0
            best_epoch = epoch + 1
            best_state = {key: value.clone() for key, value in model.state_dict().items()}
        if checkpoint is not None:
            save_atomically(checkpoint, {
                "run": run, "epoch": epoch + 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "numpy_rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(), "best_state": best_state, "best_f1": best_f1,
                "best_epoch": best_epoch, "history": history,
                "seconds": earlier_seconds + time.perf_counter() - started,
            })

    if best_state is None:
        raise RuntimeError("Training produced no usable epoch.")
    model.load_state_dict(best_state)
    scores = predict_scores(model, val_x)
    threshold = best_threshold(val_y, scores)
    return model, threshold, {
        "epochs": total_epochs,
        "best_epoch": best_epoch,
        "validation": classification_report(val_y, scores, threshold),
        "train_seconds": earlier_seconds + time.perf_counter() - started,
        "resumed_after_epoch": resumed_after,
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "history": history,
    }


def train(task: Task, epochs: int | None = None) -> dict[str, Any]:
    task.require_rights()
    settings = task.config["train"]
    split = read_json(task.split_path)
    train_x, train_y = load_images(task, split["splits"]["train"])
    val_x, val_y = load_images(task, split["splits"]["validation"])
    model, threshold, facts = fit(
        task, train_x, train_y, val_x, val_y, epochs, settings["seed"], task.checkpoint_dir / "train.pt"
    )
    task.model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), task.model_dir / "model.pt")
    summary = {
        "architecture": "SmallNet",
        "pretrained_weights": False,
        "parameters": sum(p.numel() for p in model.parameters()),
        "threshold": threshold,
        "threads": int(settings["threads"]),
        **facts,
        "checkpoint": str(Path(facts["checkpoint"]).relative_to(task.root.parent.parent)),
    }
    write_json(task.results_dir / "train.json", summary)
    return summary
