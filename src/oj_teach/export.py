"""Export the trained model to ONNX, so serving does not need PyTorch."""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from .task import Task, read_json, write_json
from .train import SmallNet


def export(task: Task) -> dict[str, Any]:
    model = SmallNet()
    model.load_state_dict(torch.load(task.model_dir / "model.pt", map_location="cpu"))
    model.eval()
    size = task.image_size
    sample = torch.zeros(1, 3, size, size)
    path = task.model_dir / "model.onnx"
    torch.onnx.export(
        model, (sample,), str(path), input_names=["image"], output_names=["logit"],
        dynamic_axes={"image": {0: "batch"}, "logit": {0: "batch"}}, opset_version=17, dynamo=False,
    )
    probe = torch.from_numpy(np.random.default_rng(0).uniform(-1, 1, (4, 3, size, size)).astype(np.float32))
    with torch.no_grad():
        expected = model(probe).numpy()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"image": probe.numpy()})[0]
    difference = float(np.max(np.abs(expected - actual)))
    if difference > 1e-3:
        raise RuntimeError(f"The exported model disagrees with the trained model by {difference}.")
    info = {
        "task": task.name,
        "question": task.config["question"],
        "labels": list(task.labels),
        "image_size": size,
        "threshold": read_json(task.results_dir / "train.json")["threshold"],
        "onnx_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "onnx_bytes": path.stat().st_size,
        "max_logit_difference_from_pytorch": difference,
    }
    write_json(task.model_dir / "model.json", info)
    return info
