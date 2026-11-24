"""Run the exported model. Needs only onnxruntime, numpy and Pillow."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from .preprocess import decode, normalize, to_array
from .task import read_json


class Predictor:
    def __init__(self, model_dir: Path, threads: int = 1) -> None:
        self.info = read_json(model_dir / "model.json")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_dir / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def scores(self, images: np.ndarray) -> np.ndarray:
        """Probability of the positive label for an NHWC uint8 batch."""
        logits = self.session.run(None, {"image": normalize(images)})[0]
        return 1.0 / (1.0 + np.exp(-logits))

    def predict_bytes(self, data: bytes) -> dict[str, Any]:
        image = to_array(decode(data, int(self.info["image_size"])))
        score = float(self.scores(image[None])[0])
        threshold = float(self.info["threshold"])
        negative, positive = self.info["labels"]
        return {
            "label": positive if score >= threshold else negative,
            "score": score,
            "threshold": threshold,
            "question": self.info["question"],
        }
