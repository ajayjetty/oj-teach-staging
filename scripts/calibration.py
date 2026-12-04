"""How well the exported model's score matches the share of potholes, on validation images.
Validation also chose the threshold and stopping epoch, so this is optimistic."""
import json, sys

import numpy as np

from oj_teach.evaluate import score_all
from oj_teach.predictor import Predictor
from oj_teach.task import Task, read_json
from oj_teach.train import load_images

task = Task.load(sys.argv[1])
x, y = load_images(task, read_json(task.split_path)["splits"]["validation"])
scores = score_all(Predictor(task.model_dir), x)
edges = np.linspace(0, 1, 11)
bins, ece = [], 0.0
for low, high in zip(edges[:-1], edges[1:]):
    inside = (scores >= low) & ((scores < high) | (high == 1))
    if inside.any():
        mean, rate = float(scores[inside].mean()), float(y[inside].mean())
        ece += inside.mean() * abs(mean - rate)
        bins.append({"range": [float(low), float(high)], "n": int(inside.sum()), "mean_score": mean, "pothole_share": rate})
out = {"images": len(y), "expected_calibration_error": float(ece), "brier": float(np.mean((scores - y) ** 2)), "bins": bins,
       "note": "validation images, which also chose the threshold and epoch; no test images"}
(task.results_dir / "calibration.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
print(json.dumps(out))
