"""Train the same recipe with other seeds. Never reads test images; saves no model.

Scores are on the excluded ambiguous images, which no run trains on or chooses with.
Validation figures are shown too, but validation chose each run's epoch and threshold."""
import json, sys
from pathlib import Path

import numpy as np

from oj_teach.metrics import classification_report
from oj_teach.task import Task, read_json
from oj_teach.train import fit, load_images, predict_scores

task = Task.load(sys.argv[1])
seeds = [int(s) for s in sys.argv[2:]]
split = read_json(task.split_path)
tx, ty = load_images(task, split["splits"]["train"])
vx, vy = load_images(task, split["splits"]["validation"])
ex, ey = load_images(task, split["excluded_rows"])
out_path = task.results_dir / "seeds.json"
runs = read_json(out_path)["runs"] if out_path.exists() else []
for seed in seeds:
    model, threshold, facts = fit(task, tx, ty, vx, vy, None, seed)
    runs.append({"seed": seed, "threshold": threshold, "best_epoch": facts["best_epoch"],
                 "train_seconds": facts["train_seconds"], "validation_chosen_on": facts["validation"],
                 "excluded_never_used": classification_report(ey, predict_scores(model, ex), threshold)})
    out_path.write_text(json.dumps({"test_images_used": 0, "runs": runs}, indent=1, sort_keys=True) + "\n")
