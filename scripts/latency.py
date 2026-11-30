"""Measure decode-plus-predict time on generated 12-megapixel images (not real photos)."""
import io, json, platform, sys, time
from pathlib import Path

import numpy as np
from PIL import Image

from oj_teach.predictor import Predictor

task = Path(sys.argv[1])
predictor = Predictor(task / "model", threads=1)
rng = np.random.default_rng(0)
small = Image.fromarray(rng.integers(0, 256, (300, 400, 3), dtype=np.uint8))
image = small.resize((4000, 3000), Image.BICUBIC)
out = {"note": "generated image, not a photo; includes decode, resize and inference; one machine",
       "pixels": [4000, 3000], "runs": 30, "platform": platform.platform()}
for fmt, options in (("JPEG", {"quality": 90}), ("PNG", {})):
    buffer = io.BytesIO()
    image.save(buffer, fmt, **options)
    data = buffer.getvalue()
    predictor.predict_bytes(data)
    times = []
    for _ in range(30):
        start = time.perf_counter()
        predictor.predict_bytes(data)
        times.append((time.perf_counter() - start) * 1000)
    out[fmt] = {"bytes": len(data), "median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95))}
(task / "results" / "latency-large.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
print(json.dumps(out))
