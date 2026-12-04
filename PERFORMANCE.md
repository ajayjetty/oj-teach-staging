# Performance

Measured on one Apple silicon laptop at low priority, with other work running. The small model runs locally, so it has no per-image charge. A large model's cost and speed have not been measured.

| Task | Median | Slow end (95th percentile) | Source |
|---|---|---|---|
| Answer one image, without decoding | 0.45 ms | 0.47 ms | `oj-teach evaluate`, 2026-11-23 |
| Generated 12-megapixel JPEG, with decoding | 57 ms | 59 ms | `scripts/latency.py` |
| Generated 12-megapixel PNG, with decoding | 241 ms | 256 ms | `scripts/latency.py` |
| Local server, 1 client | 10.2 ms | 10.5 ms | `scripts/load.py` |
| Local server, 2 clients | 12.1 ms | 12.8 ms | `scripts/load.py` |

Training took 357 seconds on 2 CPU threads. The stored results are in `tasks/image-check/results/`.
