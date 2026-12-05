# Metrics

Every measured result for OJ Teach's worked example, Image Check (does this photo show a pothole?). Each row names its date, data, baseline and the rule it was judged by. A rule counts only if it was written before the run. Results that fall short stay listed. Stored results are in `tasks/image-check/results/`.

## Accuracy

| Date | Measurement | Data | Baseline | Result | Rule written before the run | Verdict |
|---|---|---|---|---|---|---|
| 2026-11-23 | Held-out test | 392 images never trained on | Always "no pothole": 63.3%. File size and dimensions only: 85.7% | 96.4% (95% interval 94.1 to 97.9), recall 95.1%, precision 95.1% | V1 gate: measure on held-out images with intervals, beside both baselines. No accuracy level was set | Gate item met. No accuracy target existed |
| 2026-11-23 | Same images, degraded | 392, shrunk and recompressed | Same | 94.4%, recall 90.3% | Same | Gate item met |
| 2026-11-23 | Ambiguous images left out of training | 219 | None | 98.2% | None | Not judged |
| 2026-12-03 | Held-out recheck, same model file | 392 | Same | Identical counts (137, 7, 7, 241) | Must match the first run exactly | Pass |
| 2026-11-29 | Cross-validation, strict duplicate rule | 2,224 train and validation images, 0 test | Metadata only: 87.4% | 95.0% (folds 93.9% to 96.6%) | None | Not judged |
| 2026-11-29 | Cross-validation, standard rule | Same | Metadata only: 87.5% | 95.3% (folds 94.1% to 96.2%) | None | Not judged |
| 2026-12-04 | Three more training seeds | Ambiguous 219; validation | Shipped model: 98.2% | 98.6%, 99.5%, 99.1%. Cutoff ranged 0.41 to 0.74 | None | Not judged. The cutoff spread is a known issue |
| 2026-12-04 | Score calibration | 396 validation images, which also chose the cutoff | None | Calibration error 0.059, Brier 0.039 | None | Not judged. Optimistic by design |
| Not run | Outside photos | None yet | None | None | `docs/COMPARISON-RULES.md`: recall at least 95% on at least 100 photos | Waiting for photos |
| Not run | Large-model comparison | None yet | None | None | `docs/COMPARISON-RULES.md`: at most 1 point of accuracy lost | Waiting for budget |

## Speed and memory

| Date | Measurement | Result | Source |
|---|---|---|---|
| 2026-11-23 | One image, model only, one thread | Median 0.45 ms, slow end 0.47 ms | `evaluation.json` |
| 2026-11-29 | Generated 12-megapixel image, with decoding | Median 57 ms JPEG, 241 ms PNG | `latency-large.json` |
| 2026-11-29 | Local server, generated 1600x1200 JPEG | 97.5 requests a second with 1 client, 169.0 with 2; 0 of 200 failed | `load.json` |
| 2026-11-23 | Training | 357 seconds, 2 CPU threads | `train.json` |
| 2026-12-04 | Loading training images | Peak memory 2.04 times the images' size before the change, under 1.25 after | `test_loading_images_does_not_double_memory` |

Timings come from one shared Apple silicon laptop at low priority. No outside test set and no large-model run exist, so none of these figures is real-world accuracy.
