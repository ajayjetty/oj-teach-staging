# OJ Teach

An MIT toolkit for replacing one narrow, high-volume model task with a small model you own, and for finding out with measurements whether you should.

The steps: pick one task, choose an open dataset, record its rights, split it without leakage, train a small model on CPU, evaluate it, export it and serve it.

**Image Check** is the worked example. It answers one question: does this photo show a pothole?

> Private and in progress. Image Check is a teaching example and must not be used for safety decisions. See [STATUS.md](STATUS.md).

## Quickstart

Needs Python 3.9 to 3.12 (3.13 and newer have no wheels for the pinned numpy and onnxruntime). Use the editable install below; with a plain `pip install .`, run commands from the repo folder or pass `--task`. The trained model is in the repo, so the demo needs no dataset download, key or GPU.

```bash
python3 -m venv .venv
```

```bash
.venv/bin/python -m pip install --upgrade pip
```

```bash
.venv/bin/pip install -c requirements.lock -e ".[train,test]"
```

```bash
.venv/bin/python -m pytest -q
```

```bash
.venv/bin/oj-teach serve
```

Then open http://127.0.0.1:8765 and choose a road photo. Images stay on your computer and are not saved.

## Measured results

Exported model, 392 held-out images the model never trained on. Full figures are in [evaluation.json](tasks/image-check/results/evaluation.json).

| Check | Accuracy | Pothole recall | Pothole precision |
|---|---|---|---|
| **Image Check, held-out test** | **96.4%** (95% interval 94.1 to 97.9) | 95.1% | 95.1% |
| Same images, deliberately degraded | 94.4% | 90.3% | 94.2% |
| Baseline: always answer "no pothole" | 63.3% | 0% | not applicable |
| Baseline: file size and dimensions only, no pixels | 85.7% | 70.8% | 87.9% |

**Read the last row carefully.** A model that never sees the picture reaches 85.7%, which suggests that pothole and non-pothole images in this dataset often come from different sources. The 96.4% is therefore not an estimate of accuracy on your roads. No outside test set has been run yet.

The model has 39,457 parameters and is 160,298 bytes. Inference took a median of 0.45 ms per image on one Apple silicon CPU thread, excluding image decoding and resizing.

### Cross-validation (branch `v2-work`)

Five folds over the 2,224 training and validation images, 0 test images, one seed. Each fold is scored once by a model that did not train on it, with its stopping epoch and threshold chosen on a different fold.

| Duplicate rule | Accuracy | Range across folds | Pothole recall | Pothole precision | Metadata only |
|---|---|---|---|---|---|
| Strict | 95.0% (94.0 to 95.8) | 93.9% to 96.6% | 92.9% | 93.5% | 87.4% |
| Standard | 95.3% (94.4 to 96.1) | 94.1% to 96.2% | 92.2% | 95.0% | 87.5% |

On images the metadata baseline gets wrong, the image model is right on 90.4% of 280 (strict) and 89.2% of 279 (standard). So it uses more than file size and dimensions, but visual differences between sources may still help it. The two rows use different folds, so their small difference does not measure leakage. The intervals treat images as independent, which near-duplicates are not.

A generated 12-megapixel image took a median of 57 ms as JPEG and 241 ms as PNG, including decoding, on the same machine ([latency-large.json](tasks/image-check/results/latency-large.json)).

**The comparison with a large model has not been run.** There is no measured claim here that the small model is cheaper, faster or as accurate as a large one.

## Reproduce

```bash
.venv/bin/oj-teach fetch
```

```bash
.venv/bin/oj-teach split
```

```bash
nice -n 15 .venv/bin/oj-teach train
```

```bash
.venv/bin/oj-teach export
```

```bash
.venv/bin/oj-teach evaluate
```

`fetch` downloads about 2 GB and keeps about 93 MB of resized images. Each run of `evaluate` is logged, because repeatedly checking the test set weakens it.

## What it does not do

It does not refuse photos that are not of roads.
It does not give a calibrated probability.
It has not been compared with a large model.
It is not for safety decisions.

## Tests

`.venv/bin/python -m pytest -q` runs 56 tests with no network and no key. All 56 passed on 2026-12-04. Checks against the quality standard are in [quality/EVIDENCE.md](quality/EVIDENCE.md).

## Documentation

- [Metrics](METRICS.md)

- [Build your own task](docs/GUIDE.md)
- [Architecture](ARCHITECTURE.md)
- [Add-on packs](docs/PACKS.md)
- [Image Check dataset card](tasks/image-check/DATASET_CARD.md)
- [Known issues and limits](KNOWN_ISSUES.md)
- [Manual test](MANUAL_TEST.md)
- [Status](STATUS.md), [Roadmap](ROADMAP.md), [Versions](VERSIONS.md), [Tasks](TASKS.md)
- [Contributing](CONTRIBUTING.md), [Security](SECURITY.md), [Code of conduct](CODE_OF_CONDUCT.md), [Changelog](CHANGELOG.md)

## License

The code is MIT. The dataset is not part of this repo and keeps its own license, CC BY 4.0. See the [dataset card](tasks/image-check/DATASET_CARD.md) for attribution and the open question about selling a trained model.
