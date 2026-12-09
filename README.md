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
.venv/bin/pip install -e ".[train,test]"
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

**Read the last row carefully.** A model that never sees the picture reaches 85.7%, because pothole and non-pothole images in this dataset tend to come from different sources. The 96.4% is therefore not an estimate of accuracy on your roads. No outside test set has been run yet.

The model has 39,457 parameters and is 160,298 bytes. Inference took a median of 0.45 ms per image on one Apple silicon CPU thread, excluding image decoding and resizing.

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

## Documentation

- [Build your own task](docs/GUIDE.md)
- [Architecture](ARCHITECTURE.md)
- [Add-on packs](docs/PACKS.md)
- [Image Check dataset card](tasks/image-check/DATASET_CARD.md)
- [Known issues and limits](KNOWN_ISSUES.md)
- [Manual test](MANUAL_TEST.md)
- [Status](STATUS.md), [Roadmap](ROADMAP.md), [Versions](VERSIONS.md), [Tasks](TASKS.md)
- [Contributing](CONTRIBUTING.md), [Security](SECURITY.md), [Code of conduct](CODE_OF_CONDUCT.md), [Changelog](CHANGELOG.md)

## Learn more

On openjetty.ai, by Ajay Jetty:

- [How OJ Teach works: the pipeline, the worked example and its results](https://www.openjetty.ai/products/oj-teach)

Blog posts:

- [How OJ Teach is built: a small model you own, for one job](https://www.openjetty.ai/blog/how-oj-teach-is-built)
- [OJ Teach: a small image model for one job](https://www.openjetty.ai/blog/oj-teach-small-image-models-for-one-job)

## License

The code is MIT. The dataset is not part of this repo and keeps its own license, CC BY 4.0. See the [dataset card](tasks/image-check/DATASET_CARD.md) for attribution and the open question about selling a trained model.

## Contact

Questions, issues or enterprise use: hello@openjetty.ai
