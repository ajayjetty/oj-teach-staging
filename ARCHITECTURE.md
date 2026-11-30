# Architecture

```text
task.json -> manifest -> fetch -> split -> train -> export -> evaluate -> serve
                                                                 |
                                                     compare (paid, explicit)
```

A **task** is a folder holding `task.json`. Everything specific to a job lives there. The core in `src/oj_teach/` knows nothing about potholes.

| File | Job |
|---|---|
| `src/oj_teach/cli.py` | Where every command enters |
| `src/oj_teach/task.py` | Loads a task and enforces recorded dataset rights |
| `src/oj_teach/packs.py` | The add-on boundary for installed packs |
| `src/oj_teach/data.py` | Pins files by hash, downloads and verifies them |
| `src/oj_teach/preprocess.py` | The one image decoding path, for training and serving |
| `src/oj_teach/split.py` | Near-duplicate grouping, the split and the leakage check |
| `src/oj_teach/train.py` | The small CNN and the training loop |
| `src/oj_teach/export.py` | ONNX export, checked against the trained model |
| `src/oj_teach/predictor.py` | Runs the exported model, with no PyTorch |
| `src/oj_teach/evaluate.py` | Held-out metrics, baselines and the degraded-image check |
| `src/oj_teach/crossval.py` | Grouped cross-validation, never reads test images |
| `src/oj_teach/outside.py` | Outside photos and the decision rule |
| `src/oj_teach/folder.py` | Local folders as a dataset |
| `src/oj_teach/metrics.py` | Metric calculations |
| `src/oj_teach/compare.py` | The only place a hosted model is called |
| `src/oj_teach/serve.py` | Local JSON endpoint and demo page |

## Decisions

- **No pretrained weights.** Common ImageNet weights bring ImageNet's terms into the model's rights. Training from scratch keeps the rights question to one dataset.
- **The threshold is chosen on validation only.** The test set takes no part in any choice.
- **What is evaluated is what is served.** `evaluate` loads the exported ONNX file.
- **A large model answers through a forced typed tool call.** Reply text is never parsed.
- **Data lives outside git** in `data/`, which is ignored.
