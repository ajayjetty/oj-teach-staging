# Third-party notices

OJ Teach is MIT licensed. It does not bundle these packages; pip installs them. Licenses were read from installed package metadata on 2026-11-29. Packages they install in turn are listed below. Libraries bundled inside the downloaded packages have not been reviewed.

| Package | Version | License | Used for |
|---|---|---|---|
| NumPy | 2.0.2 | BSD | running |
| Pillow | 11.3.0 | MIT-CMU | running |
| ONNX Runtime | 1.19.2 | MIT | running |
| PyTorch | 2.8.0 | BSD-3-Clause | training |
| ONNX | 1.18.0 | Apache 2.0 | exporting |
| pytest | 8.4.2 | MIT | testing |

Installed by the packages above, from the same metadata on 2026-12-04, at the versions in `requirements.lock`:

| License | Packages |
|---|---|
| MIT | coloredlogs, exceptiongroup, humanfriendly, iniconfig, pluggy, tomli |
| BSD | fsspec, Jinja2, MarkupSafe, mpmath, networkx, protobuf, Pygments, sympy |
| Apache 2.0 | flatbuffers |
| Apache 2.0 or BSD | packaging |
| Python Software Foundation | typing_extensions |
| Unlicense | filelock |

The included Image Check model was trained on a CC BY 4.0 dataset. See its [dataset card](tasks/image-check/DATASET_CARD.md) for attribution and limits.
