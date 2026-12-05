# Changelog

## Branch `v2-work` (not merged)

- Commands: `crossval`, `outside`, `decide`, `import-folder` and `drift`.
- Cross-validation, large-image latency and local load measured.
- Third-party notices for direct dependencies.
- Every paid model call is recorded with size, time and cost (`oj-teach calls`). A stopped comparison continues without paying again for answers it already has.
- Fixed: `compare --run --limit 0` would have sent the whole test set. Counts below 1 are now refused.
- Importing a photo folder refuses to replace a downloaded dataset's file list.
- A broken `task.json` is named, with the missing setting.
- Known failures print one plain line instead of an error dump.
- Training saves its whole state after every epoch, and a stopped run resumes to the same model.
- Training images are loaded into one array as they are read, so memory holds them once, not twice.
- `METRICS.md`: every measured result with its date, data, baseline and pre-written rule.
- Build checks (`scripts/check_rules.py`) and locked versions (`requirements.lock`).

## Unreleased (V1, not tagged)

- Toolkit: pin, fetch, split, train, export, evaluate, compare, predict and serve.
- Image Check trained and evaluated on held-out images.
- Pack boundary and required dataset rights.
- The large-model comparison is built and has not been run.
