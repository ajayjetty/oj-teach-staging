# Tasks

A task is ticked only when its proof exists. Tasks marked OWNER need the owner. Later versions get their task lists when the version before them passes.

## V1: one worked example, measured honestly

- [x] **1.** Choose a narrow task and a dataset with a permissive license, checked on the repository's own record. *Proof:* `tasks/image-check/task.json`, and `manifest_from_record` refuses a changed license (test).
- [x] **2.** Pin every dataset file by SHA-256. *Proof:* `tasks/image-check/manifest.json`, 2,966 files.
- [x] **3.** Download and verify every file; list every failure. *Proof:* `oj-teach fetch` report.
- [x] **4.** Split with whole near-duplicate groups and a leakage check that refuses to save a leaking split. *Proof:* `tasks/image-check/split.json` and tests.
- [x] **5.** Train a small model from scratch on CPU at low priority. *Proof:* `tasks/image-check/results/train.json`.
- [x] **6.** Choose the decision threshold on validation images only. *Proof:* `train.py` and `train.json`.
- [x] **7.** Export to ONNX and check it agrees with the trained model. *Proof:* `tasks/image-check/model/model.json`.
- [x] **8.** Evaluate the exported model on held-out images. *Proof:* `tasks/image-check/results/evaluation.json`.
- [x] **9.** Measure two shortcut checks: a file-metadata baseline and degraded test images. *Proof:* same file.
- [x] **10.** Build the large-model comparison as a labeled, unrun step. *Proof:* `oj-teach compare` prints `NOT RUN`; tests use a stand-in transport.
- [x] **11.** Command line and local demo page. *Proof:* tests, and one real run of each.
- [x] **12.** Dataset card with source, license, attribution and limits. *Proof:* `tasks/image-check/DATASET_CARD.md`.
- [x] **13.** `KNOWN_ISSUES.md`, `MANUAL_TEST.md` and `STATUS.md`. *Proof:* the files, with figures matching the results files.
- [x] **14.** Free tests pass from a clean clone. *Proof:* 15 passed on 2026-11-23 from a fresh clone, with outside network denied and no key set.
- [ ] **15.** OWNER: hand test with `MANUAL_TEST.md`. *Proof:* the owner's yes.
- [ ] **16.** BLOCKED on task 15: tag `v0.1.0`. *Proof:* the tag exists.

## Early V2 to V4 work on branch `v2-work`

Built before the V1 gate passed. None of it counts toward a later gate until re-verified after V1.

- Built and measured: grouped cross-validation, large-image latency, local load (one machine, at most two clients).
- Built, tested on generated images only: outside-photo scoring, decision rule, folder datasets, drift check.
- Written: `docs/DECIDE.md`, guide updates, `THIRD_PARTY_NOTICES.md` (direct dependencies only).
