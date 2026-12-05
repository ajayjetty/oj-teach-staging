# README claims and their proof

`python scripts/check_docs.py` fails if a README sentence has no row here, if a row quotes text the README no longer has, or if a named test or file does not exist. Measured figures are checked separately, against the stored results.

| README says | Proof |
|---|---|
| An MIT toolkit | `LICENSE` |
| record its rights | `test_training_refuses_unrecorded_rights` |
| split it without leakage | `test_make_split_refuses_leaking_split`, `test_near_duplicates_stay_in_one_split` |
| train a small model on CPU, evaluate it | `test_pipeline_learns_and_holds_out` |
| export it | `test_export_matches_recorded_hash` |
| serve it | `test_server_answers_and_refuses` |
| finding out with measurements whether you should | `test_decision_needs_evidence_then_follows_limits` |
| **Image Check** is the worked example | `tasks/image-check/task.json` |
| does this photo show a pothole? | `test_committed_v1_model_still_answers` |
| Private and in progress | Status |
| must not be used for safety decisions | Limit |
| See [STATUS.md] | Instruction |
| Needs Python 3.9 to 3.12 | `test_python_range_matches_pinned_wheels`. Run on 3.9 only |
| run commands from the repo folder or pass `--task` | `test_default_task_without_editable_install` |
| the demo needs no dataset download, key or GPU | `test_committed_v1_model_still_answers` |
| choose a road photo | Instruction |
| Images stay on your computer and are not saved | `test_a_checked_photo_is_not_saved_or_sent` |
| held-out images the model never trained on | `test_training_never_loads_test_rows` |
| Full figures are in | Instruction |
| Read the last row carefully | Instruction |
| No outside test set has been run yet | `test_steps_called_unrun_have_no_result` |
| one seed | `tasks/image-check/results/crossval-strict.json` |
| Each fold is scored once by a model that did not train on it | `test_crossval_never_uses_test_or_scored_fold_in_choices` |
| it uses more than file size and dimensions | `tasks/image-check/results/crossval-strict.json` |
| their small difference does not measure leakage | Limit |
| The intervals treat images as independent | Limit |
| The comparison with a large model has not been run | `test_steps_called_unrun_have_no_result` |
| There is no measured claim here | Limit |
| `fetch` downloads about 2 GB and keeps about 93 MB | Measured 2026-12-04: `tasks/image-check/manifest.json` sizes add to 2.04 GB; the kept images use 93 MB on disk |
| Each run of `evaluate` is logged | `test_each_evaluation_is_logged` |
| It does not refuse photos that are not of roads | Limit |
| It does not give a calibrated probability | Limit |
| It has not been compared with a large model | `test_steps_called_unrun_have_no_result` |
| It is not for safety decisions | Limit |
| runs 56 tests with no network and no key | `quality/EVIDENCE.md` |
| All 56 passed on 2026-12-04 | `quality/EVIDENCE.md` |
| Checks against the quality standard are in | Instruction |
