# Quality evidence: level 1

Date: 2026-12-04, branch `v2-work`. **Level 1 is not claimed**: B1 is open. CI is not used, by the owner's rule, so every check is a command run on the laptop.

Commands run from the repo folder. `rules` means `python scripts/check_rules.py`, which printed `No problems found.` and exited 0. Five tests plant a fault for A2, A4, A6, B5 and K3 and each was caught. `suite` means `python -m pytest -q`; its result is in the last section.

| Check | Result | Evidence |
|---|---|---|
| A2 module boundary | Pass | `rules`: the core imports no pack, and serving does not load the training library |
| A4 no word matching decides meaning | Pass | `rules`: 3 text matches, all skipping hidden files. The large model answers through a typed field |
| A5 old path removed | Pass | `git grep -c "read_label(task, reply)" -- src` prints 1: the new paid-call path replaced the old one |
| A6 one way to do each thing | Pass | `rules`: one file calls the hosted model |
| B1 strict type check | **Not run** | No type checker is installed, and installing one is a download. All 87 functions in `src` have typed arguments and returns |
| B3 typed values | Not applicable | No database. Results are JSON numbers with the unit in the field name |
| B5 no hidden failure | Pass | `rules`: 4 handlers that neither raise nor return, each reviewed in the script |
| C2 suite green | Pass | `suite`: 48 passed here; 22 passed on `main` on 2026-12-03 |
| F3 a tool not offered cannot run | Not applicable | The large model is offered one answer field and no action |
| F4 nothing leaves without a yes | Pass | `test_nothing_is_sent_without_an_explicit_paid_run` |
| F5 nothing is sent twice | Pass | `test_every_paid_call_is_recorded_and_none_is_repeated`. A call that failed is sent again on the next run |
| H2 secrets from the environment | Pass | `git ls-files \| grep -E '(^\|/)\.env($\|\.)' \| grep -v example` prints nothing |
| I3 one lockfile | Pass | `pip install --dry-run --no-index --no-deps -r requirements.lock`: all 24 already satisfied |
| J1 audit log | Not applicable | No user records are kept |
| J2 every model call recorded | Pass | Same test as F5; `oj-teach calls` prints them. Covers paid calls, not the local model |
| J4 limits never cut work | Reviewed | Limits found: 15 MB and 64 megapixels per photo, 10 seconds for a stalled upload, 64 tokens for the typed answer. Each ends in a clear refusal or error, none shortens a result |
| K1 old data readable | Pass | `test_committed_v1_model_still_answers`: the V1 model file answers under this code |
| K3 nothing deletes user data | Pass | `rules`: no delete call. `test_folder_import_never_replaces_a_downloaded_datasets_list` failed before the fix and passes after it |
| M4 web and phone match | Pass | One page serves both; `git diff --stat main -- src/oj_teach/demo.html` prints nothing, so no screen changed |

## Full suite

2026-12-04, the commit that adds this line, through the laptop's heavy-job slot, 2 threads: `48 passed, 8 warnings in 25.23s`. Peak memory was 363 MB on the earlier 41-test run. The warnings are PyTorch notices about its older export method.
