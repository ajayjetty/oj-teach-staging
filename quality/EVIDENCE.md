# Quality evidence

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
| C2 suite green | Pass | `suite`: 54 passed here; 22 passed on `main` on 2026-12-03 |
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

## Level 2 (not claimed)

`docs` means `python scripts/check_docs.py`, which printed `No problems found.` and exited 0.

| Check | Result | Evidence |
|---|---|---|
| A1 architecture page | Pass | `docs`: every file path in `ARCHITECTURE.md` exists |
| A3 no dead code | Pass | `docs`: no function or class in `src` or `scripts` is unused |
| A7 settings from the environment | Pass | One setting, `ANTHROPIC_API_KEY`. Results are files the user asked for |
| B2 type escapes | Pass | `git grep -nE "type: ignore" -- 'src/*.py'` prints nothing. Use of `Any` is not counted |
| B4, B6 bad input refused in plain words | Pass | `test_server_answers_and_refuses`, `test_a_known_failure_is_one_plain_line`, `test_a_broken_task_file_is_named` |
| C1 clean clone, no keys, no network | Pass | Commit `aeff639`: 49 passed. Outside network blocked and checked (`curl` failed). Used already installed packages |
| C3 outcome tests | Partial | Training, serving, comparing, importing and drift are tested on their results. Not mapped flow by flow |
| C4 tests can fail | Pass | Five breaks, five red tests: answer flipped, leaking split saved, paid answer bought twice, checked photo saved, evaluation log overwritten |
| C5 made-up fixtures | Pass | Test pictures are drawn by code |
| C6, D2 recorded real-model run | **Open** | Needs a paid run. The small model has a recorded held-out evaluation |
| D1 success criteria | Pass | `docs/COMPARISON-RULES.md`, written before any large-model run |
| D3, D4, D7 regression and negative cases | **Open** | Not written for the large-model comparison |
| E1 to E5, F1, F2, F6, F7 | Partial | The large model sees one image and one fixed question, and can return only one of two labels (`test_compare_refuses_free_text_answer`). No case with hidden instructions in an image has been run |
| C7, G1, G2 account isolation | Not applicable | No accounts |
| H1 no secrets in history | Partial | A search of every commit for common key formats found none. `gitleaks` is not installed |
| H4 no real names | **Open** | The owner's word list is kept outside the repo |
| I1 known vulnerabilities | **Open** | No scanner is installed |
| I2 licences | Partial | All 24 locked packages are listed in `THIRD_PARTY_NOTICES.md`, none GPL or unknown. Bundled libraries are not reviewed |
| J3 cost and latency published | Partial | `PERFORMANCE.md`. Large-model cost is unmeasured |
| J5 health and timeouts | Pass | `/health` exists; `test_server_drops_slow_upload`. The paid call has a 60 second timeout |
| K2, K5 upgrade and rollback | Not applicable | Nothing has been released |
| L1, L2 README claims proven | Pass | `docs` checks every measured figure against stored results, and every README sentence against [CLAIMS.md](CLAIMS.md) |
| L3 quick start from a clean machine | Partial | A fresh install is a download and was not rerun |
| L4, L6 settings and standard files | Pass | `docs` |
| L5 links | Partial | `docs` checks links inside the repo, not outside ones |
| M1 accessibility scan | **Open** | No scanner is installed |
| N1, N2, N4 known issues | Pass | `KNOWN_ISSUES.md`; the import issue left it with a test that failed before the fix |
| N3 owner reads the list | **Open** | Owner |

## Full suite

2026-12-04, the commit that adds this line, through the laptop's heavy-job slot, 2 threads: `54 passed, 8 warnings in 12.97s`. The warnings are PyTorch notices about its older export method.
