# STATUS

Updated: 2026-12-05. **This file is on branch `v2-work`; the hand-test build is `main` at `6119672` and is unchanged.** Private staging repo: `ajayjetty/oj-teach-staging`. Nothing is published.

| Built | AI or real-data test | Hand test | State | Next | Only Ajay decides |
|---|---|---|---|---|---|
| Yes: V1, plus early V2 work on `v2-work` | Held-out test 96.4% on 392 images ([METRICS.md](METRICS.md)). No outside photos, no large-model run | Not done | Open | Hand test, then the `v0.1.0` tag | Hand test, outside photos, a budget for the comparison, the mypy download |

Tests: `OMP_NUM_THREADS=3 nice -n 19 .venv/bin/python -m pytest -q`, 56 passed on `v2-work` on 2026-12-04.

**V1 gate: NOT PASSED.** All build work is done. It waits for the owner's hand test (`HAND-TEST.md`, 5 cases, about 15 minutes; the longer `MANUAL_TEST.md` is optional) and then the `v0.1.0` tag.

## Proven, with measurements

| Claim | Figure | Proof |
|---|---|---|
| Dataset license on the repository's record | CC BY 4.0 | `tasks/image-check/DATASET_CARD.md` |
| Files downloaded and hash-verified | 2,966 of 2,966 | `oj-teach fetch` |
| Duplicate pairs across splits | 0 at the 6-bit grouping rule; a looser check finds 23 pairs touching 4 test images | `tasks/image-check/split.json` |
| Held-out test accuracy | 96.4% on 392 images (95% interval 94.1 to 97.9) | `tasks/image-check/results/evaluation.json` |
| Pothole precision and recall | 95.1% and 95.1% (7 false alarms, 7 misses) | same |
| Degraded test images | 94.4% accuracy, 90.3% recall | same |
| Majority-class baseline | 63.3% | same |
| File-metadata baseline, no pixels | 85.7% | same |
| Excluded ambiguous images, never trained on | 98.2% on 219 images | same |
| Model size | 39,457 parameters, 160,298 bytes | parameters: `tasks/image-check/results/train.json`; bytes: `tasks/image-check/model/model.json` |
| Training time | 357 seconds, CPU, 2 threads, low priority | `tasks/image-check/results/train.json` |
| Inference | median 0.45 ms, p95 0.47 ms, one thread, excluding decoding | `evaluation.json` |
| Exported model matches trained model | largest logit difference under 0.000001 | `model.json` |
| Free tests from a clean clone | 15 passed, outside network denied, no key | run on 2026-11-23 |
| Demo page in a real browser | answers, refuses a non-image, recovers, fits a 375 px width | checked on 2026-11-23 |
| Test set measured as a whole | once, for this model. Single test images were also scored to pick the two `HAND-TEST.md` examples and to check the CLI and server, and test images were compared for near-duplicates. None of this changed the model | `tasks/image-check/results/test_set_runs.jsonl` |

| Release review | 9 findings from 7 adversarial judges; 8 confirmed and fixed (7 with a test or as a test; the eighth was a citation in this file), the ninth (leakage) reproduced and documented but not fixed; 3 deliberate code breaks each fail a test | commits `21de872` and later |

## Early work on `v2-work` (no later gate is claimed)

| Claim | Figure | Proof |
|---|---|---|
| Cross-validation, strict duplicate rule | 95.0% on 2,224 images (folds 93.9% to 96.6%), 0 test images used, one seed | `results/crossval-strict.json` |
| Cross-validation, standard rule | 95.3% (folds 94.1% to 96.2%) | `results/crossval-standard.json` |
| Metadata-only, same folds | 87.4% strict, 87.5% standard | same |
| Model accuracy where metadata is wrong | 90.4% of 280 strict, 89.2% of 279 standard | same |
| Generated 12-megapixel image, with decoding | median 57 ms JPEG, 241 ms PNG | `results/latency-large.json` |
| Local server, generated 1600x1200 JPEG | 97.5 requests/s with 1 client, 169.0 with 2; 0 of 200 failed | `results/load.json` |
| Free tests, rerun 2026-12-03 | `main` 22 passed; `v2-work` 56 passed on 2026-12-04, no failures | `OMP_NUM_THREADS=3 nice -n 19 .venv/bin/python -m pytest -q` |
| Three more training seeds (1, 2, 3), no test images used | Excluded ambiguous images: 98.6%, 99.5%, 99.1% on 219 (the shipped model: 98.2%). Validation: 96.2%, 97.2%, 97.0%. The chosen cutoff moved from 0.41 to 0.74 | `results/seeds.json`. Only 23 of the 219 are potholes, so this measures stability, not accuracy |
| Held-out check, rerun 2026-12-03, same model file | 96.4% on 392, every count identical (137, 7, 7, 241); degraded, metadata and excluded figures identical; 2.5 s, 458 MB peak | `results/evaluation-recheck-2026-12-03.json`; the test set's second whole run, logged in `test_set_runs.jsonl` |

Results are under `tasks/image-check/`. Timings were taken on a shared laptop at low priority, with other work running. Drift, outside scoring, the decision rule and folder import are tested on generated images only.

## Not proven

- **Zero leakage.** Some near-duplicates cross sets at a looser rule; see `KNOWN_ISSUES.md` item 10.
- **Real-world accuracy.** The dataset leaks image source, and no outside test set has been run.
- **Any comparison with a large model.** The step is built and labeled `NOT RUN`. No paid call was made, so accuracy, cost and speed against a large model are unknown.
- **The right to sell a trained model.** Needs legal review.
- **Behavior on non-road photos or other platforms.**
- **Any level of the quality standard.** Both levels are recorded in `quality/EVIDENCE.md`. Level 1 lacks only the type check (installing a checker is a download). Level 2 has open and partial items.

## Owner list for V1

1. Run the hand test in `MANUAL_TEST.md`.
2. If it passes, approve the `v0.1.0` tag.

## Next, after the V1 gate

No roadmap item is left that is free and needs no decision. Item 8 is extra work beyond the roadmap. Proposed, in order:

1. OWNER: hand test V1 (`HAND-TEST.md` on `main`).
2. OWNER yes to download: Bandung Pothole Image Dataset (50 images, CC BY 4.0) as the first outside test. Too small to settle accuracy: the pass rules (`docs/COMPARISON-RULES.md`) need 100, so a larger set is still wanted.
3. OWNER yes and budget: one large-model run on the 392 test images. `compare` with no flags shows what would be sent.
4. OWNER yes to download: the garbage folders of the same dataset, to measure answers on non-pothole scenes.
5. OWNER choice and download: a second worked example through the template.
6. OWNER decision: container (Docker is not installed here).
7. A person other than the builder follows the guide.
   OWNER yes to download: a free type checker (mypy), the last open level 1 quality check.
8. Done: three more training seeds and score calibration from validation images.
9. After V1 passes: review and merge `v2-work`. Also fix the old test count (`15 passed`, should be `22 passed`) in `main`'s `MANUAL_TEST.md`; left alone to keep the hand-test build fixed.

## Running now

Nothing. The seeds run finished on 2026-12-04, 22:53 to 23:12. The old paused process was stopped first, and a watcher would have stopped the new run above 60% of the Mac's memory in use or at 6:45 am. Peak memory in use was 60%, for the whole Mac. Results are in the table above.

## Resume exactly

```bash
git clone https://github.com/ajayjetty/oj-teach-staging.git oj-teach && cd oj-teach && git switch v2-work
python3 -m venv .venv && .venv/bin/python -m pip install --upgrade pip && .venv/bin/pip install -e ".[train,test]"
OMP_NUM_THREADS=3 nice -n 19 .venv/bin/python -m pytest -q   # expect 56 passed
.venv/bin/oj-teach fetch && .venv/bin/oj-teach split          # images, about 2 GB, only for dataset work
```

On `main` the tests expect 22 passed. Do not retrain or re-run `evaluate` without a reason; the test set has had two whole runs, both logged.

## Picking this up from another account

- Clone `ajayjetty/oj-teach-staging`, then follow the README quickstart. The trained model is in the repo.
- Dataset images are not in git. Run `oj-teach fetch` to download them (about 2 GB), then `oj-teach split`, which reproduces the committed split.
- Do not run `oj-teach evaluate` again for this model. The test set has been opened once, and that run is logged in `tasks/image-check/results/test_set_runs.jsonl`.
- Rule (owner, permanent): all sessions together use at most half the laptop's CPU, memory (8 GB) and power. Train with 2 threads under `nice -n 10` or lower priority, through `"$HOME/Desktop/Claude Projects/OpenJetty-work/heavy-slots/run-heavy.sh" <label> nice -n 10 <command>`, one heavy job on the whole Mac at a time.
- Rule (owner, 2026-11-30, permanent): no GitHub Actions. Trigger no workflow, add no workflow file, never turn Actions on, never wait for or cite CI. Run checks on the laptop, one heavy job at a time, 3 cores, nice 19, 4 GB, and report the command and result.
- Rule: commit and push after every step. Nothing goes public without the owner's yes.
- Work continues on branch `v2-work` (`git switch v2-work`), not `main`. Next work after the V1 gate is V2 in `VERSIONS.md`.
