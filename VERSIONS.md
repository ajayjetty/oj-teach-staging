# Versions

OJ Teach moves one version at a time.

1. A version's gate passes before any task of the next version starts.
2. A gate is pass or fail. An item that needs the owner holds the gate shut until it is done.
3. A passed version is tagged in git. No tag, not passed.

## V1: one worked example, measured honestly

Tasks 1 to 16. Tag when passed: `v0.1.0`. Quality level asked: 1 (private build).

**The user's problem.** "I want to know whether a small model can do one narrow image job, without trusting a headline number."

**Gate. All of these, or it has not passed:**

- [ ] The free test suite passes from a clean clone with no network and no key.
- [ ] The dataset's source and license are checked against the repository's own record and written in a dataset card.
- [ ] Every file is pinned by SHA-256 and verified on download.
- [ ] The split has zero exact or near-duplicate pairs across train, validation and test.
- [ ] Image Check is trained on CPU and measured on held-out images, with confidence intervals.
- [ ] Results are shown next to a majority-class baseline, a file-metadata baseline and a degraded-image test.
- [ ] The model is exported, and the exported model is what gets evaluated and served.
- [ ] The command line and local demo page work.
- [ ] `KNOWN_ISSUES.md` and `MANUAL_TEST.md` are written.
- [ ] **OWNER:** hand test with `MANUAL_TEST.md`.
- [ ] **OWNER:** tag `v0.1.0` after the hand test.

The large-model comparison is built in V1 but is **not run**. Its first real run is a V2 gate item.

## V2: a fair comparison

**Gate:**

- [ ] A large-model run on the same held-out images, inside a budget the owner approved, with tokens, cost and latency recorded.
- [ ] An outside test set from a different source, so the result does not rest on one dataset's collection habits.
- [ ] The source-quality shortcut in `KNOWN_ISSUES.md` is measured as fixed or the claim is narrowed.
- [ ] A written decision rule: when the small model is good enough, and when it is not.
- [ ] Owner's hand test.

## V3: your own task

**Gate:**

- [ ] A task template and a guide that go from a question to a served model.
- [ ] A dataset license check that stops a task with no recorded license.
- [ ] A second worked example on a different job, built only through the template.
- [ ] A person other than the builder follows the guide and records where they got stuck.

## V4: ready to run and to publish

**Gate:**

- [ ] Container image, health check and load measurement.
- [ ] Drift check on new images.
- [ ] Every level 1 and level 2 check of the quality standard has evidence or an owner-agreed exception.
- [ ] Third-party notices, security policy, contributing guide and changelog.
- [ ] **OWNER:** the publish decision.
