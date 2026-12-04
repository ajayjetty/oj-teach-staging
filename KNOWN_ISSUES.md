# Known issues

Each line says what happens, how often if known, and what to do.

## High

1. **The dataset leaks image source.** File size and dimensions alone reach 85.7% accuracy on the test set. The model trains with quality-equalizing augmentation and drops to 94.4% on degraded images, but how much it relies on source is unknown. In cross-validation it was right on 90.4% of the 280 images the metadata baseline got wrong, so it does not rely on metadata alone; visual source cues remain unmeasured. *Do:* do not read 96.4% as real-world accuracy. V2 adds an outside test set.
2. **No outside test set.** Every figure comes from one dataset. Accuracy on other roads, cameras, night scenes and weather is unknown. *Do:* try your own photos using `MANUAL_TEST.md`.
3. **The large-model comparison has not been run.** The code path is tested only with a stand-in. Accuracy, cost and speed against a large model are unknown. *Do:* treat any "cheaper" or "as good" claim as unproven.
4. **Rights to sell a trained model are unconfirmed.** Per-image sources are not published and the license record warns about third-party content. *Do:* get legal review before selling a model trained on this dataset.

## Medium

5. **It misses potholes.** On the held-out test it missed 7 of 144, and 14 of 144 on degraded images. *Do:* never use it as the only check for a safety matter.
6. **False alarms.** It wrongly flagged 7 of 248 non-pothole test images.
7. **Non-road photos are not refused.** The model always answers pothole or no pothole, even for a photo of a cat. How often it says pothole on such images is not measured. In one browser check, a blank grey image scored 0.677 against the 0.747 cutoff, so content-free images can land close to a "pothole" answer.
8. **The score is not a calibrated probability.** The demo says so. The decision threshold, 0.747, was chosen on validation images to maximize F1.
9. **One training seed.** Run-to-run variation on the same data has not been measured. Across five cross-validation folds (strict rule) accuracy ranged from 93.9% to 96.6%.
10. **Some near-duplicates cross sets.** Zero pairs at the 6-bit grouping rule, but a looser check found 23 cross-set pairs touching 4 of 392 test images, some judged by an automated reviewer to be frames from the same drive. The effect on test figures is unmeasured and likely small. *Do:* V2 groups by drive or source, with a looser rule, on a fresh test set.
11. **Latency excludes decoding.** The 0.45 ms median covers model inference only, on one machine. With decoding, a generated 12-megapixel image took a median of 57 ms (JPEG) and 241 ms (PNG). Real phone photos were not timed.

## Low

12. **Tested on Python 3.9 on Apple silicon only.** Other platforms are unverified.
13. **Numeric warnings during evaluation.** NumPy can print divide or overflow warnings from the metadata baseline on macOS. The published baseline was produced with these warnings present. On `v2-work` the calculation no longer raises them.
14. **The dataset listing API caps folder listings at 1,000 files.** `oj-teach manifest` uses the latest-version record and refuses to continue if the version or file counts change.
15. **The demo server is for local use.** It binds to 127.0.0.1 and has no sign-in. Do not expose it to a network.
16. **No CI, by the owner's rule.** GitHub Actions are not used. Tests are run on the laptop.
17. **Quality standard level not claimed.** Level 1 is recorded in `quality/EVIDENCE.md`. The type checker (B1) has not been run because none is installed. Level 2 has not been run.
18. **Measured figures predate the threshold search fix.** The 0.747 threshold and every result in `results/` were produced when the threshold search rounded candidates to 3 decimals, which could skip the best threshold. The search now tries every unrounded validation score. The model has not been retrained. On validation images only, the fixed search picks 0.7474 instead of 0.747, with the same counts (140, 7, 4, 245), so the stored threshold and test figures are unchanged in effect. *Do:* nothing for this model; the next training run uses the fixed search.
19. **`import-folder` replaces the task's pinned file list.** Run without `--task`, it replaces Image Check's own `manifest.json`. Found by reading the code on 2026-12-04; not fixed. *Do:* always pass `--task` with your own task folder; `git checkout` restores Image Check's list.
20. **Versions are locked for Python 3.9 on Apple silicon only.** `requirements.lock` has no hashes and may not cover what PyTorch needs on Linux.
