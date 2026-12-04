# When is the small model good enough?

Choose your limits **before** you look at results, then run one command:

```bash
oj-teach decide --min-recall 0.95 --max-accuracy-loss 0.01 --min-images 100
```

Pick your own numbers from what a miss costs you. Image Check's are in [its pass rules](COMPARISON-RULES.md).

The command answers `CANNOT DECIDE` unless it has an outside photo result that is large enough and covers both labels, a large-model run on the whole held-out test set, and results that belong to the same model file. Otherwise it answers `SMALL MODEL MEETS THE LIMITS` or `KEEP THE LARGE MODEL`.

It compares point estimates, so use enough photos that the 95% intervals are narrow. It does not weigh cost or speed: read those in the comparison result.

## Outside photos

Make a folder with one subfolder per label, named exactly `pothole` and `no_pothole` for Image Check, then run `oj-teach outside <folder> --source "where they came from"`. Photos that match or nearly match a dataset image are left out and listed. So are unreadable and repeated files.
