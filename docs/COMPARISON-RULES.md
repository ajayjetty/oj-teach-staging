# Pass rules for the Image Check comparison

Written on 2026-12-04, before any large model was run. The small model's own test score (96.4%) was already known, so these rules are blind to the large model's result only. The owner may change the limits before the first run, not after it.

## The run counts only if

1. All 392 held-out images are sent to one named model, with the fixed question in `task.json`. No image is dropped.
2. The small model file is the one in `evaluation.json` (`decide` checks this).
3. Every call is in `model_calls.jsonl`. A failed call is tried again and stays in the record; an answer, right or wrong, is never asked for again.
4. The question is not changed after any result is seen. A changed question is a new run, and both are reported.

## The small model passes only if

| Rule | Limit | Why |
|---|---|---|
| Accuracy lost against the large model | At most 1 percentage point | 3 images of 392 |
| Recall on outside photos | At least 95% | It misses 4.9% of potholes on the held-out test today |
| Outside photos | At least 100, covering both labels | Below that the interval is too wide to read |

```bash
oj-teach decide --min-recall 0.95 --max-accuracy-loss 0.01 --min-images 100
```

## What is reported whatever the outcome

- Accuracy, recall and precision of both models, with 95% intervals.
- Total cost, including calls that failed, and the median and slow-end time.
- `KEEP THE LARGE MODEL` or `CANNOT DECIDE`, as plainly as a pass.

Fifty outside photos, the set now awaiting a yes, cannot satisfy the third rule. The result would be `CANNOT DECIDE`.
