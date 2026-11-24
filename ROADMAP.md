# Roadmap

**Every date here is a target, not a promise.** The owner changes this file. The work behind it is in [TASKS.md](TASKS.md), the pass or fail gates are in [VERSIONS.md](VERSIONS.md), and what exists today is in [STATUS.md](STATUS.md).

## The aim

When one narrow, high-volume task runs on a large general model, help a builder find out whether a small model they own can do that job, and prove the answer with measurements. The honest result may be "keep the large model". OJ Teach reports that result as readily as a win.

## Rules that do not move

- Only datasets whose license permits the use. The source and license are recorded before training.
- The test set is held out. Near-duplicates never cross a split.
- Only measured numbers are reported, each with the command that produced it.
- A paid model call needs an explicit flag, a key and the operator's own prices.
- Images are not committed to this repo.
- Private until the owner says publish.

## Plan

| Target | Version | What a user can do | Proof |
|---|---|---|---|
| Dec 2026 | **V1: one worked example** | Run Image Check from the command line and a local page, and read its measured results | Free tests, held-out evaluation, owner's hand test |
| Jan to Feb 2027 | **V2: a fair comparison** | Compare the small model with a large model on accuracy, cost and speed, on real-world photos | A recorded paid run inside an owner-approved budget, and an outside test set |
| Mar to May 2027 | **V3: your own task** | Start a new task from a template and follow the same steps on their own dataset | A second worked example built only through the template |
| Jun to Aug 2027 | **V4: ready to run and to publish** | Deploy the model as a container, watch for drift, and adopt it after review | Quality level 2 evidence and the owner's publish decision |

## Not on this roadmap

- Safety-critical decisions. Image Check is a teaching example.
- Training large models or fine-tuning language models.
- Hosting a service for other people.
