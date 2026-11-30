# Build your own task

1. **Pick one narrow question** with a yes or no answer that a person can check.
2. **Find a dataset** with human labels. Read the license on the original repository, not on a re-upload.
3. **Copy the template.** Copy `tasks/_template` to `tasks/your-task` and fill in `task.json`, including every field under `rights`. Training refuses a task whose rights are blank.
4. **Pin and fetch.** The built-in fetcher reads Mendeley Data records. For your own files, make one subfolder per label and run `oj-teach --task tasks/your-task import-folder <folder>`.
5. **Split.** Run `oj-teach --task tasks/your-task split`. Look at the excluded count.
6. **Train and check validation.** Improve the model using validation results only.
7. **Evaluate once.** Run `export`, then `evaluate`. Compare against both baselines. If the metadata baseline is high, your dataset leaks its source.
8. **Test on outside images** that came from somewhere else.
9. **Compare with a large model** only with your own key, prices and budget. `compare` with no flags shows what would be sent and calls nothing.
10. **Decide.** Keeping the large model is a valid result.
11. **Watch for drift.** `oj-teach drift <folder>` compares at least 30 new unlabeled photos with your validation images. It reports difference, not accuracy; no drift does not mean the answers are right.
