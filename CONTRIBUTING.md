# Contributing

1. Upgrade pip, then install with `pip install -e ".[train,test]"` and run `python -m pytest -q`. Tests need no network, key or real dataset.
2. Add a test that fails without your change.
3. Report only measured numbers, with the command that produced them.
4. Do not commit dataset images, keys or real personal data.
5. A new dataset needs its source and rights recorded from the original repository.
6. Do not tune anything against the test set. Use validation data.
7. Open a pull request using the template and say what you did not verify.
