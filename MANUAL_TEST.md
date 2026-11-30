# Manual test

A hand test for the owner. It takes about fifteen minutes and needs no key and no paid call. Tick each line. If a line does not match, that is a finding: write what you saw in `KNOWN_ISSUES.md`.

Have ready: 5 of your own photos of potholes, 5 of ordinary roads, 1 photo with no road, and 1 non-image file such as a `.txt`. Photos you took yourself are best, because the model has never seen them.

## 1. Setup

```bash
python3 -m venv .venv
```

```bash
.venv/bin/python -m pip install --upgrade pip
```

```bash
.venv/bin/pip install -e ".[train,test]"
```

```bash
.venv/bin/python -m pytest -q
```

- [ ] Install finishes without an error.
- [ ] The tests end with `29 passed`.

## 2. Demo page

```bash
.venv/bin/oj-teach serve
```

Open http://127.0.0.1:8765.

- [ ] The page is titled Image Check and says images stay on this computer.
- [ ] Your 5 pothole photos: write how many say "Pothole": ____ of 5.
- [ ] Your 5 road photos: write how many say "No pothole": ____ of 5.
- [ ] The no-road photo: write what it says: ____. A wrong answer here is a known limit, but note it.
- [ ] The non-image file says "Could not check this file" with no technical error text.
- [ ] The page reads well on a narrow window and in dark mode.
- [ ] Using only Tab and Enter or Space, you can reach the chooser and pick a file.

Stop the server with Ctrl+C.

## 3. Command line

```bash
.venv/bin/oj-teach predict "/path/to/your/photo.jpg"
```

- [ ] It prints the label, score and threshold.

```bash
.venv/bin/oj-teach compare
```

- [ ] It prints `NOT RUN` and makes no model call.

## 4. Read the claims

- [ ] `README.md` says plainly that file metadata alone reaches 85.7%, and that 96.4% is not real-world accuracy.
- [ ] `tasks/image-check/DATASET_CARD.md` gives the source, license and attribution, and marks resale of a trained model as unconfirmed.
- [ ] `KNOWN_ISSUES.md` contains nothing you would be uncomfortable showing a CTO, and leaves out nothing you know of.

## 5. Your decision

- [ ] Do your own photos match the measured result well enough to continue to V2? Yes or no: ____
- [ ] If yes, tag `v0.1.0`. Nothing is published by this test.
