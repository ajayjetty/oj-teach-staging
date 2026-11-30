# Hand test: OJ Teach V1

Five cases, about 15 minutes. No key, no paid call, nothing is published. Run every command from the repo folder on the build laptop, which already has the dataset images in `data/`. Mark each case pass or fail. If anything differs from "Expected", write what you saw at the bottom.

Before you start, have 2 of your own road photos ready: one with a pothole and one without.

## Case 1. Install and free tests (about 4 minutes)

```bash
cd ~/Desktop/"Claude Projects"/OJ-Teach
```

```bash
.venv/bin/python -m pytest -q
```

**Expected:** the last line starts with `29 passed`. Pass / Fail: ____

## Case 2. Two known images on the demo page (about 4 minutes)

Copy two held-out images the model never trained on to your Desktop:

```bash
cp data/image-check/images/00cad77e63d5297b0e8407804ad03b396c8859db0f1ae0a6347feec8fbc7254e.png ~/Desktop/known-pothole.png
```

```bash
cp data/image-check/images/00cc0c8825876d1a51b9b768a71243eb39991bea9973e1a9ce62e087cf8b772e.png ~/Desktop/known-road.png
```

```bash
.venv/bin/oj-teach serve
```

Open http://127.0.0.1:8765, then choose each file.

**Expected:**
- `known-pothole.png` shows **Pothole**, with a model score of 0.991.
- `known-road.png` shows **No pothole**, with a model score of 0.142.
- Both say the cutoff is 0.747.

Pass / Fail: ____

## Case 3. A file that is not an image (about 1 minute)

Keep the page open. Choose any `.txt` or `.pdf` file.

**Expected:** **Could not check this file**, then "The file could not be read as an image." There is no technical error text. Choosing `known-road.png` again works normally. Pass / Fail: ____

## Case 4. Your own photos (about 3 minutes)

Choose your pothole photo, then your road photo.

**Expected:** no fixed answer. These are the model's first images from outside its dataset, and on them it can be wrong (see `KNOWN_ISSUES.md` items 1 and 2). Write what each one showed:

- Pothole photo showed: ____________
- Road photo showed: ____________

Stop the server with Ctrl+C.

## Case 5. Honest claims (about 3 minutes)

```bash
.venv/bin/oj-teach compare
```

**Expected:** the output includes `"status": "NOT RUN"`, and no model is called.

Then open `README.md` and check the "Measured results" section.

**Expected:** it shows 96.4% held-out accuracy and states that file size and dimensions alone reach 85.7%, so 96.4% is not real-world accuracy. Pass / Fail: ____

## Your decision

- All of cases 1, 2, 3 and 5 pass, and case 4 is acceptable to you: reply "yes" and V1 gets tagged `v0.1.0` in the private repo. That is a private tag. It does not make anything public.
- Anything else: write it here, and it goes into `KNOWN_ISSUES.md`.

Notes:
