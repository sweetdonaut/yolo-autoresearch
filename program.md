# yolo-autoresearch

This is an experiment to have the LLM do its own research on small object detection with YOLOv11 on the VisDrone dataset (drone/aerial imagery).

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar26`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed constants, dataset download, evaluation function. Do not modify.
   - `train.py` — the file you modify. Hyperparameters, model selection, augmentation, training.
4. **Verify dataset exists**: Check that `datasets/VisDrone/` contains the data. If not, tell the human to run `uv run prepare.py`.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs on a single GPU. The training script runs for a **fixed time budget of 5 minutes** (wall clock). You launch it simply as: `uv run train.py`.

**What you CAN do:**
- Modify `train.py` — this is the only Python file you edit. Everything is fair game: model selection (yolo11n/s/m), hyperparameters, optimizer, augmentation, batch size, image size, loss weights, freeze strategy.
- Create custom model architecture YAML files (e.g. adding a P2 detection head for small objects) and reference them from `train.py`.
- Add Ultralytics callbacks in `train.py` for custom training strategies.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It contains the fixed evaluation function, dataset config, and training constants (time budget, eval image size, etc).
- Change the time budget (`TIME_BUDGET_HOURS` in `prepare.py`).
- Change the dataset (`DATASET` in `prepare.py`).
- Install new packages or add dependencies. You can only use what's already in `pyproject.toml`.
- Modify the output format (the `---` summary block at the end of `train.py`).

**The goal is simple: get the HIGHEST map50_95.**

NOTE: This is HIGHER = better, the opposite direction from val_bpb in the original LLM autoresearch.

Since the time budget is fixed, you don't need to worry about training time — it's always 5 minutes. Everything is fair game: change the model size, the optimizer, the augmentation, the image size, the loss weights. The only constraint is that the code runs without crashing and finishes within the time budget.

**VRAM** is a soft constraint. Some increase is acceptable for meaningful map50_95 gains, but it should not blow up dramatically.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a great outcome — that's a simplification win. When evaluating whether to keep a change, weigh the complexity cost against the improvement magnitude.

**The first run**: Your very first run should always be to establish the baseline, so you will run the training script as is.

## VisDrone-specific context

VisDrone is a drone/aerial imagery dataset with **small objects** (pedestrians, cars, bicycles, etc. seen from above). Key things to know:

- **Image size matters a lot**: Small objects benefit hugely from larger input resolution (1280 vs 640). This is often the single biggest improvement.
- **flipud makes sense**: Unlike ground-level photos, aerial images can reasonably be flipped vertically.
- **P2 detection head**: Adding a 4th detection scale (higher resolution feature map) can significantly improve small object detection. This requires a custom model YAML.
- **mosaic + scale**: These augmentations are particularly effective for small objects as they create more diverse training examples.
- **The objects are small**: Default YOLO settings are tuned for COCO which has larger objects. VisDrone performance (mAP) will be significantly lower than COCO benchmarks.

## Output format

Once the script finishes it prints a summary like this:

```
---
map50_95:         0.178500
map50:            0.312400
precision:        0.423100
recall:           0.298700
training_seconds: 312.5
peak_vram_mb:     4200.1
num_params_M:     2.6
model:            yolo11n.pt
imgsz:            640
batch:            16
```

You can extract the key metric from the log file:

```
grep "^map50_95:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated — commas break in descriptions).

The TSV has a header row and 5 columns:

```
commit	map50_95	memory_gb	status	description
```

1. git commit hash (short, 7 chars)
2. map50_95 achieved (e.g. 0.178500) — use 0.000000 for crashes
3. peak memory in GB, round to .1f (e.g. 4.1 — divide peak_vram_mb by 1024) — use 0.0 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:

```
commit	map50_95	memory_gb	status	description
a1b2c3d	0.178500	4.1	keep	baseline yolo11n
b2c3d4e	0.195200	8.3	keep	increase imgsz to 1280
c3d4e5f	0.172000	4.0	discard	switch to SGD optimizer
d4e5f6g	0.000000	0.0	crash	yolo11m OOM with batch=64
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/mar26`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Tune `train.py` with an experimental idea by directly hacking the code.
3. git commit
4. Run the experiment: `uv run train.py > run.log 2>&1` (redirect everything — do NOT use tee or let output flood your context)
5. Read out the results: `grep "^map50_95:\|^peak_vram_mb:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace and attempt a fix. If you can't get things to work after more than a few attempts, give up.
7. Record the results in the tsv (NOTE: do not commit the results.tsv file, leave it untracked by git)
8. If map50_95 IMPROVED (HIGHER), you "advance" the branch, keeping the git commit
9. If map50_95 is equal or worse (LOWER), you git reset back to where you started

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that you can iterate. If you feel like you're getting stuck in some way, you can rewind but you should probably do this very very sparingly (if ever).

**Timeout**: Each experiment should take ~5 minutes total (+ overhead for model loading and evaluation). If a run exceeds 10 minutes, kill it and treat it as a failure (discard and revert).

**Crashes**: If a run crashes (OOM, or a bug, or etc.), use your judgment: If it's something dumb and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, and move on.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — try combining previous near-misses, try more radical changes, look at the VisDrone leaderboard for inspiration, experiment with custom model YAMLs. The loop runs until the human interrupts you, period.
