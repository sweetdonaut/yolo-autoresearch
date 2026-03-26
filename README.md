# yolo-autoresearch

Autonomous object detection research with YOLOv11 on VisDrone, inspired by [karpathy/autoresearch](https://github.com/karpathy/autoresearch).

The idea: give an AI agent a YOLO training setup targeting drone/aerial small object detection, and let it experiment autonomously. It modifies hyperparameters, tries different model configs, trains for 5 minutes, checks if the result improved, keeps or discards, and repeats.

## How it works

Three files that matter:

- **`prepare.py`** — fixed constants, dataset download, evaluation function. Not modified.
- **`train.py`** — the single file the agent edits. Model selection, hyperparameters, optimizer, augmentation, loss weights. **This file is edited and iterated on by the agent**.
- **`program.md`** — instructions for the agent. **This file is edited and iterated on by the human**.

Training runs for a **fixed 5-minute time budget**. The metric is **mAP@50-95** on VisDrone validation — higher is better.

## Quick start

**Requirements:** A single NVIDIA GPU (tested on RTX 4090), Python 3.10+, [uv](https://docs.astral.sh/uv/).

```bash
# 1. Install uv (if you don't already have it)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Install dependencies
uv sync

# 3. Download VisDrone dataset (~2GB, one-time)
uv run prepare.py

# 4. Run a single training experiment (~5 min)
uv run train.py
```

## Running the agent

Spin up Claude Code or your preferred AI coding agent in this repo, then prompt:

```
Hi have a look at program.md and let's kick off a new experiment!
```

## Project structure

```
prepare.py      — constants, dataset download, evaluation (do not modify)
train.py        — model config, hyperparameters, training (agent modifies this)
program.md      — agent instructions
pyproject.toml  — dependencies
```

## Dataset

**VisDrone** — drone/aerial imagery with 10 object classes (pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor). ~6.5K training images, ~548 validation images. Small objects make this significantly more challenging than standard COCO benchmarks.

## License

MIT
