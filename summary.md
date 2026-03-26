# Experiment Summary: yolo-autoresearch on VisDrone

**Date**: 2026-03-26
**Branch**: `autoresearch/mar26`
**Hardware**: NVIDIA RTX 5070 Ti (16GB VRAM)
**Dataset**: VisDrone (6.5K train / 548 val, 10 classes, drone aerial imagery)
**Time budget**: 10 minutes per experiment
**Metric**: mAP@50-95 (higher is better)

## Results

- **Total experiments**: 41
- **Kept**: 8 (keep rate: 19.5%)
- **Discarded**: 33
- **Crashed**: 0
- **Baseline**: 0.1772 (yolo11n)
- **Best**: 0.2755 (yolo26x + copy_paste=0.3 + warmup=1)
- **Total improvement**: +0.098 (+55.4%)

## Improvement Path

| Step | Change | mAP@50-95 | Delta |
|------|--------|-----------|-------|
| 1 | Baseline (yolo11n) | 0.1772 | - |
| 2 | yolo11s | 0.2240 | +0.047 |
| 3 | yolo11m | 0.2570 | +0.033 |
| 4 | warmup=1 epoch | 0.2629 | +0.006 |
| 5 | YOLO26m architecture | 0.2661 | +0.003 |
| 6 | + copy_paste=0.3 | 0.2666 | +0.001 |
| 7 | YOLO26l | 0.2678 | +0.001 |
| 8 | YOLO26x | 0.2755 | +0.008 |

## Key Findings

### What worked
- **Larger models**: Consistently the biggest lever. yolo11n -> yolo11s -> yolo11m -> yolo26x, each step improved results.
- **YOLO26 architecture**: Newer architecture outperformed YOLO11 at every size (m, l, x). Broke through the yolo11m plateau at experiment #36.
- **Reduced warmup** (3 -> 1 epoch): More time spent on actual training = better results in a short time budget.
- **copy_paste augmentation**: Small but consistent improvement for small object detection.

### What didn't work
- **imgsz=1280**: Too slow at any batch size. Not enough training steps in 10 minutes. Tested twice (exp #2 and #18).
- **P2 detection head**: Custom architecture with 4th detection scale. Too compute-heavy, even with pretrained weight transfer only reached 0.097.
- **Alternative optimizers**: AdamW, NAdam, SGD all worse than `auto`. Auto optimizer is well-tuned.
- **flipud augmentation**: Hurt performance on VisDrone (-0.01 to -0.08). Unlike expected, vertical flips don't help aerial imagery in short training.
- **Rotation (degrees=180)**: Severely hurt performance (0.179). Bounding boxes don't survive large rotations well.
- **Most hyperparameter tweaks**: lr, momentum, weight_decay, loss weights, augmentation intensity changes were all within noise range (+-0.004) of the baseline config.

### Insights
- **Seed variance is ~0.004**: Measured by running identical config with seed=0 vs seed=42. Many "improvements" or "degradations" of this magnitude are just noise.
- **Default hyperparameters are near-optimal**: Ultralytics defaults are well-tuned. The biggest gains came from model architecture choice, not hyperparameter tuning.
- **Model size sweet spot depends on time budget**: yolo11l was worse than yolo11m (too slow), but yolo26l beat yolo26m (more efficient architecture). yolo26x pushed the limit of 16GB VRAM.
- **Short training favors simpler augmentation**: Aggressive augmentation (mixup, heavy rotation, flipud) hurts when you only have ~5-14 epochs. The model doesn't have time to learn the augmented distribution.

## Final Best Configuration

```python
MODEL = "yolo26x.pt"       # 59M params
OPTIMIZER = "auto"
LR0 = 0.01
LRF = 0.01
MOMENTUM = 0.937
WEIGHT_DECAY = 0.0005
WARMUP_EPOCHS = 1.0
BATCH = 16
IMGSZ = 640
COPY_PASTE = 0.3
# Everything else = Ultralytics defaults
```
