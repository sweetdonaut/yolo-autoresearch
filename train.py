"""
YOLO Autoresearch training script. Single-GPU, single-file.
VisDrone small object detection with YOLOv11.
Usage: uv run train.py
"""

import os
import sys
import time

import torch
from ultralytics import YOLO

from prepare import TIME_BUDGET_HOURS, DATASET, EVAL_IMGSZ, SEED

# ---------------------------------------------------------------------------
# Hyperparameters (edit these directly, no CLI flags needed)
# ---------------------------------------------------------------------------

# Model selection
MODEL = "yolo11s.pt"            # yolo11n/s/m.pt or path to custom .yaml

# Optimizer
OPTIMIZER = "auto"              # SGD, Adam, AdamW, NAdam, RAdam, RMSProp, auto
LR0 = 0.01                     # initial learning rate
LRF = 0.01                     # final LR as fraction of lr0
MOMENTUM = 0.937                # SGD momentum / Adam beta1
WEIGHT_DECAY = 0.0005           # L2 regularization
WARMUP_EPOCHS = 3.0             # LR warmup epochs
WARMUP_MOMENTUM = 0.8           # warmup initial momentum
WARMUP_BIAS_LR = 0.1            # warmup bias LR
COS_LR = False                  # cosine LR scheduler

# Training
BATCH = 16                      # batch size (-1 = auto 60% GPU)
IMGSZ = 640                     # image size (critical for small objects)
FREEZE = None                   # freeze first N layers (None = no freeze)
AMP = True                      # automatic mixed precision
CLOSE_MOSAIC = 10               # disable mosaic in last N epochs
PATIENCE = 50                   # early stopping patience

# Loss weights
BOX = 7.5                       # bounding box loss weight
CLS = 0.5                       # classification loss weight
DFL = 1.5                       # distribution focal loss weight

# Augmentation
MOSAIC = 1.0                    # mosaic probability (0-1)
MIXUP = 0.0                     # mixup probability (0-1)
COPY_PASTE = 0.0                # copy-paste probability (0-1)
HSV_H = 0.015                   # hue augmentation
HSV_S = 0.7                     # saturation augmentation
HSV_V = 0.4                     # brightness augmentation
DEGREES = 0.0                   # rotation degrees
TRANSLATE = 0.1                 # translation fraction
SCALE = 0.5                     # scale augmentation
SHEAR = 0.0                     # shear degrees
PERSPECTIVE = 0.0               # perspective augmentation
FLIPLR = 0.5                    # flip left-right probability
FLIPUD = 0.0                    # flip up-down probability
ERASING = 0.4                   # random erasing probability

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

t_start = time.time()
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)

model = YOLO(MODEL)
num_params = sum(p.numel() for p in model.model.parameters())
print(f"Model: {MODEL}")
print(f"Parameters: {num_params / 1e6:.1f}M")
print(f"Time budget: {TIME_BUDGET_HOURS * 60:.0f} min")

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

results = model.train(
    data=DATASET,
    time=TIME_BUDGET_HOURS,
    imgsz=IMGSZ,
    batch=BATCH,
    optimizer=OPTIMIZER,
    lr0=LR0,
    lrf=LRF,
    momentum=MOMENTUM,
    weight_decay=WEIGHT_DECAY,
    warmup_epochs=WARMUP_EPOCHS,
    warmup_momentum=WARMUP_MOMENTUM,
    warmup_bias_lr=WARMUP_BIAS_LR,
    cos_lr=COS_LR,
    box=BOX,
    cls=CLS,
    dfl=DFL,
    mosaic=MOSAIC,
    mixup=MIXUP,
    copy_paste=COPY_PASTE,
    hsv_h=HSV_H,
    hsv_s=HSV_S,
    hsv_v=HSV_V,
    degrees=DEGREES,
    translate=TRANSLATE,
    scale=SCALE,
    shear=SHEAR,
    perspective=PERSPECTIVE,
    fliplr=FLIPLR,
    flipud=FLIPUD,
    erasing=ERASING,
    freeze=FREEZE,
    amp=AMP,
    close_mosaic=CLOSE_MOSAIC,
    patience=PATIENCE,
    seed=SEED,
    deterministic=True,
    project="runs",
    name="autoresearch",
    exist_ok=True,
    save=True,
    plots=False,
    verbose=True,
    val=True,
    device=0,
)

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

t_end = time.time()
training_seconds = t_end - t_start

# Load best checkpoint and evaluate
best_path = os.path.join(str(results.save_dir), "weights", "best.pt")
last_path = os.path.join(str(results.save_dir), "weights", "last.pt")

checkpoint = best_path if os.path.exists(best_path) else last_path
if not os.path.exists(checkpoint):
    print("FAIL")
    sys.exit(1)

eval_model = YOLO(checkpoint)
val = eval_model.val(data=DATASET, imgsz=EVAL_IMGSZ, verbose=False, plots=False)

map50_95 = val.box.map
map50 = val.box.map50
precision = val.box.mp
recall = val.box.mr

# Fast fail: no meaningful results
if map50_95 is None or map50_95 == 0.0:
    print("FAIL")
    sys.exit(1)

peak_vram_mb = torch.cuda.max_memory_allocated() / 1024 / 1024

print("---")
print(f"map50_95:         {map50_95:.6f}")
print(f"map50:            {map50:.6f}")
print(f"precision:        {precision:.6f}")
print(f"recall:           {recall:.6f}")
print(f"training_seconds: {training_seconds:.1f}")
print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
print(f"num_params_M:     {num_params / 1e6:.1f}")
print(f"model:            {MODEL}")
print(f"imgsz:            {IMGSZ}")
print(f"batch:            {BATCH}")
