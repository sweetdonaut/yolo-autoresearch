"""
One-time data preparation and fixed evaluation for yolo-autoresearch.
Downloads the VisDrone dataset and provides the ground truth evaluation function.

Usage:
    uv run prepare.py          # download dataset

Data is stored in datasets/ (auto-managed by Ultralytics).
"""

import os
import sys
import time

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

TIME_BUDGET = 600                # training time budget in seconds (10 minutes)
TIME_BUDGET_HOURS = 10 / 60      # Ultralytics uses hours for the time= parameter
DATASET = "VisDrone.yaml"        # Ultralytics built-in VisDrone support
EVAL_IMGSZ = 640                 # fixed image size for evaluation
SEED = 42

# ---------------------------------------------------------------------------
# Dataset download
# ---------------------------------------------------------------------------

def download_dataset():
    """
    Download the VisDrone dataset.
    Ultralytics auto-downloads and caches it on first use.
    VisDrone: ~6.5K train + ~548 val images, 10 classes, ~2GB total.
    """
    from ultralytics import YOLO

    dataset_dir = os.path.join(os.getcwd(), "datasets", "VisDrone")
    if os.path.isdir(dataset_dir):
        print(f"Dataset: VisDrone already exists at {dataset_dir}")
        return

    print("Dataset: downloading VisDrone (this may take a few minutes)...")
    t0 = time.time()
    # Running a quick val triggers the auto-download
    model = YOLO("yolo11n.pt")
    model.val(data=DATASET, imgsz=EVAL_IMGSZ, batch=1, verbose=False, plots=False)
    t1 = time.time()
    print(f"Dataset: VisDrone ready at {dataset_dir} ({t1 - t0:.1f}s)")

# ---------------------------------------------------------------------------
# Evaluation (DO NOT CHANGE — this is the fixed metric)
# ---------------------------------------------------------------------------

def evaluate_map(model_path, dataset=DATASET, imgsz=EVAL_IMGSZ):
    """
    Fixed evaluation: compute mAP on the VisDrone validation set.
    This is the ground truth metric, analogous to evaluate_bpb() in the
    original autoresearch. DO NOT MODIFY.

    Args:
        model_path: path to a .pt checkpoint (e.g. runs/autoresearch/weights/best.pt)
        dataset: dataset YAML (default: VisDrone.yaml)
        imgsz: evaluation image size (default: 640)

    Returns:
        dict with keys: map50_95, map50, precision, recall
    """
    from ultralytics import YOLO

    model = YOLO(model_path)
    results = model.val(data=dataset, imgsz=imgsz, verbose=False, plots=False)
    return {
        "map50_95": results.box.map,
        "map50": results.box.map50,
        "precision": results.box.mp,
        "recall": results.box.mr,
    }

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"Dataset: {DATASET}")
    print(f"Time budget: {TIME_BUDGET}s ({TIME_BUDGET_HOURS:.4f} hours)")
    print(f"Eval image size: {EVAL_IMGSZ}")
    print()

    download_dataset()
    print()
    print("Done! Ready to train.")
