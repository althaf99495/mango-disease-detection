"""
train.py
--------
Training entry point for Mango Leaf Disease Detection.

Usage:
    python train.py                             # use defaults from config.py
    python train.py --epochs 100 --batch 8     # override specific settings
    python train.py --resume                   # resume from last checkpoint

The script:
  1. Verifies the dataset structure and data.yaml
  2. Loads YOLOv8 with pre-trained COCO weights (transfer learning)
  3. Fine-tunes on the mango disease dataset
  4. Saves the best checkpoint to models/best.pt
  5. Prints a performance summary (mAP, Precision, Recall, F1)

Project:  AI-Powered Crop Health Monitoring: YOLO for Mango Leaf Disease Analysis
Author:   Shaik Althaf  (26225063026) – SVU, Tirupati
Guide:    Dr. G.V. Ramesh Babu
"""

import argparse
import logging
import shutil
import sys
from pathlib import Path

import yaml

# ── Ensure project root is in Python path ─────────────────────────────────────
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import (
    CUSTOM_WEIGHTS,
    DATASET_DIR,
    MODEL_DIR,
    PRETRAINED_WEIGHTS,
    TRAIN_CONFIG,
)

# ── Logging setup ──────────────────────────────────────────────────────────────
_log_handlers = [
    logging.StreamHandler(sys.stdout),
    logging.FileHandler(ROOT / "train.log", encoding="utf-8"),
]
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, OSError):
        pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=_log_handlers,
)
log = logging.getLogger("train")


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def prepare_data_yaml() -> Path:
    """
    Write a runtime data.yaml with an absolute dataset root so Ultralytics
    always resolves train/valid paths correctly regardless of cwd.
    """
    src = DATASET_DIR / "data.yaml"
    if not src.exists():
        log.error("data.yaml not found at %s", src)
        log.error("Please prepare your dataset.  See docs/DATASET_GUIDE.md")
        sys.exit(1)

    with open(src, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    cfg["path"] = str(DATASET_DIR.resolve())
    runtime = DATASET_DIR / ".data.runtime.yaml"
    with open(runtime, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    return runtime


def check_dataset() -> Path:
    """
    Verify that the dataset directory exists and that the expected
    subdirectories are present.  Returns the path to a runtime data.yaml.
    """
    data_yaml = prepare_data_yaml()

    for split in ("train/images", "valid/images"):
        split_dir = DATASET_DIR / split
        if not split_dir.exists() or not any(split_dir.iterdir()):
            log.warning("Directory %s is missing or empty.", split_dir)
            log.warning("Add images before training.  See docs/DATASET_GUIDE.md")

    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    n_train = sum(1 for p in (DATASET_DIR / "train" / "images").iterdir() if p.suffix.lower() in img_exts)
    n_valid = sum(1 for p in (DATASET_DIR / "valid" / "images").iterdir() if p.suffix.lower() in img_exts)
    log.info("Dataset found - Train: %d images, Valid: %d images", n_train, n_valid)
    return data_yaml


def copy_best_weights(run_dir: Path) -> None:
    """
    After training, copy the best.pt checkpoint from the Ultralytics run directory
    to models/best.pt for easy access by predict.py and app.py.
    """
    best_src = run_dir / "weights" / "best.pt"
    if best_src.exists():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_src, CUSTOM_WEIGHTS)
        log.info("Best weights saved to %s", CUSTOM_WEIGHTS)
    else:
        log.warning("best.pt not found in %s - check training output.", run_dir)


# ──────────────────────────────────────────────────────────────────────────────
# Main training function
# ──────────────────────────────────────────────────────────────────────────────

def train(args: argparse.Namespace) -> None:
    """Run the YOLOv8 training loop."""
    try:
        from ultralytics import YOLO
    except ImportError:
        log.error("Ultralytics not installed.  Run: pip install ultralytics")
        sys.exit(1)

    data_yaml = check_dataset()

    # Merge command-line overrides into the config dictionary
    cfg = dict(TRAIN_CONFIG)
    if args.epochs:    cfg["epochs"]     = args.epochs
    if args.batch:     cfg["batch_size"] = args.batch
    if args.img_size:  cfg["img_size"]   = args.img_size
    if args.device:    cfg["device"]     = args.device

    weights = CUSTOM_WEIGHTS if (args.resume and CUSTOM_WEIGHTS.exists()) else PRETRAINED_WEIGHTS
    log.info("Starting training with weights: %s", weights)
    log.info("Configuration: %s", cfg)

    # ── Load model ────────────────────────────────────────────────────────────
    model = YOLO(str(weights))

    # ── Train ─────────────────────────────────────────────────────────────────
    results = model.train(
        data        = str(data_yaml),
        epochs      = cfg["epochs"],
        batch       = cfg["batch_size"],
        imgsz       = cfg["img_size"],
        lr0         = cfg["lr0"],
        lrf         = cfg["lrf"],
        momentum    = cfg["momentum"],
        weight_decay= cfg["weight_decay"],
        warmup_epochs= cfg["warmup_epochs"],
        conf        = cfg["conf_thres"],
        iou         = cfg["iou_thres"],
        patience    = cfg["patience"],
        device      = cfg["device"],
        workers     = cfg["workers"],
        project     = cfg["project"],
        name        = cfg["name"],
        exist_ok    = cfg["exist_ok"],
        pretrained  = cfg["pretrained"],
        augment     = cfg["augment"],
        verbose     = True,
        plots       = True,
    )

    # ── Save best weights to models/ ──────────────────────────────────────────
    run_dir = Path(cfg["project"]) / cfg["name"]
    copy_best_weights(run_dir)

    # ── Validation summary ────────────────────────────────────────────────────
    log.info("-" * 60)
    log.info("Training complete!")
    log.info("Results saved to: %s", run_dir)
    log.info("Best weights:     %s", CUSTOM_WEIGHTS)

    # Print key metrics if available
    try:
        metrics = model.val(data=str(data_yaml), conf=cfg["conf_thres"], iou=cfg["iou_thres"])
        log.info("mAP@0.5:    %.4f", metrics.box.map50)
        log.info("Precision:  %.4f", metrics.box.mp)
        log.info("Recall:     %.4f", metrics.box.mr)
    except Exception as e:
        log.warning("Could not print validation metrics: %s", e)

    log.info("-" * 60)
    log.info("Next step - run the app:")
    log.info("    streamlit run app.py")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the Mango Leaf Disease Detection model (YOLOv8)"
    )
    parser.add_argument("--epochs",   type=int,   default=None, help="Number of training epochs (default: 150)")
    parser.add_argument("--batch",    type=int,   default=None, help="Batch size (default: 16)")
    parser.add_argument("--img-size", dest="img_size", type=int, default=None, help="Input image size in pixels (default: 640)")
    parser.add_argument("--device",   type=str,   default=None, help='Device: "" (auto), "cpu", "0" (GPU 0)')
    parser.add_argument("--resume",   action="store_true",      help="Resume training from models/best.pt if it exists")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
