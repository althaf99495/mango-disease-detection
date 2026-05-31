"""
predict.py
----------
Command-line inference script for Mango Leaf Disease Detection.

Usage:
    # Single image
    python predict.py --source path/to/leaf.jpg

    # All images in a folder
    python predict.py --source dataset/test/images/

    # Adjust confidence threshold
    python predict.py --source leaf.jpg --conf 0.4

    # Save annotated images to a custom folder
    python predict.py --source leaf.jpg --save-dir output/

    # Use a specific weights file
    python predict.py --source leaf.jpg --weights models/best.pt

    # Show results in a window (requires a display)
    python predict.py --source leaf.jpg --show

Output for each image:
  - Console: detection summary, class, confidence, bounding box coordinates
  - Saved file: annotated image with bounding boxes (if --save or --save-dir used)
  - JSON: structured detection output (if --json flag set)
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# ── Project root on path ───────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import CUSTOM_WEIGHTS, INFERENCE_CONFIG
from app.detector import MangoDetector, DetectionResult

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("predict")

# Supported image extensions
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def collect_images(source: Path) -> list[Path]:
    """Return a sorted list of image paths from a file or directory."""
    if source.is_file():
        return [source]
    if source.is_dir():
        imgs = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not imgs:
            log.error("No images found in %s", source)
            sys.exit(1)
        return imgs
    log.error("Source not found: %s", source)
    sys.exit(1)


def print_result(result: DetectionResult, show_treatments: bool = False) -> None:
    """Pretty-print detection results to the console."""
    print()
    print("-" * 60)
    print(f"  Image : {result.image_path or '(in-memory)'}")
    print(f"  Time  : {result.inference_ms:.1f} ms")
    print(f"  Found : {len(result.boxes)} detection(s)")
    print()

    if not result.boxes:
        print("  No disease regions detected above the confidence threshold.")
    else:
        for i, box in enumerate(result.boxes, 1):
            print(f"  [{i}] {box.cls_name.replace('_', ' ')}")
            print(f"       Confidence : {box.conf:.1%}")
            print(f"       BBox       : ({box.x1}, {box.y1}) -> ({box.x2}, {box.y2})  [{box.width}x{box.height}px]")

        if show_treatments:
            print()
            print("  -- Treatment Recommendations --")
            seen = set()
            for box in result.boxes:
                if box.cls_name in seen:
                    continue
                seen.add(box.cls_name)
                rec = result.get_treatment(box.cls_name)
                if rec:
                    print(f"\n  {box.cls_name.replace('_', ' ')}")
                    print(f"  {rec.get('description', '')}")
                    for step in rec.get("treatment", []):
                        print(f"    • {step}")
                    note = rec.get("severity_note", "")
                    if note:
                        print(f"  !  {note}")

    print("-" * 60)


def save_annotated(result: DetectionResult, save_dir: Path, source_name: str) -> None:
    """Save the annotated image to disk."""
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / f"pred_{source_name}"
    result.annotated_img.save(str(out_path))
    log.info("Annotated image saved -> %s", out_path)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def run(args: argparse.Namespace) -> None:
    source   = Path(args.source)
    images   = collect_images(source)
    save_dir = Path(args.save_dir) if args.save_dir else None

    log.info("Loading model from %s", args.weights or CUSTOM_WEIGHTS)
    detector = MangoDetector(
        weights    = args.weights or CUSTOM_WEIGHTS,
        conf_thres = args.conf,
        iou_thres  = args.iou,
    )

    all_results = []

    for img_path in images:
        try:
            result = detector.predict_file(img_path)
        except Exception as e:
            log.error("Failed on %s: %s", img_path.name, e)
            continue

        print_result(result, show_treatments=args.treatments)

        # Optionally display in a window
        if args.show:
            try:
                import cv2
                import numpy as np
                disp = cv2.cvtColor(np.array(result.annotated_img), cv2.COLOR_RGB2BGR)
                cv2.imshow(img_path.name, disp)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            except Exception:
                log.warning("Could not open display window.")

        # Save annotated image
        if args.save or save_dir:
            save_annotated(result, save_dir or ROOT / "output", img_path.name)

        # Collect JSON data
        if args.json:
            all_results.append(result.to_dict())

    # Dump JSON output
    if args.json:
        json_path = (save_dir or ROOT / "output") / "results.json"
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(all_results, f, indent=2)
        log.info("JSON results saved -> %s", json_path)

    log.info("Done.  Processed %d image(s).", len(images))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mango Leaf Disease Detection – Inference")
    p.add_argument("--source",     required=True,                          help="Image file or folder")
    p.add_argument("--weights",    default=None,                           help="Path to .pt weights (default: models/best.pt)")
    p.add_argument("--conf",       type=float, default=INFERENCE_CONFIG["conf_thres"], help="Confidence threshold")
    p.add_argument("--iou",        type=float, default=INFERENCE_CONFIG["iou_thres"],  help="NMS IoU threshold")
    p.add_argument("--save",       action="store_true",                    help="Save annotated images to output/")
    p.add_argument("--save-dir",   dest="save_dir", default=None,          help="Custom output directory")
    p.add_argument("--show",       action="store_true",                    help="Display result in an OpenCV window")
    p.add_argument("--json",       action="store_true",                    help="Also save results as JSON")
    p.add_argument("--treatments", action="store_true",                    help="Print treatment recommendations")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
