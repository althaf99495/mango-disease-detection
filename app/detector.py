"""
app/detector.py
---------------
Module 3 & 4: YOLO-Based Detection + Disease Detection

Core inference engine.  Loads a trained YOLOv8 model and runs predictions
on single images or batches.  Returns structured DetectionResult objects
that carry bounding boxes, class names, confidence scores, and treatment
recommendations.

Usage:
    from app.detector import MangoDetector
    detector = MangoDetector("models/best.pt")
    result   = detector.predict_file("leaf.jpg")
    print(result.summary())
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image

from config import (
    CUSTOM_WEIGHTS,
    DISEASE_CLASSES,
    INFERENCE_CONFIG,
    TREATMENT_RECOMMENDATIONS,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────

@dataclass
class BoundingBox:
    """
    A single detected disease region.

    Attributes
    ----------
    x1, y1 : top-left pixel coordinates (absolute, in original image space)
    x2, y2 : bottom-right pixel coordinates
    conf   : confidence score in [0, 1]
    cls_id : integer class index
    cls_name : human-readable disease name
    """
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float
    cls_id: int
    cls_name: str

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return self.width * self.height

    def to_dict(self) -> dict:
        return {
            "x1":       self.x1,
            "y1":       self.y1,
            "x2":       self.x2,
            "y2":       self.y2,
            "width":    self.width,
            "height":   self.height,
            "conf":     round(self.conf, 4),
            "cls_id":   self.cls_id,
            "cls_name": self.cls_name,
        }


@dataclass
class DetectionResult:
    """
    Aggregated output for a single image inference call.

    Attributes
    ----------
    image_path   : source file path (empty string if processed from memory)
    original_img : the original PIL Image (before any annotation)
    annotated_img: PIL Image with bounding boxes and labels drawn on it
    boxes        : list of BoundingBox objects
    inference_ms : wall-clock inference time in milliseconds
    """
    image_path:    str
    original_img:  Image.Image
    annotated_img: Image.Image
    boxes:         List[BoundingBox] = field(default_factory=list)
    inference_ms:  float = 0.0

    # ── Convenience accessors ──────────────────

    @property
    def has_disease(self) -> bool:
        """True if any non-healthy detection was found."""
        return any(b.cls_name != "Healthy" for b in self.boxes)

    @property
    def disease_names(self) -> List[str]:
        """Unique disease class names present in this result."""
        return list({b.cls_name for b in self.boxes})

    @property
    def highest_conf_box(self) -> Optional[BoundingBox]:
        """Return the detection with the highest confidence score, or None."""
        return max(self.boxes, key=lambda b: b.conf) if self.boxes else None

    def get_treatment(self, cls_name: str) -> dict:
        """Return the treatment recommendation dict for a given disease class."""
        return TREATMENT_RECOMMENDATIONS.get(cls_name, {})

    def summary(self) -> str:
        """Human-readable one-line summary of the result."""
        if not self.boxes:
            return "No detections found."
        counts = {}
        for b in self.boxes:
            counts[b.cls_name] = counts.get(b.cls_name, 0) + 1
        parts = [f"{v}× {k}" for k, v in counts.items()]
        return f"Detected: {', '.join(parts)}  |  Inference: {self.inference_ms:.1f} ms"

    def to_dict(self) -> dict:
        return {
            "image_path":  self.image_path,
            "detections":  [b.to_dict() for b in self.boxes],
            "inference_ms": self.inference_ms,
            "has_disease": self.has_disease,
            "disease_names": self.disease_names,
        }


# ──────────────────────────────────────────────
# Colour palette for bounding boxes
# ──────────────────────────────────────────────
# BGR tuples, one per class in DISEASE_CLASSES order
BOX_COLOURS = [
    (0,   80,  255),   # Anthracnose        – deep orange
    (0,   0,   220),   # Bacterial_Black_Spot – red
    (50,  50,  50),    # Sooty_Mold          – dark grey
    (0,   200, 60),    # Healthy             – green
]


# ──────────────────────────────────────────────
# Detector
# ──────────────────────────────────────────────

class MangoDetector:
    """
    Wraps a trained YOLOv8 model for mango leaf disease detection.

    Parameters
    ----------
    weights : str or Path
        Path to a trained .pt file.  Falls back to CUSTOM_WEIGHTS from config.py.
    conf_thres : float
        Minimum confidence to include a detection.
    iou_thres  : float
        NMS IoU threshold.
    device     : str
        PyTorch device string ("cpu", "0", "cuda:0", etc.).  "" = auto.
    """

    def __init__(
        self,
        weights:    Union[str, Path, None] = None,
        conf_thres: float = INFERENCE_CONFIG["conf_thres"],
        iou_thres:  float = INFERENCE_CONFIG["iou_thres"],
        device:     str   = INFERENCE_CONFIG["device"],
    ) -> None:
        self.conf_thres = conf_thres
        self.iou_thres  = iou_thres
        self.device     = device
        self._model     = None

        self.weights = Path(weights) if weights else CUSTOM_WEIGHTS
        self._load_model()

    # ── Model loading ──────────────────────────

    def _load_model(self) -> None:
        """Load (or reload) the YOLOv8 model from disk."""
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Ultralytics is not installed.  Run: pip install ultralytics"
            ) from exc

        if not self.weights.exists():
            logger.warning(
                "Weights file not found at %s.  "
                "Loading base YOLOv8n weights for demonstration. "
                "Train the model first with: python train.py",
                self.weights,
            )
            # Fall back to a base COCO model for UI demonstration
            self._model = YOLO("yolov8n.pt")
        else:
            logger.info("Loading weights from %s", self.weights)
            self._model = YOLO(str(self.weights))

        logger.info("Model loaded.  Classes: %s", self._model.names)

    # ── Public predict methods ─────────────────

    def predict_file(self, image_path: Union[str, Path]) -> DetectionResult:
        """Run inference on an image file."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        pil_img = Image.open(path).convert("RGB")
        return self._run_inference(pil_img, str(path))

    def predict_pil(self, pil_img: Image.Image) -> DetectionResult:
        """Run inference on an in-memory PIL Image."""
        return self._run_inference(pil_img, "")

    def predict_array(self, bgr_array: np.ndarray) -> DetectionResult:
        """Run inference on a NumPy BGR array (e.g. from cv2.imread)."""
        rgb     = cv2.cvtColor(bgr_array, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        return self._run_inference(pil_img, "")

    # ── Internal inference logic ───────────────

    def _run_inference(self, pil_img: Image.Image, source_path: str) -> DetectionResult:
        """
        Core inference method shared by all public predict_* calls.

        Steps:
          1. Run YOLOv8 forward pass
          2. Parse bounding box results
          3. Draw annotated image
          4. Package into DetectionResult
        """
        t0 = time.perf_counter()

        results = self._model.predict(
            source    = pil_img,
            conf      = self.conf_thres,
            iou       = self.iou_thres,
            imgsz     = INFERENCE_CONFIG["img_size"],
            max_det   = INFERENCE_CONFIG["max_det"],
            device    = self.device,
            verbose   = False,
        )

        inference_ms = (time.perf_counter() - t0) * 1000

        boxes        = self._parse_boxes(results, pil_img.size)
        annotated    = self._draw_boxes(pil_img.copy(), boxes)

        result = DetectionResult(
            image_path    = source_path,
            original_img  = pil_img,
            annotated_img = annotated,
            boxes         = boxes,
            inference_ms  = inference_ms,
        )

        logger.info("Inference done | %s", result.summary())
        return result

    def _parse_boxes(self, yolo_results, img_size: Tuple[int, int]) -> List[BoundingBox]:
        """
        Convert raw YOLOv8 result tensors into a list of BoundingBox objects.
        Handles the case where the model's class names differ from our project classes.
        """
        boxes = []
        w, h  = img_size  # PIL image size = (width, height)

        for result in yolo_results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                # xyxy are normalised [0,1] in some builds – check and convert
                xyxy = box.xyxy[0].cpu().numpy().astype(float)

                # If values ≤ 1.0 they are normalised; scale up
                if xyxy.max() <= 1.0:
                    xyxy[0] *= w;  xyxy[2] *= w
                    xyxy[1] *= h;  xyxy[3] *= h

                x1, y1, x2, y2 = (
                    int(max(0, xyxy[0])),
                    int(max(0, xyxy[1])),
                    int(min(w, xyxy[2])),
                    int(min(h, xyxy[3])),
                )

                conf    = float(box.conf[0].cpu())
                cls_id  = int(box.cls[0].cpu())

                # Map model class id to our project class name
                model_name = self._model.names.get(cls_id, str(cls_id))
                cls_name   = self._resolve_class_name(model_name, cls_id)

                boxes.append(BoundingBox(x1, y1, x2, y2, conf, cls_id, cls_name))

        return boxes

    def _resolve_class_name(self, model_name: str, cls_id: int) -> str:
        """
        Map a model-reported class name to one of our project disease classes.
        Handles partial matches so the system works with various training label sets.
        """
        model_name_lower = model_name.lower().replace(" ", "_")

        # Direct match with project classes
        for dc in DISEASE_CLASSES:
            if dc.lower() == model_name_lower:
                return dc

        # Partial keyword match
        keyword_map = {
            "anthracnose":   "Anthracnose",
            "bacterial":     "Bacterial_Black_Spot",
            "black_spot":    "Bacterial_Black_Spot",
            "sooty":         "Sooty_Mold",
            "mold":          "Sooty_Mold",
            "healthy":       "Healthy",
        }
        for keyword, resolved in keyword_map.items():
            if keyword in model_name_lower:
                return resolved

        # Fall back to index-based lookup
        if 0 <= cls_id < len(DISEASE_CLASSES):
            return DISEASE_CLASSES[cls_id]

        return model_name  # unknown class – return as-is

    def _draw_boxes(self, pil_img: Image.Image, boxes: List[BoundingBox]) -> Image.Image:
        """
        Draw bounding boxes with class labels and confidence scores on the image.

        Uses OpenCV for drawing (fast) then converts back to PIL for compatibility
        with the Streamlit display layer.
        """
        if not boxes:
            return pil_img

        # Convert PIL → BGR NumPy for OpenCV drawing
        bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        lw  = INFERENCE_CONFIG["line_width"]

        for box in boxes:
            colour = self._get_colour(box.cls_name)

            # Draw rectangle
            cv2.rectangle(bgr, (box.x1, box.y1), (box.x2, box.y2), colour, lw)

            # Prepare label text
            label   = f"{box.cls_name.replace('_', ' ')} {box.conf:.0%}"
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)

            # Draw filled label background
            label_y = max(box.y1 - 4, th + 4)
            cv2.rectangle(
                bgr,
                (box.x1, label_y - th - baseline - 4),
                (box.x1 + tw + 4, label_y),
                colour, -1,
            )

            # Draw label text in white
            cv2.putText(
                bgr, label,
                (box.x1 + 2, label_y - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA,
            )

        # Convert BGR → PIL RGB
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    def _get_colour(self, cls_name: str) -> Tuple[int, int, int]:
        """Return BGR colour tuple for a disease class name."""
        try:
            idx = DISEASE_CLASSES.index(cls_name)
            return BOX_COLOURS[idx]
        except ValueError:
            return (128, 128, 128)  # grey for unknown classes
