"""
app/preprocessor.py
-------------------
Module 2: Data Preprocessing

Handles all image preprocessing steps before an image is passed to the YOLO
detection engine.  Steps include:
  - Validation (file type, minimum size)
  - Resizing to YOLO input dimensions
  - Pixel normalisation
  - Noise reduction (optional Gaussian blur)
  - Colour space conversion utilities
  - Augmentation helpers for training data

Usage:
    from app.preprocessor import ImagePreprocessor
    prep  = ImagePreprocessor()
    array = prep.preprocess(image_path_or_pil)
"""

import logging
from pathlib import Path
from typing import Union, Tuple, Optional

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

logger = logging.getLogger(__name__)


class PreprocessingError(Exception):
    """Raised when an image cannot be preprocessed."""


class ImagePreprocessor:
    """
    Prepares raw images for inference with YOLOv8.

    Parameters
    ----------
    img_size : int
        Target square size (pixels) for the model input.
        Must be a multiple of 32.  Default: 640.
    apply_denoise : bool
        Whether to apply Gaussian noise reduction before inference.
        Can improve results on noisy field photographs.
    min_size : int
        Minimum accepted image dimension (width or height) in pixels.
        Images smaller than this are rejected.
    """

    SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}

    def __init__(
        self,
        img_size: int = 640,
        apply_denoise: bool = False,
        min_size: int = 100,
    ) -> None:
        if img_size % 32 != 0:
            raise ValueError(f"img_size must be divisible by 32, got {img_size}")
        self.img_size      = img_size
        self.apply_denoise = apply_denoise
        self.min_size      = min_size
        logger.info("ImagePreprocessor initialised (img_size=%d, denoise=%s)", img_size, apply_denoise)

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    def preprocess(self, source: Union[str, Path, Image.Image, np.ndarray]) -> np.ndarray:
        """
        Full preprocessing pipeline.  Accepts a file path, PIL Image, or NumPy
        BGR array (as returned by cv2.imread).

        Returns a uint8 NumPy array in BGR format, resized to (img_size, img_size).
        YOLO handles further normalisation internally.
        """
        img_bgr = self._load(source)
        self._validate(img_bgr)
        img_bgr = self._resize(img_bgr)

        if self.apply_denoise:
            img_bgr = self._denoise(img_bgr)

        logger.debug("Preprocessing complete. Output shape: %s", img_bgr.shape)
        return img_bgr

    def pil_to_bgr(self, pil_img: Image.Image) -> np.ndarray:
        """Convert a PIL Image (RGB) to a NumPy BGR array for OpenCV."""
        return cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

    def bgr_to_pil(self, bgr: np.ndarray) -> Image.Image:
        """Convert a NumPy BGR array back to a PIL RGB Image."""
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    def enhance_for_display(self, pil_img: Image.Image) -> Image.Image:
        """
        Light enhancement for display purposes only (not for inference).
        Slightly boosts contrast and sharpness to make disease regions more visible
        in the Streamlit UI.
        """
        img = ImageEnhance.Contrast(pil_img).enhance(1.15)
        img = ImageEnhance.Sharpness(img).enhance(1.2)
        return img

    # ──────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────

    def _load(self, source: Union[str, Path, Image.Image, np.ndarray]) -> np.ndarray:
        """Load from various source types into a BGR NumPy array."""
        if isinstance(source, np.ndarray):
            if source.ndim == 2:                       # grayscale → BGR
                return cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
            return source.copy()

        if isinstance(source, Image.Image):
            return self.pil_to_bgr(source)

        path = Path(source)
        if not path.exists():
            raise PreprocessingError(f"File not found: {path}")
        if path.suffix.lower() not in self.SUPPORTED_EXTENSIONS:
            raise PreprocessingError(
                f"Unsupported file type '{path.suffix}'. "
                f"Supported: {', '.join(self.SUPPORTED_EXTENSIONS)}"
            )

        img = cv2.imread(str(path))
        if img is None:
            raise PreprocessingError(f"OpenCV could not read the image: {path}")
        return img

    def _validate(self, img: np.ndarray) -> None:
        """Raise PreprocessingError if the image does not meet minimum quality requirements."""
        h, w = img.shape[:2]
        if h < self.min_size or w < self.min_size:
            raise PreprocessingError(
                f"Image too small ({w}×{h}px). "
                f"Minimum accepted size is {self.min_size}×{self.min_size}px."
            )

    def _resize(self, img: np.ndarray) -> np.ndarray:
        """
        Resize image to (img_size, img_size) with letterboxing to preserve aspect
        ratio.  Fills empty borders with grey (114, 114, 114) — the same default
        used by Ultralytics YOLOv8 internally.
        """
        h, w    = img.shape[:2]
        target  = self.img_size
        scale   = min(target / h, target / w)
        new_h   = int(round(h * scale))
        new_w   = int(round(w * scale))

        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Create grey canvas and paste the resized image centred
        canvas  = np.full((target, target, 3), 114, dtype=np.uint8)
        pad_top  = (target - new_h) // 2
        pad_left = (target - new_w) // 2
        canvas[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized
        return canvas

    def _denoise(self, img: np.ndarray) -> np.ndarray:
        """
        Apply fast Non-Local Means denoising (OpenCV implementation).
        Good for removing sensor noise from smartphone field photos.
        """
        return cv2.fastNlMeansDenoisingColored(img, None, h=7, hColor=7, templateWindowSize=7, searchWindowSize=21)

    # ──────────────────────────────────────────
    # Augmentation helpers (for training data prep)
    # ──────────────────────────────────────────

    @staticmethod
    def random_augment(pil_img: Image.Image) -> Image.Image:
        """
        Apply random augmentations suitable for training data expansion.
        These augmentations are applied ONLY during offline dataset preparation,
        not during inference.

        Augmentations applied:
          - Random horizontal flip
          - Random rotation (±15°)
          - Brightness / contrast jitter
          - Gaussian blur (occasional)
        """
        import random

        # Horizontal flip
        if random.random() > 0.5:
            pil_img = pil_img.transpose(Image.FLIP_LEFT_RIGHT)

        # Vertical flip
        if random.random() > 0.7:
            pil_img = pil_img.transpose(Image.FLIP_TOP_BOTTOM)

        # Rotation
        if random.random() > 0.5:
            angle   = random.uniform(-15, 15)
            pil_img = pil_img.rotate(angle, expand=False, fillcolor=(114, 114, 114))

        # Brightness
        if random.random() > 0.5:
            factor  = random.uniform(0.7, 1.3)
            pil_img = ImageEnhance.Brightness(pil_img).enhance(factor)

        # Contrast
        if random.random() > 0.5:
            factor  = random.uniform(0.8, 1.2)
            pil_img = ImageEnhance.Contrast(pil_img).enhance(factor)

        # Blur
        if random.random() > 0.8:
            pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=1))

        return pil_img
