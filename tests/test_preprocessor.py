"""
tests/test_preprocessor.py
---------------------------
Unit tests for the ImagePreprocessor class.

Run:
    pytest tests/ -v
    pytest tests/test_preprocessor.py -v --tb=short
"""

import sys
from pathlib import Path
import numpy as np
import pytest
from PIL import Image

# Ensure project root is importable
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.preprocessor import ImagePreprocessor, PreprocessingError


# ──────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────

@pytest.fixture
def preprocessor():
    """Default ImagePreprocessor with img_size=640."""
    return ImagePreprocessor(img_size=640, apply_denoise=False)


@pytest.fixture
def sample_rgb_array():
    """A 300×400 synthetic RGB NumPy array (green leaf-like)."""
    arr = np.zeros((300, 400, 3), dtype=np.uint8)
    arr[:, :, 1] = 128  # green channel
    return arr


@pytest.fixture
def sample_pil_image():
    """A 640×480 solid-green PIL Image."""
    return Image.new("RGB", (640, 480), color=(34, 139, 34))


# ──────────────────────────────────────────────
# Initialisation tests
# ──────────────────────────────────────────────

class TestInit:
    def test_valid_img_size(self):
        pp = ImagePreprocessor(img_size=640)
        assert pp.img_size == 640

    def test_invalid_img_size_raises(self):
        with pytest.raises(ValueError, match="divisible by 32"):
            ImagePreprocessor(img_size=500)

    def test_custom_min_size(self):
        pp = ImagePreprocessor(img_size=320, min_size=50)
        assert pp.min_size == 50


# ──────────────────────────────────────────────
# Load tests
# ──────────────────────────────────────────────

class TestLoad:
    def test_from_pil_image(self, preprocessor, sample_pil_image):
        result = preprocessor.preprocess(sample_pil_image)
        assert result.ndim == 3
        assert result.shape[2] == 3   # BGR channels

    def test_from_numpy_array(self, preprocessor, sample_rgb_array):
        result = preprocessor.preprocess(sample_rgb_array)
        assert result.ndim == 3

    def test_grayscale_array_converts_to_bgr(self, preprocessor):
        gray = np.ones((300, 400), dtype=np.uint8) * 128
        result = preprocessor.preprocess(gray)
        assert result.shape[2] == 3

    def test_file_not_found_raises(self, preprocessor):
        with pytest.raises(PreprocessingError, match="not found"):
            preprocessor.preprocess("/nonexistent/path/leaf.jpg")

    def test_unsupported_extension_raises(self, preprocessor, tmp_path):
        bad = tmp_path / "file.gif2"
        bad.write_bytes(b"not-an-image")
        with pytest.raises(PreprocessingError, match="Unsupported"):
            preprocessor.preprocess(bad)


# ──────────────────────────────────────────────
# Resize / output shape tests
# ──────────────────────────────────────────────

class TestResize:
    @pytest.mark.parametrize("img_size", [320, 416, 640])
    def test_output_shape_matches_img_size(self, img_size, sample_pil_image):
        pp = ImagePreprocessor(img_size=img_size)
        result = pp.preprocess(sample_pil_image)
        assert result.shape[0] == img_size
        assert result.shape[1] == img_size

    def test_letterbox_grey_fill(self, preprocessor):
        """Letterboxing should fill padded areas with (114, 114, 114)."""
        # Tall portrait image
        portrait = Image.new("RGB", (100, 400), color=(34, 139, 34))
        result   = preprocessor.preprocess(portrait)
        # Corner pixels should be near the letterbox grey value
        # (exact value may vary slightly due to image scaling)
        corner = result[0, 0]  # top-left corner
        assert int(corner[0]) == 114 or int(corner[1]) == 114 or int(corner[2]) == 114


# ──────────────────────────────────────────────
# Validation tests
# ──────────────────────────────────────────────

class TestValidation:
    def test_too_small_image_raises(self):
        pp  = ImagePreprocessor(img_size=640, min_size=100)
        tiny = Image.new("RGB", (50, 50))
        with pytest.raises(PreprocessingError, match="too small"):
            pp.preprocess(tiny)

    def test_exact_minimum_size_passes(self):
        pp    = ImagePreprocessor(img_size=640, min_size=100)
        exact = Image.new("RGB", (100, 100), color=(0, 200, 0))
        result = pp.preprocess(exact)
        assert result is not None


# ──────────────────────────────────────────────
# Conversion tests
# ──────────────────────────────────────────────

class TestConversions:
    def test_pil_to_bgr(self, preprocessor, sample_pil_image):
        bgr = preprocessor.pil_to_bgr(sample_pil_image)
        assert bgr.shape[2] == 3

    def test_bgr_to_pil(self, preprocessor, sample_rgb_array):
        pil = preprocessor.bgr_to_pil(sample_rgb_array)
        assert isinstance(pil, Image.Image)
        assert pil.mode == "RGB"

    def test_round_trip_pil_bgr_pil(self, preprocessor, sample_pil_image):
        bgr   = preprocessor.pil_to_bgr(sample_pil_image)
        back  = preprocessor.bgr_to_pil(bgr)
        arr_orig = np.array(sample_pil_image)
        arr_back = np.array(back)
        assert arr_orig.shape == arr_back.shape


# ──────────────────────────────────────────────
# Augmentation tests
# ──────────────────────────────────────────────

class TestAugmentation:
    def test_augment_returns_pil(self, sample_pil_image):
        result = ImagePreprocessor.random_augment(sample_pil_image)
        assert isinstance(result, Image.Image)

    def test_augment_preserves_size(self, sample_pil_image):
        result = ImagePreprocessor.random_augment(sample_pil_image)
        assert result.size == sample_pil_image.size

    def test_augment_multiple_calls_no_error(self, sample_pil_image):
        for _ in range(10):
            ImagePreprocessor.random_augment(sample_pil_image)
