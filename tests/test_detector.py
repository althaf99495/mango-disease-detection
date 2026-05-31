"""
tests/test_detector.py
----------------------
Unit and integration tests for MangoDetector and related data structures.

These tests use a base YOLOv8n model (no custom training needed) so they
can run on a fresh repository before training.

Run:
    pytest tests/test_detector.py -v
"""

import sys
from pathlib import Path
import numpy as np
import pytest
from PIL import Image
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.detector import BoundingBox, DetectionResult, MangoDetector
from config import DISEASE_CLASSES, TREATMENT_RECOMMENDATIONS


# ──────────────────────────────────────────────
# BoundingBox tests
# ──────────────────────────────────────────────

class TestBoundingBox:
    def test_dimensions(self):
        b = BoundingBox(10, 20, 110, 220, 0.85, 0, "Anthracnose")
        assert b.width  == 100
        assert b.height == 200
        assert b.area   == 20000

    def test_to_dict_keys(self):
        b = BoundingBox(0, 0, 50, 50, 0.9, 2, "Sooty_Mold")
        d = b.to_dict()
        for key in ("x1", "y1", "x2", "y2", "width", "height", "conf", "cls_id", "cls_name"):
            assert key in d

    def test_conf_rounded(self):
        b = BoundingBox(0, 0, 10, 10, 0.123456789, 0, "Anthracnose")
        assert len(str(b.to_dict()["conf"])) <= 8


# ──────────────────────────────────────────────
# DetectionResult tests
# ──────────────────────────────────────────────

class TestDetectionResult:
    def _make_result(self, boxes=None):
        dummy_img = Image.new("RGB", (640, 480), color=(0, 150, 0))
        return DetectionResult(
            image_path    = "test.jpg",
            original_img  = dummy_img,
            annotated_img = dummy_img.copy(),
            boxes         = boxes or [],
            inference_ms  = 55.0,
        )

    def test_has_disease_true(self):
        b = BoundingBox(0, 0, 10, 10, 0.9, 0, "Anthracnose")
        r = self._make_result([b])
        assert r.has_disease is True

    def test_has_disease_false_when_healthy(self):
        b = BoundingBox(0, 0, 10, 10, 0.9, 3, "Healthy")
        r = self._make_result([b])
        assert r.has_disease is False

    def test_has_disease_false_when_empty(self):
        r = self._make_result([])
        assert r.has_disease is False

    def test_disease_names_unique(self):
        boxes = [
            BoundingBox(0, 0, 10, 10, 0.9, 0, "Anthracnose"),
            BoundingBox(20, 20, 30, 30, 0.8, 0, "Anthracnose"),  # duplicate
            BoundingBox(40, 40, 50, 50, 0.7, 2, "Sooty_Mold"),
        ]
        r = self._make_result(boxes)
        assert sorted(r.disease_names) == sorted(["Anthracnose", "Sooty_Mold"])

    def test_highest_conf_box(self):
        boxes = [
            BoundingBox(0, 0, 10, 10, 0.5, 0, "Anthracnose"),
            BoundingBox(0, 0, 10, 10, 0.95, 1, "Bacterial_Black_Spot"),
        ]
        r = self._make_result(boxes)
        assert r.highest_conf_box.conf == 0.95

    def test_highest_conf_box_none_when_empty(self):
        r = self._make_result([])
        assert r.highest_conf_box is None

    def test_summary_no_detections(self):
        r = self._make_result([])
        assert "No" in r.summary()

    def test_summary_with_detections(self):
        b = BoundingBox(0, 0, 10, 10, 0.9, 0, "Anthracnose")
        r = self._make_result([b])
        assert "Anthracnose" in r.summary()

    def test_to_dict_structure(self):
        b = BoundingBox(0, 0, 10, 10, 0.9, 0, "Anthracnose")
        r = self._make_result([b])
        d = r.to_dict()
        assert "detections" in d
        assert "inference_ms" in d
        assert len(d["detections"]) == 1

    def test_get_treatment_known_disease(self):
        r = self._make_result()
        rec = r.get_treatment("Anthracnose")
        assert "treatment" in rec
        assert len(rec["treatment"]) > 0

    def test_get_treatment_unknown_returns_empty(self):
        r = self._make_result()
        rec = r.get_treatment("UnknownDisease")
        assert rec == {}


# ──────────────────────────────────────────────
# MangoDetector – class resolution tests
# ──────────────────────────────────────────────

class TestClassResolution:
    """Test the _resolve_class_name method in isolation."""

    def _make_detector(self):
        """Create a detector with a mocked YOLO model (no file I/O)."""
        mock_model = MagicMock()
        mock_model.names = {0: "Anthracnose", 1: "Bacterial_Black_Spot", 2: "Sooty_Mold", 3: "Healthy"}
        det = MangoDetector.__new__(MangoDetector)
        det._model = mock_model
        return det

    def test_exact_match(self):
        det = self._make_detector()
        assert det._resolve_class_name("Anthracnose", 0) == "Anthracnose"

    def test_case_insensitive_match(self):
        det = self._make_detector()
        assert det._resolve_class_name("anthracnose", 0) == "Anthracnose"

    def test_partial_keyword_bacterial(self):
        det = self._make_detector()
        result = det._resolve_class_name("some_bacterial_infection", 1)
        assert result == "Bacterial_Black_Spot"

    def test_partial_keyword_sooty(self):
        det = self._make_detector()
        result = det._resolve_class_name("sooty_leaf_mold", 2)
        assert result == "Sooty_Mold"

    def test_index_fallback(self):
        det = self._make_detector()
        result = det._resolve_class_name("unknown_disease", 2)
        assert result == "Sooty_Mold"  # falls back to DISEASE_CLASSES[2]

    def test_completely_unknown(self):
        det = self._make_detector()
        result = det._resolve_class_name("xyz_unknown", 99)
        assert result == "xyz_unknown"  # returns as-is


# ──────────────────────────────────────────────
# Treatment recommendation coverage test
# ──────────────────────────────────────────────

class TestTreatmentRecommendations:
    def test_all_classes_have_recommendations(self):
        for cls in DISEASE_CLASSES:
            assert cls in TREATMENT_RECOMMENDATIONS, f"Missing treatment for {cls}"
            rec = TREATMENT_RECOMMENDATIONS[cls]
            assert "description" in rec
            assert "treatment" in rec
            assert len(rec["treatment"]) > 0

    def test_healthy_class_has_maintenance_advice(self):
        rec = TREATMENT_RECOMMENDATIONS["Healthy"]
        assert len(rec["treatment"]) > 0
