"""
tests/test_config.py
--------------------
Sanity tests for config.py values.
"""

import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config


class TestConfig:
    def test_num_classes_matches_list(self):
        assert config.NUM_CLASSES == len(config.DISEASE_CLASSES)

    def test_img_size_divisible_by_32(self):
        assert config.TRAIN_CONFIG["img_size"] % 32 == 0

    def test_conf_thres_in_range(self):
        assert 0 < config.TRAIN_CONFIG["conf_thres"] < 1

    def test_iou_thres_in_range(self):
        assert 0 < config.TRAIN_CONFIG["iou_thres"] < 1

    def test_disease_classes_not_empty(self):
        assert len(config.DISEASE_CLASSES) > 0

    def test_treatment_keys_match_classes(self):
        for cls in config.DISEASE_CLASSES:
            assert cls in config.TREATMENT_RECOMMENDATIONS

    def test_app_config_has_required_keys(self):
        for key in ("title", "allowed_types", "default_conf", "default_iou"):
            assert key in config.APP_CONFIG
