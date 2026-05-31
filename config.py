"""
config.py
---------
Central configuration for the Mango Leaf Disease Detection project.
Edit this file to tune hyperparameters, paths, or add new disease classes.

Project:  AI-Powered Crop Health Monitoring: YOLO for Mango Leaf Disease Analysis
Author:   Shaik Althaf  (SVU, Tirupati)
Guide:    Dr. G.V. Ramesh Babu
"""

import sys
from pathlib import Path

# ──────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────
ROOT_DIR       = Path(__file__).resolve().parent
DATASET_DIR    = ROOT_DIR / "dataset"
MODEL_DIR      = ROOT_DIR / "models"
RUNS_DIR       = ROOT_DIR / "runs" / "detect"
WEIGHTS_DIR    = ROOT_DIR / "models"

# Pre-trained base weights (downloaded automatically by Ultralytics on first run)
PRETRAINED_WEIGHTS = "yolov8n.pt"          # nano – fast; swap to yolov8s/m for higher mAP
CUSTOM_WEIGHTS     = MODEL_DIR / "best.pt" # saved after training

# ──────────────────────────────────────────────
# Disease Classes
# ──────────────────────────────────────────────
# These must match the class indices in data.yaml and your annotation labels.
DISEASE_CLASSES = [
    "Anthracnose",          # 0 – caused by Colletotrichum gloeosporioides
    "Bacterial_Black_Spot", # 1 – caused by Xanthomonas campestris pv. mangiferaeindicae
    "Sooty_Mold",           # 2 – caused by various sooty-mold fungi
    "Healthy",              # 3 – no disease detected
]

# Number of classes (derived automatically – do not change manually)
NUM_CLASSES = len(DISEASE_CLASSES)

# ──────────────────────────────────────────────
# Treatment Recommendations
# ──────────────────────────────────────────────
# Shown to the user after a detection result is produced.
TREATMENT_RECOMMENDATIONS = {
    "Anthracnose": {
        "description": (
            "A fungal disease caused by Colletotrichum gloeosporioides. "
            "Appears as dark, water-soaked lesions on leaves, flowers, and fruits."
        ),
        "treatment": [
            "Apply copper-based fungicides (e.g., Copper Oxychloride 50% WP at 3 g/L).",
            "Spray Mancozeb 75% WP at 2.5 g/L fortnightly during humid periods.",
            "Remove and destroy infected plant parts to reduce inoculum.",
            "Improve air circulation by pruning dense canopy.",
            "Avoid overhead irrigation; use drip irrigation where possible.",
        ],
        "severity_note": "Can cause 20–80% yield loss if untreated.",
    },
    "Bacterial_Black_Spot": {
        "description": (
            "A bacterial disease caused by Xanthomonas campestris. "
            "Manifests as dark, angular lesions on leaves with yellow halos."
        ),
        "treatment": [
            "Apply Streptomycin sulphate + Tetracycline (200 ppm) as a foliar spray.",
            "Use Copper hydroxide (77% WP) at 3 g/L as a preventive measure.",
            "Remove severely infected leaves and branches immediately.",
            "Disinfect pruning tools with 70% ethanol between plants.",
            "Avoid wounding trees during rainy season to prevent entry points.",
        ],
        "severity_note": "Spreads rapidly in wet, warm conditions (25–30°C).",
    },
    "Sooty_Mold": {
        "description": (
            "A secondary fungal infection that grows on honeydew secreted by sucking insects "
            "(scale insects, mealybugs). Appears as a black, powdery coating on leaves."
        ),
        "treatment": [
            "Control the underlying pest infestation first (mealybugs, scale insects, aphids).",
            "Spray Imidacloprid 17.8% SL at 0.3 mL/L to control sucking pests.",
            "Wash leaves with starch solution or mild detergent water to remove the mold.",
            "Apply neem oil (3 mL/L) as an eco-friendly alternative.",
            "Prune overcrowded branches to reduce humidity and pest habitat.",
        ],
        "severity_note": "Reduces photosynthesis; indirectly reduces yield and fruit quality.",
    },
    "Healthy": {
        "description": "No disease detected. Leaf appears healthy.",
        "treatment": [
            "Maintain regular monitoring schedule (weekly during monsoon).",
            "Continue balanced fertilisation (NPK) as per soil test recommendations.",
            "Ensure adequate irrigation and drainage.",
            "Apply preventive fungicide spray before the onset of humid season.",
        ],
        "severity_note": "No immediate action required.",
    },
}

# ──────────────────────────────────────────────
# Training Hyperparameters
# ──────────────────────────────────────────────
TRAIN_CONFIG = {
    "epochs":        150,
    "batch_size":    16,
    "img_size":      640,     # pixels (must be divisible by 32)
    "lr0":           0.01,    # initial learning rate
    "lrf":           0.01,    # final OneCycleLR learning rate (lr0 * lrf)
    "momentum":      0.937,
    "weight_decay":  0.0005,
    "warmup_epochs": 3,
    "conf_thres":    0.25,    # confidence threshold for detections
    "iou_thres":     0.45,    # NMS IoU threshold
    "patience":      50,      # early stopping patience
    "device":        "",      # "" = auto-select (GPU if available, else CPU)
    "workers":       0 if sys.platform == "win32" else 4,
    "project":       str(RUNS_DIR),
    "name":          "mango_disease",
    "exist_ok":      True,
    "pretrained":    True,
    "augment":       True,
}

# ──────────────────────────────────────────────
# Inference / Prediction Settings
# ──────────────────────────────────────────────
INFERENCE_CONFIG = {
    "conf_thres":   0.25,
    "iou_thres":    0.45,
    "img_size":     640,
    "max_det":      100,      # maximum detections per image
    "device":       "",
    "line_width":   2,        # bounding box line thickness in pixels
}

# ──────────────────────────────────────────────
# Streamlit App Settings
# ──────────────────────────────────────────────
APP_CONFIG = {
    "title":            "AI-Powered Mango Leaf Disease Detection",
    "subtitle":         "YOLOv8 | SVU Tirupati – M.Sc Computer Science Project",
    "max_upload_size":  10,   # MB
    "allowed_types":    ["jpg", "jpeg", "png", "webp"],
    "default_conf":     0.25,
    "default_iou":      0.45,
}

# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
LOG_LEVEL  = "INFO"
LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
LOG_FILE   = ROOT_DIR / "app.log"
