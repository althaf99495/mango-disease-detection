# Dataset Preparation Guide

**Project:** AI-Powered Crop Health Monitoring: YOLO for Mango Leaf Disease Analysis

---

## Overview

This guide explains how to prepare and structure your mango leaf dataset for training the YOLOv8 model.

The project targets four classes:

| ID | Class Name | Disease |
|---|---|---|
| 0 | `Anthracnose` | Colletotrichum gloeosporioides |
| 1 | `Bacterial_Black_Spot` | Xanthomonas campestris pv. mangiferaeindicae |
| 2 | `Sooty_Mold` | Various sooty-mold fungi |
| 3 | `Healthy` | No disease |

---

## 1. Directory Structure

After preparation, your dataset directory must look like this:

```
dataset/
├── data.yaml           ← YOLO configuration (already provided)
├── train/
│   ├── images/         ← training images (.jpg or .png)
│   └── labels/         ← YOLO annotation .txt files
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

---

## 2. Recommended Dataset Split

Based on the project report (Section 9.1):

| Split | Proportion | Approx. Images |
|---|---|---|
| Training | 70% | ~1,960 |
| Validation | 15% | ~420 |
| Test | 15% | ~420 |

**Total recommended:** 2,800+ images collected from diverse conditions (lighting, orientation, disease severity).

---

## 3. Annotation Format (YOLO)

Each image needs a corresponding `.txt` file in the `labels/` directory with the **same filename** (different extension).

**Format:** One row per bounding box:
```
<class_id> <x_center> <y_center> <width> <height>
```

All coordinates are **normalised** to `[0.0, 1.0]` relative to image width/height.

**Example** (`leaf_001.txt`):
```
0 0.512 0.374 0.234 0.189
1 0.780 0.620 0.156 0.210
```
This means: one Anthracnose region and one Bacterial Black Spot region in `leaf_001.jpg`.

---

## 4. Annotation Tools

We recommend one of these free tools:

### Option A: Roboflow (recommended for beginners)
1. Create a free account at [roboflow.com](https://roboflow.com)
2. Create a new project → Object Detection
3. Upload your mango leaf images
4. Draw bounding boxes and assign class labels
5. Export as **YOLOv8 format**
6. Download and unzip into `dataset/`

### Option B: LabelImg (desktop, offline)
```bash
pip install labelImg
labelImg
```
- Set save format to **YOLO**
- Open image directory → draw boxes → save

### Option C: CVAT (professional, self-hosted)
- Visit [cvat.ai](https://cvat.ai) for cloud version
- Export in YOLO 1.1 format

---

## 5. Public Datasets

You can bootstrap with these publicly available resources:

| Dataset | Source | Notes |
|---|---|---|
| PlantVillage | [Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease) | Large plant disease dataset |
| Mango Leaf Disease | [Kaggle](https://www.kaggle.com/datasets/aryashah2k/mango-leaf-disease-dataset) | Mango-specific, multi-class |
| MangoNet | GitHub research repos | Includes bounding box annotations |

After downloading, re-annotate in YOLO format using the tools above if the existing format differs.

---

## 6. Data Augmentation

The project applies these augmentations during training (configured in `config.py`):

- Horizontal and vertical flipping
- Random rotation (up to ±15°)
- Brightness and contrast adjustment
- Gaussian noise addition
- Random cropping

These are applied automatically by YOLOv8 during training when `augment=True` is set. You do not need to manually augment the dataset before training.

For offline augmentation (e.g. to expand a very small dataset), use:
```python
from app.preprocessor import ImagePreprocessor
from PIL import Image

img = Image.open("leaf.jpg")
for i in range(5):
    aug = ImagePreprocessor.random_augment(img)
    aug.save(f"leaf_aug_{i}.jpg")
```

---

## 7. Verify Your Dataset

Before training, run this quick check from the project root:

```bash
python - <<'EOF'
from pathlib import Path
from config import DATASET_DIR, DISEASE_CLASSES

for split in ('train', 'valid', 'test'):
    imgs   = list((DATASET_DIR / split / 'images').glob('*.*'))
    labels = list((DATASET_DIR / split / 'labels').glob('*.txt'))
    print(f"{split:10s} → images: {len(imgs):4d}  labels: {len(labels):4d}")
EOF
```

Each split should show matching (or near-matching) image and label counts.

---

## 8. data.yaml

The provided `dataset/data.yaml` is pre-configured:

```yaml
path: dataset
train: train/images
val:   valid/images
test:  test/images
nc: 4
names:
  0: Anthracnose
  1: Bacterial_Black_Spot
  2: Sooty_Mold
  3: Healthy
```

Do **not** change the class order. The model maps class IDs to names using this file.
