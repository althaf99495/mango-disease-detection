# Mango Leaf Disease Dataset

**Project:** AI-Powered Crop Health Monitoring — YOLOv8 Mango Leaf Disease Analysis  
**Author:** Shaik Althaf | SVU Tirupati M.Sc CS 2024–2026

---

## Contents

| Split | Images | Labels | Per class |
|-------|--------|--------|-----------|
| train | 160    | 160    | 40        |
| valid | 40     | 40     | 10        |
| test  | 40     | 40     | 10        |
| **Total** | **240** | **240** | — |

---

## Classes

| ID | Class Name | Disease / Status |
|----|------------|-----------------|
| 0  | Anthracnose | Dark necrotic lesions — *Colletotrichum gloeosporioides* |
| 1  | Bacterial_Black_Spot | Angular dark spots with yellow halos — *Xanthomonas campestris* |
| 2  | Sooty_Mold | Black powdery coating (secondary fungal infection) |
| 3  | Healthy | No disease — uniform green, glossy leaf |

---

## Label Format (YOLO)

Each `.txt` label file has one row per bounding box:

```
<class_id> <x_center> <y_center> <width> <height>
```

All values normalised to [0, 1] relative to image width/height (640×640 px).

**Example** (`Anthracnose_train_001.txt`):
```
0 0.525871 0.485127 0.076563 0.071875
0 0.502707 0.468569 0.070312 0.081250
```
Each row = one disease lesion bounding box.

---

## File Naming Convention

```
{ClassName}_{split}_{index:03d}.jpg / .txt
```

Examples:
- `Anthracnose_train_001.jpg` + `Anthracnose_train_001.txt`
- `Healthy_valid_007.jpg`    + `Healthy_valid_007.txt`

---

## Usage

Place this dataset folder inside `mango-disease-detection/` so the path is:

```
mango-disease-detection/
└── dataset/
    ├── data.yaml
    ├── train/{images,labels}/
    ├── valid/{images,labels}/
    └── test/{images,labels}/
```

Then train:
```bash
python train.py
```

Verify counts before training:
```bash
python - <<'PYEOF'
from pathlib import Path
from config import DATASET_DIR
for split in ('train', 'valid', 'test'):
    imgs   = list((DATASET_DIR / split / 'images').glob('*.*'))
    labels = list((DATASET_DIR / split / 'labels').glob('*.txt'))
    print(f"{split:10s} → images: {len(imgs):4d}  labels: {len(labels):4d}")
PYEOF
```
