# 🚀 Google Colab Training Guide

**Project:** AI-Powered Crop Health Monitoring — YOLOv8 Mango Leaf Disease Analysis  
**Goal:** Train your model on Google Colab's free T4 GPU in under 10 minutes instead of hours on a local CPU.

---

## Overview of the Workflow

```mermaid
graph TD
    A[Zip Project Folder locally] --> B[Upload ZIP to Google Colab]
    B --> C[Change Runtime to T4 GPU]
    C --> D[Unzip & Install Requirements]
    D --> E[Run Training on GPU]
    E --> F[Download best.pt to Local models/ folder]
```

---

## Step 1: Zip Your Local Project
Compress your entire `mango-disease-detection` folder into a `.zip` archive. 

> [!TIP]
> To save upload time and bandwidth, you can **exclude** the `.venv/` directory and any existing local runs/logs before zipping. They are not needed on Colab.

---

## Step 2: Open Google Colab and Setup GPU
1. Go to [Google Colab](https://colab.research.google.com/).
2. Click **New Notebook** (or open from GitHub / Google Drive).
3. Connect to a GPU Runtime:
   - In the top-right menu, click the dropdown next to **Connect** and select **Change runtime type** (or go to **Runtime > Change runtime type** in the top menu).
   - Under **Hardware accelerator**, select **T4 GPU** (free tier).
   - Click **Save**.

---

## Step 3: Upload the Zip File
1. In the left-hand sidebar of Colab, click the **Folder icon** 📁 to open the Files panel.
2. Click the **Upload to session storage** button (page icon with an up arrow).
3. Select your local `mango-disease-detection.zip` file and wait for the upload to complete (a loading circle will appear at the bottom left).

---

## Step 4: Run Setup and Training Code

Create code cells in your Colab notebook and run the following commands sequentially:

### Cell 1: Unzip the Project
```bash
# Unzip the uploaded project folder
!unzip -q mango-disease-detection.zip
# Navigate into the project folder
%cd mango-disease-detection
```

### Cell 2: Install Dependencies
Google Colab already has `torch` and `torchvision` pre-installed with GPU support. You only need to install `ultralytics` and any other project-specific dependencies:
```bash
!pip install -r requirements.txt
```

### Cell 3: Verify GPU Availability
Ensure that PyTorch has successfully connected to the Colab T4 GPU:
```python
import torch
print("GPU Available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU Device Name:", torch.cuda.get_device_name(0))
else:
    print("Warning: GPU not active. Go to Runtime -> Change runtime type -> T4 GPU")
```

### Cell 4: Start GPU-Accelerated Training
Now run the training script! Since we are on a powerful T4 GPU, we can train the model extremely quickly.
```bash
!python train.py --epochs 150 --batch 16 --device 0
```
*   `--device 0` tells YOLO to run on the primary GPU (`cuda:0`).
*   Training 150 epochs on 240 images will typically complete in **under 10 minutes**!

---

## Step 5: Save and Download Your Model Weights

Once training completes, the fine-tuned model weights will be copied to `models/best.pt`. Download this file back to your local machine so you can run the streamlit web app or use the prediction CLI.

### Cell 5: Download Weights
Run this cell in Colab to prompt a direct browser download of `best.pt`:
```python
from google.colab import files
files.download('models/best.pt')
```

Place the downloaded `best.pt` file into your local project's `models/` directory:
```
mango-disease-detection/
└── models/
    └── best.pt  <-- Place the downloaded file here
```

Now you are ready to run your Streamlit app locally!
```bash
streamlit run app.py
```
