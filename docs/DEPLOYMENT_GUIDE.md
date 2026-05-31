# Deployment Guide

**Project:** AI-Powered Crop Health Monitoring: YOLO for Mango Leaf Disease Analysis

---

## Local Deployment (Streamlit)

The simplest deployment option – runs on your own machine.

```bash
# After training is complete:
streamlit run app.py
```

The app opens at `http://localhost:8501` by default.

---

## Streamlit Community Cloud (Free Hosting)

Host the app publicly for free at [share.streamlit.io](https://share.streamlit.io).

1. Push the repository to GitHub (exclude large `.pt` files with `.gitignore`).
2. Store your trained `best.pt` in a cloud storage bucket (e.g. Google Drive, Hugging Face Hub).
3. Add a `@st.cache_resource` model loader that downloads weights at startup.
4. Connect your GitHub repo to Streamlit Community Cloud.
5. Set any required secrets in the Streamlit dashboard.

### Storing weights on Hugging Face Hub

```python
# In app.py, replace the weight load with:
from huggingface_hub import hf_hub_download

weights_path = hf_hub_download(
    repo_id="your-username/mango-disease-yolov8",
    filename="best.pt",
    local_dir="models/"
)
```

Upload your weights:
```bash
pip install huggingface_hub
huggingface-cli login
huggingface-cli upload your-username/mango-disease-yolov8 models/best.pt best.pt
```

---

## Docker Deployment

Build a self-contained Docker image.

**Dockerfile** (create in project root):

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies for OpenCV
RUN apt-get update && apt-get install -y \
    libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "app.py", \
            "--server.port=8501", "--server.address=0.0.0.0"]
```

Build and run:

```bash
docker build -t mango-disease-detection .
docker run -p 8501:8501 mango-disease-detection
```

---

## Edge Deployment (Raspberry Pi / Jetson Nano)

For on-field use without internet access.

### Export model to ONNX

```bash
python -c "
from ultralytics import YOLO
model = YOLO('models/best.pt')
model.export(format='onnx', imgsz=640)
"
```

### Export to TFLite (for Android / Raspberry Pi)

```bash
python -c "
from ultralytics import YOLO
model = YOLO('models/best.pt')
model.export(format='tflite', imgsz=640, int8=True)
"
```

### Running on Raspberry Pi

```bash
pip install onnxruntime-rpi     # or onnxruntime for standard ARM
pip install streamlit opencv-python-headless pillow
streamlit run app.py --server.headless=true
```

Access the app at `http://<raspberry-pi-ip>:8501` from any device on the same network.

---

## Performance Benchmarks (from project report, Chapter 9.4)

| Hardware | Inference Speed |
|---|---|
| NVIDIA GTX 1650 (GPU) | ~45 FPS |
| Intel Core i5 (CPU) | ~8 FPS |
| Raspberry Pi 4 (ONNX) | ~2–4 FPS |

---

## Environment Variables

Set these in a `.env` file or your deployment platform's secrets manager:

```bash
# Optional – only needed for advanced configurations
YOLO_WEIGHTS=models/best.pt      # override default weights path
STREAMLIT_PORT=8501
LOG_LEVEL=INFO
```
