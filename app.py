"""
app.py
------
Streamlit web application for Mango Leaf Disease Detection.

Run:
    streamlit run app.py

Features:
  - Upload an image of a mango leaf
  - Adjust confidence and IoU thresholds via sliders
  - View the original and annotated side by side
  - Read per-detection details (class, confidence, bounding box)
  - Read treatment recommendations for each detected disease
  - Download the annotated image

Project:  AI-Powered Crop Health Monitoring: YOLO for Mango Leaf Disease Analysis
Author:   Shaik Althaf  (26225063026) – SVU, Tirupati
Guide:    Dr. G.V. Ramesh Babu
"""

import io
import logging
import sys
from pathlib import Path

import streamlit as st
from PIL import Image

# ── Project root ───────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import APP_CONFIG, CUSTOM_WEIGHTS, DISEASE_CLASSES, TREATMENT_RECOMMENDATIONS
from app.detector import MangoDetector

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("app")


# ──────────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = APP_CONFIG["title"],
    page_icon  = "🥭",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)


# ──────────────────────────────────────────────────────────────────────────────
# Model caching  (loaded once per session, not on every rerun)
# ──────────────────────────────────────────────────────────────────────────────
def _weights_mtime() -> float:
    return CUSTOM_WEIGHTS.stat().st_mtime if CUSTOM_WEIGHTS.exists() else 0.0


@st.cache_resource
def load_detector(conf: float, iou: float, weights_mtime: float) -> MangoDetector:
    return MangoDetector(conf_thres=conf, iou_thres=iou)


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/9/90/Hapus_Mango.jpg/320px-Hapus_Mango.jpg",
             caption="Mango Crop Health AI")
    st.markdown("---")
    st.header("⚙️ Detection Settings")

    conf_thres = st.slider(
        "Confidence Threshold",
        min_value=0.10, max_value=0.90,
        value=APP_CONFIG["default_conf"],
        step=0.05,
        help="Minimum confidence for a detection to be shown. Higher = fewer but more certain results.",
    )

    iou_thres = st.slider(
        "NMS IoU Threshold",
        min_value=0.10, max_value=0.90,
        value=APP_CONFIG["default_iou"],
        step=0.05,
        help="Non-Maximum Suppression threshold. Lower = fewer overlapping boxes.",
    )

    st.markdown("---")
    st.header("📋 Disease Classes")
    for cls in DISEASE_CLASSES:
        st.markdown(f"• {cls.replace('_', ' ')}")

    st.markdown("---")
    st.caption("Sri Venkateswara University, Tirupati")
    st.caption("M.Sc Computer Science – Major Project 2024–2026")


# ──────────────────────────────────────────────────────────────────────────────
# Main content
# ──────────────────────────────────────────────────────────────────────────────
st.title("🥭 " + APP_CONFIG["title"])
st.caption(APP_CONFIG["subtitle"])
st.markdown(
    "Upload a photograph of a mango leaf and the AI model will detect disease regions, "
    "draw bounding boxes, report confidence scores, and suggest treatments."
)
st.markdown("---")

# ── File uploader ──────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload a mango leaf image",
    type=APP_CONFIG["allowed_types"],
    help=f"Supported formats: {', '.join(APP_CONFIG['allowed_types'])}. Max size: {APP_CONFIG['max_upload_size']} MB",
)

if uploaded is None:
    # Show a welcome state with example instructions
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("📷 **Step 1** – Upload a mango leaf image using the button above.")
    with col2:
        st.info("🎛 **Step 2** – Adjust confidence and IoU sliders in the sidebar if needed.")
    with col3:
        st.info("🔍 **Step 3** – View detections, confidence scores, and treatment advice.")

else:
    # ── Load and display images ────────────────────────────────────────────────
    try:
        pil_img = Image.open(uploaded).convert("RGB")
    except Exception as e:
        st.error(f"Could not read the uploaded image: {e}")
        st.stop()

    # ── Run inference ──────────────────────────────────────────────────────────
    with st.spinner("Running YOLO detection…"):
        try:
            detector = load_detector(conf_thres, iou_thres, _weights_mtime())
            result   = detector.predict_pil(pil_img)
        except Exception as e:
            st.error(f"Detection failed: {e}")
            log.exception("Detection error")
            st.stop()

    # ── Two-column image display ───────────────────────────────────────────────
    col_orig, col_ann = st.columns(2)
    with col_orig:
        st.subheader("Original Image")
        st.image(pil_img, use_container_width=True)

    with col_ann:
        st.subheader("Detection Result")
        st.image(result.annotated_img, use_container_width=True)

    # ── Summary metrics row ────────────────────────────────────────────────────
    st.markdown("---")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Detections",       len(result.boxes))
    m2.metric("Inference Time",   f"{result.inference_ms:.1f} ms")
    m3.metric("Diseases Found",   len([b for b in result.boxes if b.cls_name != "Healthy"]))
    m4.metric(
        "Top Confidence",
        f"{result.highest_conf_box.conf:.1%}" if result.highest_conf_box else "—",
    )

    # ── Per-detection table ────────────────────────────────────────────────────
    if result.boxes:
        st.markdown("### Detection Details")
        import pandas as pd
        rows = []
        for i, b in enumerate(result.boxes, 1):
            rows.append({
                "#":          i,
                "Disease":    b.cls_name.replace("_", " "),
                "Confidence": f"{b.conf:.1%}",
                "x1":         b.x1,
                "y1":         b.y1,
                "x2":         b.x2,
                "y2":         b.y2,
                "W × H (px)": f"{b.width} × {b.height}",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No disease regions detected above the current confidence threshold.  "
                "Try lowering the threshold in the sidebar.")

    # ── Treatment recommendations ──────────────────────────────────────────────
    if result.boxes:
        st.markdown("---")
        st.markdown("### 💊 Treatment Recommendations")

        seen = set()
        for box in result.boxes:
            if box.cls_name in seen:
                continue
            seen.add(box.cls_name)

            rec = result.get_treatment(box.cls_name)
            if not rec:
                continue

            colour = "#d4edda" if box.cls_name == "Healthy" else "#fff3cd"
            icon   = "✅" if box.cls_name == "Healthy" else "⚠️"

            with st.expander(f"{icon}  {box.cls_name.replace('_', ' ')}", expanded=True):
                st.markdown(f"**Description:** {rec.get('description', '')}")
                st.markdown("**Recommended Actions:**")
                for step in rec.get("treatment", []):
                    st.markdown(f"- {step}")
                note = rec.get("severity_note", "")
                if note:
                    st.warning(note)

    # ── Download annotated image ───────────────────────────────────────────────
    st.markdown("---")
    buf = io.BytesIO()
    result.annotated_img.save(buf, format="PNG")
    st.download_button(
        label     = "⬇️  Download Annotated Image",
        data      = buf.getvalue(),
        file_name = f"mango_detection_{uploaded.name}",
        mime      = "image/png",
    )
