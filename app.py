
import os
import json
from datetime import datetime
 
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
import joblib
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from scipy.fftpack import dct
 
try:
    from facenet_pytorch import MTCNN
    FACE_DETECTION_AVAILABLE = True
except ImportError:
    FACE_DETECTION_AVAILABLE = False
 
 
# =====================================================================
# CONFIG
# =====================================================================
 
MODEL_DIR = "models"
CNN_PATH = os.path.join(MODEL_DIR, "cnn_resnet50.pth")
DCT_PATH = os.path.join(MODEL_DIR, "dct_logistic_model.pkl")
RF3_PATH = os.path.join(MODEL_DIR, "rf_3model.pkl")
 
IMG_SIZE = 224
DCT_RESIZE = 128
DCT_BLOCK = 20
 
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
 
# Reference numbers from the notebook's held-out test split (for the About tab)
TRAINING_METRICS = {
    "CNN (ResNet50)":        {"AUC": 0.9932, "Accuracy": 0.9556, "Recall": 0.9309, "F1": 0.9546},
    "DCT + LogReg":          {"AUC": 0.8970, "Accuracy": 0.8294, "Recall": 0.8747, "F1": 0.8363},
    "Patch CNN (4-quad)":    {"AUC": 0.9907, "Accuracy": 0.9421, "Recall": 0.8991, "F1": 0.9397},
    "RF Ensemble (3-model)": {"AUC": 0.9955, "Accuracy": 0.9723, "Recall": 0.9673, "F1": 0.9720},
}
 
st.set_page_config(
    page_title="Deepfake Face Detection",
    page_icon="🕵️",
    layout="wide",
    initial_sidebar_state="expanded",
)
 
 
# =====================================================================
# STYLING
# =====================================================================
 
st.markdown("""
<style>
.main { padding-top: 1rem; }
.stButton > button {
    width: 100%;
    height: 3rem;
    border-radius: 12px;
    font-size: 18px;
    font-weight: 600;
}
.block-container { padding-top: 2rem; }
[data-testid="stMetricValue"] { font-size: 1.4rem; }
.verdict-box {
    padding: 1.2rem;
    border-radius: 14px;
    text-align: center;
    font-size: 1.6rem;
    font-weight: 800;
    margin: 0.8rem 0 1.2rem 0;
}
.verdict-fake { background-color: rgba(255,75,75,0.15); color: #d6336c; border: 2px solid #d6336c; }
.verdict-real { background-color: rgba(40,200,120,0.15); color: #198754; border: 2px solid #198754; }
</style>
""", unsafe_allow_html=True)
 
 
# =====================================================================
# DEVICE
# =====================================================================
 
@st.cache_resource(show_spinner=False)
def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
 
 
device = get_device()
 
 
# =====================================================================
# MODEL LOADERS (cached so each model only loads once per session)
# =====================================================================
 
@st.cache_resource(show_spinner="Loading CNN (ResNet50)...")
def load_cnn():
    if not os.path.exists(CNN_PATH):
        return None
    net = models.resnet50(weights=None)
    net.fc = nn.Linear(net.fc.in_features, 1)
    state = torch.load(CNN_PATH, map_location=device)
    net.load_state_dict(state)
    net.to(device)
    net.eval()
    return net
 
 
@st.cache_resource(show_spinner="Loading DCT model...")
def load_dct_model():
    if not os.path.exists(DCT_PATH):
        return None
    return joblib.load(DCT_PATH)
 
 
@st.cache_resource(show_spinner="Loading ensemble model...")
def load_rf3():
    if not os.path.exists(RF3_PATH):
        return None
    return joblib.load(RF3_PATH)
 
 
@st.cache_resource(show_spinner="Loading face detector...")
def load_face_detector():
    if not FACE_DETECTION_AVAILABLE:
        return None
    try:
        return MTCNN(keep_all=True, device=device)
    except Exception:
        return None
 
 
cnn = load_cnn()
dct_model = load_dct_model()
rf3 = load_rf3()
face_detector = load_face_detector()
 
models_ready = (cnn is not None) and (dct_model is not None) and (rf3 is not None)
 
 
# =====================================================================
# IMAGE TRANSFORM (must match training preprocessing)
# =====================================================================
 
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])
 
 
# =====================================================================
# CORE INFERENCE FUNCTIONS
# =====================================================================
 
def detect_faces(img: Image.Image):
    """Returns an array of bounding boxes, or None if no detector / no face found."""
    if face_detector is None:
        return None
    try:
        boxes, _ = face_detector.detect(img)
        return boxes
    except Exception:
        return None
 
 
def draw_face_boxes(img: Image.Image, boxes) -> Image.Image:
    output = img.copy()
    draw = ImageDraw.Draw(output)
    for box in boxes:
        x1, y1, x2, y2 = [int(round(c)) for c in box]
        draw.rectangle([x1, y1, x2, y2], outline="lime", width=5)
    return output
 
 
def dct2(image: np.ndarray) -> np.ndarray:
    return dct(dct(image.T, norm="ortho").T, norm="ortho")
 
 
def get_dct_probability(img: Image.Image) -> float:
    gray = img.convert("L").resize((DCT_RESIZE, DCT_RESIZE))
    arr = np.array(gray)
    coeff = dct2(arr)
    low = coeff[:DCT_BLOCK, :DCT_BLOCK]
    feature = low.flatten().reshape(1, -1)
    return float(dct_model.predict_proba(feature)[0][1])
 
 
def get_cnn_probability(img: Image.Image) -> float:
    x = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        prob = torch.sigmoid(cnn(x))
    return float(prob.item())
 
 
def get_patch_probability(img: Image.Image) -> float:
    tensor = transform(img)
    patches = torch.stack([
        tensor[:, 0:112, 0:112],
        tensor[:, 0:112, 112:224],
        tensor[:, 112:224, 0:112],
        tensor[:, 112:224, 112:224],
    ]).to(device)
    with torch.no_grad():
        probs = torch.sigmoid(cnn(patches))
    return float(probs.mean().item())
 
 
def ensemble_prediction(img: Image.Image, threshold: float = 0.5) -> dict:
    cnn_prob = get_cnn_probability(img)
    dct_prob = get_dct_probability(img)
    patch_prob = get_patch_probability(img)
 
    # Feature order MUST match training: (resnet, dct, patch)
    features = np.array([[cnn_prob, dct_prob, patch_prob]])
    final_prob = float(rf3.predict_proba(features)[0][1])
    prediction = "FAKE" if final_prob > threshold else "REAL"
 
    return {
        "prediction": prediction,
        "ensemble_prob": final_prob,
        "cnn_prob": cnn_prob,
        "dct_prob": dct_prob,
        "patch_prob": patch_prob,
    }
 
 
# =====================================================================
# CHARTS
# =====================================================================
 
def plot_model_breakdown(result: dict):
    labels = ["CNN", "DCT", "Patch", "Ensemble"]
    values = [result["cnn_prob"], result["dct_prob"], result["patch_prob"], result["ensemble_prob"]]
    colors = ["#d6336c" if v > 0.5 else "#198754" for v in values]
 
    fig, ax = plt.subplots(figsize=(6, 3))
    bars = ax.barh(labels, values, color=colors)
    ax.set_xlim(0, 1)
    ax.set_xlabel("P(Fake)")
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=1)
    for bar, v in zip(bars, values):
        ax.text(min(v + 0.02, 0.93), bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center")
    fig.tight_layout()
    return fig
 
 
# =====================================================================
# SIDEBAR
# =====================================================================
 
with st.sidebar:
    st.header("⚙️ Settings")
    threshold = st.slider("Decision threshold — flag as FAKE if P(Fake) >", 0.0, 1.0, 0.5, 0.01)
    show_breakdown = st.checkbox("Show per-model breakdown", value=True)
    show_face_box = st.checkbox("Run face detection overlay", value=True)
 
    st.markdown("---")
    st.header("📦 Model status")
 
    def status_line(name, obj):
        st.write(f"{'✅' if obj is not None else '❌'} {name}")
 
    status_line("CNN (ResNet50)", cnn)
    status_line("DCT + LogReg", dct_model)
    status_line("RF Ensemble", rf3)
    status_line("Face detector (MTCNN)", face_detector)
 
    if not models_ready:
        st.warning(
            "One or more core model files are missing from `models/`. "
            "Add `cnn_resnet50.pth`, `dct_logistic_model.pkl`, and `rf_3model.pkl` "
            "(exported from the training notebook) to enable analysis."
        )
    if not FACE_DETECTION_AVAILABLE:
        st.caption("`facenet-pytorch` not installed — face-box overlay disabled, analysis still works.")
 
if "history" not in st.session_state:
    st.session_state.history = []
 
 
# =====================================================================
# MAIN UI
# =====================================================================
 
st.title("🕵️ Deepfake Face Detection Framework")
st.markdown(
    "Upload an image and analyze it using a **CNN**, **DCT frequency analysis**, "
    "a **patch-based CNN**, and a **Random Forest meta-ensemble** trained on top of all three."
)
 
tab_single, tab_batch, tab_about = st.tabs(["🔍 Single Image", "📁 Batch Analysis", "ℹ️ About the models"])
 
 
# ---------------------------------------------------------------------
# TAB 1 — SINGLE IMAGE
# ---------------------------------------------------------------------
 
with tab_single:
    if not models_ready:
        st.error("Model files are missing — see the sidebar for details.")
    else:
        uploaded_file = st.file_uploader(
            "📤 Upload an image", type=["jpg", "jpeg", "png"], key="single_uploader"
        )
 
        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            boxes = detect_faces(image) if show_face_box else None
 
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📷 Original Image")
                st.image(image, use_container_width=True)
            with col2:
                if boxes is not None:
                    st.subheader("🎯 Detected Face(s)")
                    st.image(draw_face_boxes(image, boxes), use_container_width=True)
                elif show_face_box:
                    st.subheader("🎯 Detected Face(s)")
                    st.image(image, use_container_width=True)
                    st.warning("⚠️ No face detected. Analysis will still run on the full image.")
 
            if st.button("🚀 Analyze Image"):
                with st.spinner("Running ensemble inference..."):
                    try:
                        result = ensemble_prediction(image, threshold)
                    except Exception as e:
                        st.error(f"Inference failed: {e}")
                        result = None
 
                if result:
                    st.markdown("---")
                    verdict_class = "verdict-fake" if result["prediction"] == "FAKE" else "verdict-real"
                    icon = "🚨" if result["prediction"] == "FAKE" else "✅"
                    st.markdown(
                        f'<div class="verdict-box {verdict_class}">{icon} Prediction: {result["prediction"]}</div>',
                        unsafe_allow_html=True,
                    )
 
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Ensemble", f"{result['ensemble_prob']:.4f}")
                    c2.metric("CNN", f"{result['cnn_prob']:.4f}")
                    c3.metric("DCT", f"{result['dct_prob']:.4f}")
                    c4.metric("Patch", f"{result['patch_prob']:.4f}")
 
                    st.subheader("Confidence (P = Fake)")
                    st.progress(min(max(result["ensemble_prob"], 0.0), 1.0))
 
                    if show_breakdown:
                        st.subheader("📊 Per-model probability breakdown")
                        fig = plot_model_breakdown(result)
                        st.pyplot(fig)
 
                    record = {
                        "filename": uploaded_file.name,
                        "timestamp": datetime.now().isoformat(timespec="seconds"),
                        "threshold": threshold,
                        **result,
                    }
                    st.session_state.history.append(record)
 
                    report_bytes = json.dumps(record, indent=2).encode("utf-8")
                    st.download_button(
                        "⬇️ Download report (JSON)",
                        data=report_bytes,
                        file_name=f"deepfake_report_{uploaded_file.name}.json",
                        mime="application/json",
                    )
 
 
# ---------------------------------------------------------------------
# TAB 2 — BATCH ANALYSIS
# ---------------------------------------------------------------------
 
with tab_batch:
    if not models_ready:
        st.error("Model files are missing — see the sidebar for details.")
    else:
        st.markdown("Upload multiple images to analyze them in a single pass.")
        batch_files = st.file_uploader(
            "📤 Upload images", type=["jpg", "jpeg", "png"],
            accept_multiple_files=True, key="batch_uploader",
        )
 
        if batch_files and st.button("🚀 Run Batch Analysis"):
            rows = []
            progress = st.progress(0)
            for i, f in enumerate(batch_files):
                try:
                    img = Image.open(f).convert("RGB")
                    res = ensemble_prediction(img, threshold)
                    rows.append({"filename": f.name, **res})
                except Exception as e:
                    rows.append({"filename": f.name, "prediction": "ERROR", "error": str(e)})
                progress.progress((i + 1) / len(batch_files))
 
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True)
 
            fake_count = int((df["prediction"] == "FAKE").sum()) if "prediction" in df else 0
            real_count = int((df["prediction"] == "REAL").sum()) if "prediction" in df else 0
            c1, c2, c3 = st.columns(3)
            c1.metric("Total images", len(df))
            c2.metric("Flagged FAKE", fake_count)
            c3.metric("Flagged REAL", real_count)
 
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download results (CSV)",
                data=csv_bytes,
                file_name="batch_deepfake_results.csv",
                mime="text/csv",
            )
 
 
# ---------------------------------------------------------------------
# TAB 3 — ABOUT
# ---------------------------------------------------------------------
 
with tab_about:
    st.subheader("How the ensemble works")
    st.markdown("""
| Stage | Method | What it captures |
|---|---|---|
| 1 | **CNN (ResNet50, transfer learning)** | Deep visual / semantic artifacts learned end-to-end |
| 2 | **DCT + Logistic Regression** | Frequency-domain compression artifacts common in GAN-generated images |
| 3 | **Patch CNN** | The same CNN run on 4 image quadrants, averaged — picks up localized tampering |
| 4 | **Random Forest meta-model** | Learns how to weigh the three probabilities above for a final decision |
""")
 
    st.subheader("Validation metrics (from training)")
    metrics_df = pd.DataFrame(TRAINING_METRICS).T
    st.dataframe(metrics_df.style.format("{:.4f}"), use_container_width=True)
 
    st.caption(
        "Metrics reported on a held-out test split of the training dataset. "
        "Real-world performance on unseen, out-of-distribution images is typically lower — "
        "treat outputs as a decision aid, not a definitive judgment."
    )
 
    if st.session_state.history:
        st.subheader("Session history")
        st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True)
    else:
        st.caption("Images you analyze in this session will be logged here.")
 
