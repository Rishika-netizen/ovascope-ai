import time
import cv2
import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image

st.set_page_config(page_title="OvaScope — Ovarian Ultrasound AI", layout="wide")

MODEL_PATH = "ovascope_unetpp_v3.onnx"
IMG_SIZE = 384


@st.cache_resource
def load_session(model_path: str):
    return ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])


def preprocess_ultrasound(pil_img: Image.Image, img_size: int = IMG_SIZE):
    """Apply CLAHE contrast enhancement and prepare 3-channel normalized tensor."""
    gray = np.array(pil_img.convert("L"))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    resized = cv2.resize(enhanced, (img_size, img_size))

    # Convert grayscale to 3-channel NCHW float32 tensor in [0, 1]
    tensor = np.stack([resized, resized, resized], axis=0).astype(np.float32) / 255.0
    tensor = np.expand_dims(tensor, axis=0)
    return resized, tensor


def make_overlay(gray_img: np.ndarray, mask: np.ndarray, alpha: float = 0.45):
    """Blend a red semi-transparent lesion mask over the enhanced ultrasound scan."""
    rgb = np.stack([gray_img, gray_img, gray_img], axis=-1)
    color_mask = np.zeros_like(rgb)
    color_mask[:, :, 0] = 255  # Red channel
    blended = np.where(mask[:, :, None] > 0, (1 - alpha) * rgb + alpha * color_mask, rgb)
    return blended.astype(np.uint8)


st.title("OvaScope — Ovarian Ultrasound Lesion Segmentation")
st.caption("ONNX Runtime CPU inference demo (`U-Net++ / EfficientNet-B3`, `384×384`). For research and educational use only.")

uploaded_file = st.file_uploader("Upload a 2D ovarian ultrasound scan", type=["png", "jpg", "jpeg"])
threshold = st.sidebar.slider("Segmentation Threshold", min_value=0.1, max_value=0.9, value=0.5, step=0.05)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    enhanced_gray, input_tensor = preprocess_ultrasound(image)

    try:
        session = load_session(MODEL_PATH)
        t0 = time.perf_counter()
        logits = session.run(None, {"input": input_tensor})[0]
        latency_ms = (time.perf_counter() - t0) * 1000

        # Sigmoid + threshold
        probs = 1.0 / (1.0 + np.exp(-logits[0, 0]))
        pred_mask = (probs >= threshold).astype(np.uint8)
        overlay = make_overlay(enhanced_gray, pred_mask)
        lesion_pct = (pred_mask.sum() / pred_mask.size) * 100.0

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("CLAHE-Enhanced Scan")
            st.image(enhanced_gray, use_container_width=True, clamp=True)
        with col2:
            st.subheader("Predicted Lesion Overlay")
            st.image(overlay, use_container_width=True, clamp=True)

        m1, m2 = st.columns(2)
        m1.metric("Estimated Lesion Area", f"{lesion_pct:.2f}%")
        m2.metric("ONNX CPU Latency", f"{latency_ms:.1f} ms")
    except Exception as e:
        st.error(f"Could not run inference. Make sure `{MODEL_PATH}` is in the project root. Details: {e}")
else:
    st.info("Upload a 2D ultrasound image above to run lesion segmentation.")
