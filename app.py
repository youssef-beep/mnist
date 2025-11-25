# app.py
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image, ImageOps
import io

import tensorflow as tf
from tensorflow import keras

# Optional: drawable canvas (nicer UX)
# pip install streamlit-drawable-canvas
try:
    from streamlit_drawable_canvas import st_canvas
    HAS_CANVAS = True
except Exception:
    HAS_CANVAS = False

st.set_page_config(page_title="MNIST Digit Classifier", page_icon="✍️", layout="centered")
st.title("✍️ MNIST Handwritten Digit — Live Classifier")

MODEL_PATH = Path("results_mnist/mnist_cnn.keras")
if not MODEL_PATH.exists():
    st.error("❌ Model not found. Please run the notebook and ensure `results_mnist/mnist_cnn.keras` exists.")
    st.stop()

model = keras.models.load_model(MODEL_PATH)
st.caption("Model loaded ✅")

st.write("Draw a **single digit (0–9)** inside the box or upload an image. The model expects a **28×28 grayscale** image.")

tab1, tab2 = st.tabs(["🖌️ Draw", "📤 Upload"])

def preprocess_pil(img: Image.Image) -> np.ndarray:
    """Convert to MNIST format: grayscale, 28x28, white background black ink."""
    img = img.convert("L")                      # grayscale
    img = ImageOps.invert(img)                  # white bg, dark digit
    img = img.resize((28,28), Image.Resampling.LANCZOS)
    arr = np.array(img).astype("float32") / 255.0
    arr = arr[..., np.newaxis]                  # (28,28,1)
    return arr

def predict(arr_28x28_1: np.ndarray):
    """arr_28x28_1 shape: (28,28,1)"""
    x = np.expand_dims(arr_28x28_1, 0)          # (1,28,28,1)
    probs = model.predict(x, verbose=0)[0]
    pred = int(np.argmax(probs))
    return pred, probs

with tab1:
    st.write("Use the brush to draw. Thicker strokes tend to work better.")
    if HAS_CANVAS:
        canvas = st_canvas(
            fill_color="rgba(0, 0, 0, 0)",
            stroke_width=12,
            stroke_color="#000000",
            background_color="#FFFFFF",
            height=280, width=280,
            drawing_mode="freedraw",
            key="canvas"
        )
        if st.button("Predict from drawing"):
            if canvas.image_data is None:
                st.warning("Draw a digit first.")
            else:
                # Convert RGBA canvas to PIL
                img = Image.fromarray((canvas.image_data).astype("uint8"))
                # Convert to grayscale properly
                img = img.convert("L")
                # Binarize slightly to get stronger strokes (optional)
                img = img.point(lambda p: p if p < 200 else 255)
                arr = preprocess_pil(img)
                pred, probs = predict(arr)

                st.subheader(f"Prediction: **{pred}**")
                st.bar_chart(probs)
                st.image(img.resize((140,140)), caption="Preprocessed 28×28 input", use_container_width=False)
    else:
        st.info("`streamlit-drawable-canvas` not installed. Use the **Upload** tab or install it:\n\n"
                "`pip install streamlit-drawable-canvas`")

with tab2:
    uploaded = st.file_uploader("Upload a digit image (JPG/PNG)", type=["jpg","jpeg","png"])
    if uploaded is not None:
        img = Image.open(uploaded).convert("L")
        st.image(img, caption="Original", use_container_width=False)

        arr = preprocess_pil(img)
        pred, probs = predict(arr)

        st.subheader(f"Prediction: **{pred}**")
        st.bar_chart(probs)
        show28 = Image.fromarray((arr.squeeze()*255).astype("uint8"))
        st.image(show28.resize((140,140)), caption="Preprocessed 28×28 input", use_container_width=False)

st.caption("Tip: If predictions are off, draw thicker and centered strokes, or crop/center uploaded digits.")
