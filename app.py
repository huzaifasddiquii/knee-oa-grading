"""
Knee Osteoarthritis Detection - Streamlit web application
Upload a knee X-ray -> predicted Kellgren-Lawrence (KL) grade, confidence score and Grad-CAM heatmap.
Run locally with:  streamlit run app.py
"""
import json
import os

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(APP_DIR, "model")
GRADE_COLOURS = {"0": "#2e7d32", "1": "#9e9d24", "2": "#f9a825", "3": "#ef6c00", "4": "#c62828"}

st.set_page_config(page_title="Knee OA Grading", page_icon="🦴", layout="wide")


# ---------------------------------------------------------------- model loading
def build_model(name, img_size):
    """Rebuilds exactly the same network that was trained on Kaggle (Step 2 v2)."""
    imnet_mean = np.array([0.485, 0.456, 0.406]); imnet_std = np.array([0.229, 0.224, 0.225])
    backbones = {
        "ResNet50": (keras.applications.ResNet50, dict(mean=[103.939, 116.779, 123.68], variance=[1.0, 1.0, 1.0])),
        "DenseNet121": (keras.applications.DenseNet121, dict(mean=(255 * imnet_mean).tolist(), variance=((255 * imnet_std) ** 2).tolist())),
        "EfficientNetB0": (keras.applications.EfficientNetB0, None),
    }
    constructor, norm = backbones[name]
    augment = keras.Sequential([                      # inactive at prediction time, kept so weights line up
        layers.RandomFlip("horizontal"), layers.RandomRotation(10 / 360), layers.RandomZoom(0.1),
        layers.RandomTranslation(0.1, 0.1), layers.RandomBrightness(0.1, value_range=(0, 255)),
    ], name="augmentation")
    base = constructor(include_top=False, weights=None, input_shape=(img_size, img_size, 3))
    inputs = keras.Input(shape=(img_size, img_size, 3), name="xray")
    x = augment(inputs)
    if norm is not None:
        x = layers.Normalization(mean=norm["mean"], variance=norm["variance"], name="scaling")(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    outputs = layers.Dense(5, activation="softmax", name="kl_grade")(x)
    return keras.Model(inputs, outputs)


@st.cache_resource(show_spinner="Loading the model (first time only)...")
def load_model():
    info = json.load(open(os.path.join(MODEL_DIR, "model_info.json")))
    model = build_model(info["model_name"], info["img_size"])
    npz = np.load(os.path.join(MODEL_DIR, "knee_oa_weights_fp16.npz"))
    model.set_weights([npz[k].astype(np.float32) for k in sorted(npz.files)])
    parts = {
        "backbone": [l for l in model.layers if isinstance(l, keras.Model) and l.name != "augmentation"][0],
        "scaling": model.get_layer("scaling") if "scaling" in [l.name for l in model.layers] else None,
        "gap": model.get_layer("gap"), "dropout": model.get_layer("dropout"), "head": model.get_layer("kl_grade"),
    }
    return model, parts, info


# ---------------------------------------------------------------- pre-processing (same as training)
def preprocess(file_bytes, info):
    arr = np.frombuffer(file_bytes, np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("This file could not be read as an image.")
    size = info["img_size"]
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(clipLimit=info["clahe"]["clip_limit"], tileGridSize=tuple(info["clahe"]["tile_grid"]))
    gray = clahe.apply(gray)
    return gray, np.stack([gray] * 3, axis=-1).astype("float32")


# ---------------------------------------------------------------- prediction + Grad-CAM
def predict_with_cam(parts, img_rgb, size):
    x = tf.convert_to_tensor(img_rgb[None])
    with tf.GradientTape() as tape:
        h = parts["scaling"](x) if parts["scaling"] is not None else x
        fmap = parts["backbone"](h, training=False)
        tape.watch(fmap)
        probs = parts["head"](parts["dropout"](parts["gap"](fmap), training=False))
        cls = int(tf.argmax(probs[0]))
        score = probs[:, cls]
    grads = tape.gradient(score, fmap)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(fmap[0] * weights[0], axis=-1)).numpy()
    cam = cv2.resize(cam / (cam.max() + 1e-8), (size, size))
    return probs.numpy()[0], cam


def overlay(gray, cam, alpha=0.4):
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[:, :, ::-1]
    return np.uint8((1 - alpha) * np.stack([gray] * 3, axis=-1) + alpha * heat)


# ---------------------------------------------------------------- page
st.title("🦴 Knee Osteoarthritis Grading from X-ray")
st.write("Upload a knee X-ray to get the predicted **Kellgren–Lawrence (KL) grade**, a **confidence score** "
         "and a **Grad-CAM heatmap** showing which part of the joint influenced the prediction.")

model, parts, info = load_model()

with st.sidebar:
    st.header("About the model")
    st.write(f"**Model:** {info['model_name']} (transfer learning)")
    st.write("**Trained on:** 8,260 knee X-rays (Osteoarthritis Initiative)")
    st.write("**Pre-processing:** resize 224 × 224 + CLAHE")
    st.subheader("KL grades")
    for g, name in info["classes"].items():
        st.markdown(f"**{g} – {name}:** {info['descriptions'][g]}")

uploaded = st.file_uploader("Upload a knee X-ray (JPG or PNG)", type=["jpg", "jpeg", "png"])

if uploaded is None:
    st.info("Upload a single-knee X-ray image to begin.")
else:
    try:
        gray, rgb = preprocess(uploaded.getvalue(), info)
    except ValueError as e:
        st.error(str(e)); st.stop()

    with st.spinner("Analysing the X-ray..."):
        probs, cam = predict_with_cam(parts, rgb, info["img_size"])
    grade = str(int(np.argmax(probs)))
    conf = float(probs.max())

    colour = GRADE_COLOURS[grade]
    headline = "Normal (no osteoarthritis)" if grade == "0" else f"{info['classes'][grade]} osteoarthritis"
    st.markdown(
        f"<div style='padding:16px;border-radius:10px;background:{colour}18;border-left:6px solid {colour}'>"
        f"<h2 style='margin:0;color:{colour}'>KL Grade {grade}: {headline}</h2>"
        f"<p style='margin:6px 0 0 0;font-size:17px'>{info['descriptions'][grade]}</p></div>",
        unsafe_allow_html=True)
    st.write("")

    c1, c2, c3 = st.columns([1, 1, 1.2])
    with c1:
        st.subheader("X-ray (after CLAHE)")
        st.image(gray, use_container_width=True, clamp=True)
    with c2:
        st.subheader("Grad-CAM heatmap")
        st.image(overlay(gray, cam), use_container_width=True)
        st.caption("Red = regions that influenced the prediction most, blue = least.")
    with c3:
        st.subheader("Confidence")
        st.metric("Confidence of predicted grade", f"{100 * conf:.1f}%")
        chart = pd.DataFrame({"Probability (%)": 100 * probs},
                             index=[f"KL {g} – {n}" for g, n in info["classes"].items()])
        st.bar_chart(chart, horizontal=True)
        if conf < 0.5:
            st.warning("Low confidence: the X-ray may lie between two grades. A specialist review is recommended.")

st.divider()
st.caption("⚠️ This tool is a research prototype for decision support only. It does not replace a diagnosis by a qualified doctor.")
