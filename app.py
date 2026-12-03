"""
Knee Osteoarthritis Detection - Streamlit web application
Upload a knee X-ray -> predicted Kellgren-Lawrence (KL) grade, confidence score and Grad-CAM heatmap.
Run locally with:  streamlit run app.py
"""
import base64
import html
import json
import os
import time

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(APP_DIR, "model")
GRADE_COLOURS = {"0": "#2e7d32", "1": "#9e9d24", "2": "#f9a825", "3": "#ef6c00", "4": "#c62828"}

st.set_page_config(page_title="Knee OA Grading · AI X-ray Analysis", page_icon="🦴", layout="wide",
                   initial_sidebar_state="expanded")
SAMPLE_DIR = os.path.join(APP_DIR, "samples")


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
    ood_path = os.path.join(MODEL_DIR, "ood_stats.npz")
    if os.path.exists(ood_path):
        st_ = np.load(ood_path)
        layer = str(st_["layer"])
        bb = parts["backbone"]
        if layer in [l.name for l in bb.layers]:
            parts["ood"] = {"model": keras.Model(bb.input, bb.get_layer(layer).output),
                            "mean": st_["mean"], "precision": st_["precision"],
                            "warn": float(st_["warn"]), "reject": float(st_["reject"])}
    return model, parts, info


# ---------------------------------------------------------------- pre-processing (same as training)
def preprocess(file_bytes, info):
    arr = np.frombuffer(file_bytes, np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE) if arr.size else None
    if gray is None:
        raise ValueError("This file could not be read as an image. It may be empty or damaged; please try another JPG or PNG.")
    if min(gray.shape[:2]) < 64:
        raise ValueError(f"This image is too small ({gray.shape[1]}×{gray.shape[0]} px). Please upload an X-ray of at least 64×64 px.")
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


# ---------------------------------------------------------------- is this really a knee X-ray?
def _trim_borders(gray, tol=6):
    """Remove flat borders (black/white frames, screenshot margins) around the image."""
    m = gray.astype(np.float32)
    r, c = np.where(m.std(1) > tol)[0], np.where(m.std(0) > tol)[0]
    if len(r) < 20 or len(c) < 20:
        return gray
    return gray[r[0]:r[-1] + 1, c[0]:c[-1] + 1]


def check_knee_xray(file_bytes, parts, info):
    """Runs before grading. Returns (status, reason, score) with status "ok", "warn" or "reject".
    1) colour: X-rays are black and white, so a strongly coloured picture is rejected.
    2) similarity: Mahalanobis distance of the image's DenseNet features (pool4 block) from the
       distribution of real knee X-rays in the training set. Far away = not a knee X-ray."""
    colour = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)
    sat = float(cv2.cvtColor(colour, cv2.COLOR_BGR2HSV)[:, :, 1].mean() / 255) if colour is not None else 0.0
    if sat > 0.30:
        return "reject", "it is a <b>colour picture</b>, while X-rays are black and white", None
    ood = parts.get("ood")
    if ood is None:
        return "ok", "", None
    gray = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    gray = cv2.resize(_trim_borders(gray), (info["img_size"],) * 2, interpolation=cv2.INTER_AREA)
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.equalizeHist(gray))
    x = tf.convert_to_tensor(np.stack([gray] * 3, axis=-1).astype("float32")[None])
    h = parts["scaling"](x) if parts["scaling"] is not None else x
    f = tf.reduce_mean(ood["model"](h, training=False), axis=(1, 2)).numpy()[0] - ood["mean"]
    score = float(np.sqrt(f @ ood["precision"] @ f))
    if score > ood["reject"]:
        return "reject", "its patterns are very different from the <b>knee X-rays the model was trained on</b>", score
    if score > ood["warn"]:
        return "warn", "", score
    return "ok", "", score


def overlay(gray, cam, alpha=0.4):
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[:, :, ::-1]
    return np.uint8((1 - alpha) * np.stack([gray] * 3, axis=-1) + alpha * heat)


# ---------------------------------------------------------------- styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stButton button { font-family: 'Inter', sans-serif; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }
.block-container { padding-top: 3.2rem; padding-bottom: 2rem; max-width: 1250px; }

.hero { background: linear-gradient(120deg, #0e3d7e 0%, #1b64be 55%, #338ced 100%);
        border-radius: 20px; padding: 30px 36px; color: #fff; margin-bottom: 22px;
        box-shadow: 0 10px 30px rgba(14,61,126,.25); }
.hero h1 { color: #fff; font-size: 2.3rem; font-weight: 800; margin: 0 0 6px 0; padding: 0; }
.hero p  { color: #dbe9fb; font-size: 1.05rem; margin: 0 0 18px 0; max-width: 760px; }
.chips { display: flex; gap: 10px; flex-wrap: wrap; }
.chip  { background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.28);
         padding: 6px 14px; border-radius: 999px; font-size: .88rem; color: #fff; }
.chip b { color: #fff; }

.card { background: #fff; border: 1px solid #e6e9ef; border-radius: 16px; padding: 20px 22px;
        box-shadow: 0 2px 10px rgba(16,24,40,.04); height: 100%; }
.card h4 { margin: 0 0 12px 0; font-size: 1.05rem; color: #191919; }
.step { display: flex; gap: 12px; align-items: flex-start; margin-bottom: 14px; }
.step .num { flex: 0 0 30px; height: 30px; border-radius: 50%; background: #e8f1fd; color: #1b64be;
             font-weight: 700; display: flex; align-items: center; justify-content: center; }
.step .t { font-weight: 600; color: #191919; }
.step .d { color: #666; font-size: .9rem; }
.muted { color: #666; font-size: .9rem; }

.result { border-radius: 18px; padding: 24px 26px; border: 1px solid #e6e9ef; background: #fff;
          box-shadow: 0 6px 20px rgba(16,24,40,.06); margin: 8px 0 18px 0; }
.res-row { display: flex; gap: 22px; align-items: center; flex-wrap: wrap; }
.badge { width: 86px; height: 86px; border-radius: 22px; display: flex; flex-direction: column;
         align-items: center; justify-content: center; font-weight: 800; flex: 0 0 86px; }
.badge .n { font-size: 2.4rem; line-height: 1; }
.badge .l { font-size: .72rem; letter-spacing: .08em; opacity: .9; }
.res-text { flex: 1 1 380px; }
.res-text .k { font-size: .8rem; letter-spacing: .1em; color: #666; font-weight: 600; text-transform: uppercase; }
.res-text h2 { margin: 2px 0 4px 0; padding: 0; font-size: 1.75rem; font-weight: 800; }
.res-text p { margin: 0; color: #444; }
.conf { text-align: right; flex: 0 0 170px; }
.conf .v { font-size: 2.3rem; font-weight: 800; color: #191919; line-height: 1.1; }
.conf .c { display: inline-block; margin-top: 6px; padding: 3px 12px; border-radius: 999px;
           font-size: .8rem; font-weight: 600; }

.scale { display: flex; gap: 6px; margin-top: 20px; }
.seg { flex: 1; text-align: center; }
.seg .bar { height: 10px; border-radius: 6px; opacity: .25; }
.seg.on .bar { opacity: 1; height: 14px; margin-top: -2px; box-shadow: 0 0 0 3px #fff, 0 0 0 5px currentColor; }
.seg .lab { font-size: .78rem; color: #888; margin-top: 6px; }
.seg.on .lab { color: #191919; font-weight: 700; }

.prow { display: flex; align-items: center; gap: 12px; margin: 10px 0; }
.prow .name { flex: 0 0 150px; font-size: .92rem; color: #333; }
.prow .track { flex: 1; height: 14px; background: #f1f3f6; border-radius: 8px; overflow: hidden; }
.prow .fill { height: 100%; border-radius: 8px; }
.prow .val { flex: 0 0 60px; text-align: right; font-weight: 600; font-size: .92rem; color: #191919; }
.prow.top .name { font-weight: 700; color: #191919; }

.side-title { font-weight: 800; font-size: 1.15rem; margin-bottom: 2px; }
.mgrid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin: 10px 0 4px 0; }
.mbox { background: #fff; border: 1px solid #e6e9ef; border-radius: 12px; padding: 10px 12px; }
.mbox .v { font-weight: 800; font-size: 1.15rem; color: #191919; }
.mbox .k { font-size: .75rem; color: #666; }
.kl { display: flex; gap: 10px; margin: 8px 0; font-size: .88rem; color: #333; }
.dot { flex: 0 0 12px; height: 12px; border-radius: 50%; margin-top: 4px; }
.foot { text-align: center; color: #888; font-size: .85rem; margin-top: 26px; }
div[data-testid="stFileUploader"] section { border-radius: 14px; border: 2px dashed #b6d5f8; background: #f7fbff; }
.stTabs [data-baseweb="tab"] { font-weight: 600; }
/* ---------- animated knee / X-ray background ---------- */
[data-testid="stAppViewContainer"] {
  background: radial-gradient(1200px 600px at 85% -10%, #dcebfc 0%, transparent 60%),
              radial-gradient(900px 500px at -10% 110%, #e3f0ff 0%, transparent 55%),
              linear-gradient(180deg, #f6f9fe 0%, #eef4fb 100%) !important; }
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stMain"], .main { background: transparent !important; position: relative; z-index: 1; }
.kbg { position: fixed; inset: 0; z-index: -1; pointer-events: none; overflow: hidden; }
[data-testid="stElementContainer"]:has(.kbg), .element-container:has(.kbg) { position: absolute; height: 0; margin: 0; }
.kbg .grid { position: absolute; inset: -40px; opacity: .55;
  background-image: radial-gradient(#c9dcf3 1.2px, transparent 1.2px); background-size: 26px 26px;
  animation: gridmove 40s linear infinite; }
@keyframes gridmove { to { transform: translate(26px, 26px); } }
.kbg .knee { position: absolute; background: url("data:image/svg+xml;utf8,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 120 210' fill='none' stroke='%231b64be' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M46 0 L46 66 C46 82 26 86 22 99 C18 112 30 121 43 117 C51 114 55 109 60 109 C65 109 69 114 77 117 C90 121 102 112 98 99 C94 86 74 82 74 66 L74 0'/%3E%3Cpath d='M52 20 L52 60 M68 20 L68 60' stroke-opacity='.45'/%3E%3Cpath d='M22 131 C36 126 48 129 60 127 C72 129 84 126 98 131 C101 139 93 146 80 149 L79 210'/%3E%3Cpath d='M22 131 C19 139 27 146 40 149 L41 210'/%3E%3Cpath d='M55 126 L60 119 L65 126' stroke-opacity='.6'/%3E%3Cpath d='M86 152 C92 160 92 190 90 210' stroke-opacity='.5'/%3E%3Cpath d='M24 122 L96 122' stroke-dasharray='3 5' stroke-opacity='.5'/%3E%3C/svg%3E") center/contain no-repeat;
  animation: drift var(--d) ease-in-out infinite; opacity: var(--o); }
@keyframes drift { 0%,100% { transform: translate(0,0) rotate(var(--r)); }
                   50% { transform: translate(var(--x), -26px) rotate(calc(var(--r) + 6deg)); } }
.kbg .scan { position: absolute; left: 0; right: 0; height: 120px; top: -140px;
  background: linear-gradient(180deg, transparent, rgba(51,140,237,.10) 45%, rgba(51,140,237,.28) 50%, rgba(51,140,237,.10) 55%, transparent);
  animation: scan 9s cubic-bezier(.45,0,.55,1) infinite; }
@keyframes scan { 0% { top: -140px; } 60%,100% { top: 110%; } }
.kbg .orb { position: absolute; border-radius: 50%; filter: blur(40px); opacity: .45;
  animation: orb 22s ease-in-out infinite; }
@keyframes orb { 0%,100% { transform: translate(0,0); } 50% { transform: translate(60px,-40px); } }

/* ---------- why this project ---------- */
.why { margin-top: 34px; scroll-margin-top: 70px; }
.eyebrow { font-size: .78rem; letter-spacing: .14em; font-weight: 700; color: #1b64be; text-transform: uppercase; }
.why h2 { font-size: 1.9rem; font-weight: 800; margin: 4px 0 10px 0; padding: 0; color: #191919; }
.why .lead { font-size: 1.05rem; color: #333; line-height: 1.7; max-width: 980px; }
.stats { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: 20px 0; }
.stat { background: #fff; border: 1px solid #e6e9ef; border-radius: 16px; padding: 18px 20px;
        box-shadow: 0 2px 10px rgba(16,24,40,.04); transition: transform .25s ease, box-shadow .25s ease; }
.stat:hover { transform: translateY(-4px); box-shadow: 0 12px 28px rgba(16,24,40,.10); }
.stat .big { font-size: 2.1rem; font-weight: 800; color: #1b64be; line-height: 1.1; }
.stat .cnt { animation: count 1.8s cubic-bezier(.2,.8,.2,1) .3s forwards; counter-reset: n var(--num); }
.stat .cnt::before { content: counter(n); }
.stat .lbl { color: #555; font-size: .9rem; margin-top: 4px; }
.flow { display: flex; align-items: stretch; gap: 0; margin: 8px 0 22px 0; flex-wrap: wrap; }
.fstep { flex: 1 1 150px; background: #fff; border: 1px solid #e6e9ef; border-radius: 14px; padding: 14px;
         text-align: center; font-weight: 600; color: #191919; }
.fstep .ic { font-size: 1.6rem; display: block; margin-bottom: 4px; }
.fstep small { display: block; font-weight: 400; color: #666; margin-top: 2px; }
.farrow { flex: 0 0 34px; display: flex; align-items: center; justify-content: center; color: #338ced;
          font-size: 1.4rem; animation: nudge 1.6s ease-in-out infinite; }
@keyframes nudge { 0%,100% { transform: translateX(-3px); opacity: .5; } 50% { transform: translateX(3px); opacity: 1; } }
.versus { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
.vcard { border-radius: 16px; padding: 20px 22px; border: 1px solid; transition: transform .25s ease; }
.vcard:hover { transform: translateY(-4px); }
.vcard h4 { margin: 0 0 10px 0; font-size: 1.1rem; }
.vcard ul { margin: 0; padding-left: 18px; } .vcard li { margin: 7px 0; color: #333; }
.vgood { background: #f1faf3; border-color: #bfe5c8; } .vgood h4 { color: #1d7a2e; }
.vbad  { background: #fdf3f3; border-color: #f3c7c7; } .vbad h4  { color: #b42323; }
.src { font-size: .78rem; color: #888; margin-top: 12px; }
.rv { animation: fadeUp .7s ease both; }
@supports (animation-timeline: view()) {
  .rv { animation: fadeUp linear both; animation-timeline: view(); animation-range: entry 0% entry 45%; }
}
.fstep, .stat, .vcard { animation: fadeUp .7s ease both; }
@supports (animation-timeline: view()) {
  .fstep, .stat, .vcard { animation: fadeUp linear both; animation-timeline: view(); animation-range: entry 5% entry 55%; }
}
@media (max-width: 900px) { .stats, .versus { grid-template-columns: 1fr; } .farrow { transform: rotate(90deg); flex-basis: 100%; } }

/* ---------- not-a-knee card ---------- */
@keyframes shake { 0%,100% { transform: rotate(0); } 20% { transform: rotate(-12deg); } 40% { transform: rotate(10deg); }
                   60% { transform: rotate(-6deg); } 80% { transform: rotate(4deg); } }
.reject { background: #fff; border: 1px solid #f3c7c7; border-left: 6px solid #d32f2f; border-radius: 16px;
          padding: 22px 24px; box-shadow: 0 6px 20px rgba(180,35,35,.08); animation: fadeUp .5s ease both; }
.reject .rj-ic { font-size: 2.2rem; display: inline-block; animation: shake .8s ease .3s 1; }
.reject h3 { color: #b42323; margin: 6px 0 8px 0; padding: 0; font-weight: 800; }
.reject p { color: #333; margin: 0 0 12px 0; }
.rj-tips { background: #fdf3f3; border-radius: 10px; padding: 10px 14px; color: #444; font-size: .92rem; }

/* ---------- animations ---------- */
@keyframes fadeUp   { from { opacity: 0; transform: translateY(18px); } to { opacity: 1; transform: none; } }
@keyframes gradient { 0% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } 100% { background-position: 0% 50%; } }
@keyframes floaty   { 0%,100% { transform: translateY(0) rotate(-8deg); } 50% { transform: translateY(-6px) rotate(8deg); } }
@keyframes pop      { 0% { transform: scale(.4); opacity: 0; } 70% { transform: scale(1.12); } 100% { transform: scale(1); opacity: 1; } }
@keyframes grow     { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes pulse    { 0% { box-shadow: 0 0 0 0 var(--pc); } 70% { box-shadow: 0 0 0 12px transparent; } 100% { box-shadow: 0 0 0 0 transparent; } }
@keyframes shine    { from { left: -60%; } to { left: 130%; } }
@keyframes blob     { 0%,100% { transform: translate(0,0) scale(1); } 50% { transform: translate(-30px,20px) scale(1.15); } }
@property --num { syntax: '<integer>'; initial-value: 0; inherits: false; }
@keyframes count    { to { --num: var(--target); } }

.hero { position: relative; overflow: hidden; background-size: 220% 220%;
        background-image: linear-gradient(120deg, #0e3d7e, #1b64be, #338ced, #1757ac);
        animation: gradient 12s ease infinite, fadeUp .7s ease both; }
.hero::before, .hero::after { content: ""; position: absolute; border-radius: 50%; filter: blur(2px);
        background: rgba(255,255,255,.08); animation: blob 9s ease-in-out infinite; }
.hero::before { width: 260px; height: 260px; right: -60px; top: -80px; }
.hero::after  { width: 160px; height: 160px; right: 220px; bottom: -90px; animation-delay: -4s; }
.hero .bone { display: inline-block; animation: floaty 3.5s ease-in-out infinite; }
.hero .shine { position: absolute; top: 0; width: 40%; height: 100%; pointer-events: none;
        background: linear-gradient(100deg, transparent, rgba(255,255,255,.18), transparent);
        animation: shine 3.2s ease-in-out .6s 1 both; }
.chip { transition: all .25s ease; animation: fadeUp .6s ease both; }
.chip:nth-child(1){animation-delay:.15s} .chip:nth-child(2){animation-delay:.25s} .chip:nth-child(3){animation-delay:.35s}
.chip:nth-child(4){animation-delay:.45s} .chip:nth-child(5){animation-delay:.55s}
.chip:hover { background: rgba(255,255,255,.28); transform: translateY(-2px); }

.card { transition: transform .25s ease, box-shadow .25s ease; animation: fadeUp .7s ease .2s both; }
.card:hover { transform: translateY(-4px); box-shadow: 0 12px 28px rgba(16,24,40,.10); }
.step { animation: fadeUp .6s ease both; }
.step:nth-of-type(1){animation-delay:.35s} .step:nth-of-type(2){animation-delay:.5s} .step:nth-of-type(3){animation-delay:.65s}

.result { animation: fadeUp .6s ease both; }
.badge  { animation: pop .7s cubic-bezier(.2,.9,.3,1.3) .15s both, pulse 2.2s ease-out .9s 2; }
.res-text h2 { animation: fadeUp .6s ease .25s both; }
.count { animation: count 1.3s cubic-bezier(.2,.8,.2,1) .2s forwards; counter-reset: n var(--num); }
.count::before { content: counter(n); }
.seg .bar { transition: all .3s ease; }
.seg:hover .bar { opacity: .7; }
.seg.on .bar { animation: pulse 2s ease-out 1s infinite; } .seg.on .bar { box-shadow: 0 0 0 3px #fff, 0 0 0 5px currentColor; }
.prow .fill { transform-origin: left; animation: grow 1.1s cubic-bezier(.2,.8,.2,1) both; }
.prow:nth-child(2) .fill{animation-delay:.08s} .prow:nth-child(3) .fill{animation-delay:.16s}
.prow:nth-child(4) .fill{animation-delay:.24s} .prow:nth-child(5) .fill{animation-delay:.32s}
.prow { transition: background .2s; border-radius: 8px; padding: 2px 6px; }
.prow:hover { background: #f6f8fb; }
.mbox { transition: transform .2s ease, border-color .2s ease; }
.mbox:hover { transform: translateY(-2px); border-color: #84b9f3; }
.stButton button { transition: all .2s ease !important; border-radius: 10px !important; }
.stButton button:hover { transform: translateY(-2px); box-shadow: 0 6px 14px rgba(27,100,190,.18); }
div[data-testid="stFileUploader"] section { transition: all .25s ease; }
div[data-testid="stFileUploader"] section:hover { border-color: #338ced; background: #eef6ff; box-shadow: 0 0 0 4px rgba(51,140,237,.12); }
[data-testid="stImage"] img { border-radius: 14px; transition: transform .3s ease; animation: fadeUp .6s ease both; }
[data-testid="stImage"] img:hover { transform: scale(1.02); }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation: none !important; transition: none !important; } }
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='kbg'><div class='grid'></div><div class='orb' style='width:420px;height:420px;left:60%;top:10%;background:#b6d5f8'></div><div class='orb' style='width:360px;height:360px;left:10%;top:55%;background:#cce3fd;animation-delay:-9s'></div><div class='knee' style='left:24%;top:58%;width:230px;height:402px;--r:-12deg;--d:26s;--o:.16;--x:30px'></div><div class='knee' style='left:80%;top:8%;width:260px;height:455px;--r:14deg;--d:32s;--o:.14;--x:-30px'></div><div class='knee' style='left:70%;top:66%;width:190px;height:332px;--r:-6deg;--d:24s;--o:.14;--x:24px'></div><div class='knee' style='left:38%;top:-6%;width:150px;height:262px;--r:20deg;--d:28s;--o:.12;--x:-20px'></div><div class='knee' style='left:52%;top:78%;width:170px;height:297px;--r:8deg;--d:30s;--o:.13;--x:26px'></div><div class='knee' style='left:90%;top:44%;width:140px;height:245px;--r:-18deg;--d:22s;--o:.13;--x:-24px'></div><div class='scan'></div></div>", unsafe_allow_html=True)

model, parts, info = load_model()
CLASSES = info["classes"]
SAMPLES = {"0": "kl0_normal.png", "1": "kl1_doubtful.png", "2": "kl2_minimal.png",
           "3": "kl3_moderate.png", "4": "kl4_severe.png"}
ss = st.session_state
ss.setdefault("sample", None)
ss.setdefault("up_key", 0)


def text_on(colour):
    return "#191919" if colour in ("#f9a825", "#9e9d24") else "#ffffff"


def pick_sample(g):
    ss.sample = g
    ss.up_key += 1            # clears any uploaded file


def to_png(img):
    ok, buf = cv2.imencode(".png", img[:, :, ::-1] if img.ndim == 3 else img)
    return buf.tobytes()


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("<div class='side-title'>🦴 Knee OA Grader</div>"
                "<div class='muted'>AI-assisted Kellgren–Lawrence grading</div>", unsafe_allow_html=True)
    st.markdown("##### Model performance (test set)")
    st.markdown(f"""<div class='mgrid'>
      <div class='mbox'><div class='v'>0.842</div><div class='k'>QWK (main metric)</div></div>
      <div class='mbox'><div class='v'>68.2%</div><div class='k'>Accuracy</div></div>
      <div class='mbox'><div class='v'>0.700</div><div class='k'>Macro F1</div></div>
      <div class='mbox'><div class='v'>87%</div><div class='k'>Errors only ±1 grade</div></div>
    </div><div class='muted'>{info['model_name']} · 1,656 unseen X-rays</div>""", unsafe_allow_html=True)
    st.markdown("##### KL grading scale")
    st.markdown("".join(
        f"<div class='kl'><span class='dot' style='background:{GRADE_COLOURS[g]}'></span>"
        f"<span><b>{g} · {n}</b><br><span class='muted'>{info['descriptions'][g]}</span></span></div>"
        for g, n in CLASSES.items()), unsafe_allow_html=True)
    st.divider()
    st.markdown("<div class='muted'>Built with TensorFlow · OpenCV · Streamlit<br>"
                "<a href='https://github.com/huzaifasddiquii/knee-oa-grading' target='_blank'>View source on GitHub ↗</a></div>",
                unsafe_allow_html=True)

# ---------------------------------------------------------------- hero
st.markdown(f"""
<div class='hero'>
  <div class='shine'></div>
  <h1><span class='bone'>🦴</span> Knee Osteoarthritis Grading</h1>
  <p>Upload a knee X-ray and a deep-learning model predicts its <b>Kellgren–Lawrence grade (0–4)</b>,
     tells you how confident it is, and highlights <b>where it looked</b> with a Grad-CAM heatmap.</p>
  <div class='chips'>
    <span class='chip'>🧠 <b>{info['model_name']}</b> transfer learning</span>
    <span class='chip'>🩻 <b>8,260</b> X-ray dataset (5,778 for training)</span>
    <span class='chip'>🎯 QWK <b>0.842</b></span>
    <span class='chip'>✨ CLAHE enhancement</span>
    <span class='chip'>🔥 Explainable AI</span>
    <a class='chip' href='#why' target='_self' style='text-decoration:none'>💡 Why this matters ↓</a>
  </div>
</div>""", unsafe_allow_html=True)

# ---------------------------------------------------------------- input
left, right = st.columns([1.35, 1], gap="large")
with left:
    st.markdown("#### 📤 Upload a knee X-ray")
    uploaded = st.file_uploader("JPG or PNG, single knee, front view", type=["jpg", "jpeg", "png"],
                                key=f"up_{ss.up_key}")
    if uploaded is not None:
        ss.sample = None
    st.markdown("<div class='muted' style='margin:6px 0 8px 0'>No X-ray handy? Try a sample from the test set (KL 0 = normal → KL 4 = severe):</div>",
                unsafe_allow_html=True)
    cols = st.columns(5)
    for c, (g, n) in zip(cols, CLASSES.items()):
        c.button(f"KL {g}", key=f"s{g}", help=f"Sample X-ray graded KL {g} ({n})", on_click=pick_sample, args=(g,), width="stretch",
                 type="primary" if ss.sample == g else "secondary")
with right:
    st.markdown("""<div class='card'><h4>How it works</h4>
      <div class='step'><div class='num'>1</div><div><div class='t'>Enhance</div>
        <div class='d'>Grayscale, resize to 224×224 and CLAHE to sharpen bone edges and joint space.</div></div></div>
      <div class='step'><div class='num'>2</div><div><div class='t'>Classify</div>
        <div class='d'>A fine-tuned CNN outputs a probability for each KL grade 0–4.</div></div></div>
      <div class='step' style='margin-bottom:0'><div class='num'>3</div><div><div class='t'>Explain</div>
        <div class='d'>Grad-CAM shows which regions of the knee drove the decision.</div></div></div>
    </div>""", unsafe_allow_html=True)

if uploaded is not None:
    file_bytes, source = uploaded.getvalue(), html.escape(uploaded.name)
elif ss.sample is not None:
    path = os.path.join(SAMPLE_DIR, SAMPLES[ss.sample])
    file_bytes, source = open(path, "rb").read(), f"Sample X-ray (true grade: KL {ss.sample})"
else:
    file_bytes = None

rejected = False
if file_bytes is not None:
    try:
        gray, rgb = preprocess(file_bytes, info)
    except ValueError as e:
        st.error(f"⚠️ {e}")
        file_bytes, rejected = None, True
if file_bytes is not None:
    key = hash(file_bytes)
    if ss.get("check_key") != key:
        ss.check_key, ss.check_out = key, check_knee_xray(file_bytes, parts, info)
    check, why_not, ood_score = ss.check_out
    is_knee = check != "reject"
    if not is_knee and ss.get("force_key") != key:
        rejected = True
        thumb = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR)
        thumb = cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)
        a, b = st.columns([1, 2.6], gap="large")
        a.image(thumb, caption="Your upload", width="stretch")
        b.markdown(f"""<div class='reject'><div class='rj-ic'>🚫</div>
          <h3>This doesn't look like a knee X-ray</h3>
          <p>The model was not run because {why_not}.
          Grading an unrelated picture would give a <b>meaningless KL grade</b>.</p>
          <div class='rj-tips'><b>Please upload:</b> a front-view (AP/PA) X-ray of a single knee,
          as a PNG or JPG, ideally cropped around the joint. Or try one of the sample buttons above.</div>
          </div>""", unsafe_allow_html=True)
        if ood_score is not None:
            b.markdown(f"<div class='muted' style='margin-top:6px'>Knee X-ray similarity check: distance "
                       f"<b>{ood_score:.1f}</b> (knee X-rays usually score below "
                       f"<b>{parts['ood']['warn']:.0f}</b>; above <b>{parts['ood']['reject']:.0f}</b> is rejected)</div>", unsafe_allow_html=True)
        def _force(k=key):
            ss.force_key = k
        b.button("It is a knee X-ray, analyse anyway", on_click=_force)
        st.toast("Not a knee X-ray, grading skipped", icon="🚫")

if file_bytes is None and not rejected:
    st.write("")
    st.info("👆 Upload an X-ray or pick a sample to see the prediction.")
elif file_bytes is not None and not rejected:
    original = cv2.resize(cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_GRAYSCALE),
                          (info["img_size"],) * 2, interpolation=cv2.INTER_AREA)

    if ss.get("last_key") != key:              # animate the pipeline only for a new image
        with st.status("Analysing the X-ray...", expanded=True) as status:
            st.write("🔍 Verified: this looks like a knee X-ray" if is_knee else "⚠️ Similarity check failed, analysing anyway on request")
            st.write("✨ Enhancing contrast with CLAHE...")
            time.sleep(0.4)
            st.write(f"🧠 Running {info['model_name']}...")
            probs, cam = predict_with_cam(parts, rgb, info["img_size"])
            st.write("🔥 Computing the Grad-CAM heatmap...")
            time.sleep(0.3)
            status.update(label="Analysis complete", state="complete", expanded=False)
        ss.last_key, ss.last_out = key, (probs, cam)
        st.toast("Analysis complete", icon="✅")
    else:
        probs, cam = ss.last_out
    order = np.argsort(probs)[::-1]
    grade, conf = str(int(order[0])), float(probs[order[0]])
    colour = GRADE_COLOURS[grade]
    tenths = int(round(1000 * conf))             # confidence in tenths of a percent, e.g. 945 -> 94.5%
    headline = "Normal knee (no osteoarthritis)" if grade == "0" else f"{CLASSES[grade]} osteoarthritis"
    level, lv_bg, lv_fg = (("High confidence", "#e7f6ea", "#1d7a2e") if conf >= 0.75 else
                           ("Medium confidence", "#fff4e0", "#9a5b00") if conf >= 0.5 else
                           ("Low confidence", "#fdeaea", "#b42323"))

    scale = "".join(
        f"<div class='seg{' on' if g == grade else ''}' style='color:{GRADE_COLOURS[g]};--pc:{GRADE_COLOURS[g]}88'>"
        f"<div class='bar' style='background:{GRADE_COLOURS[g]}'></div><div class='lab'>KL {g} · {n}</div></div>"
        for g, n in CLASSES.items())
    st.markdown(f"""
    <div class='result' style='border-top:6px solid {colour}'>
      <div class='res-row'>
        <div class='badge' style='background:{colour};color:{text_on(colour)};--pc:{colour}88'><div class='l'>KL</div><div class='n'>{grade}</div></div>
        <div class='res-text'><div class='k'>Predicted grade · {source}</div>
          <h2 style='color:{colour}'>{headline}</h2><p>{info['descriptions'][grade]}</p></div>
        <div class='conf'><div class='muted'>Confidence</div><div class='v' title='{tenths / 10:.1f}%' aria-label='{tenths / 10:.1f}%'><span class='count' style='--target:{tenths // 10}'></span>.{tenths % 10}%</div>
          <span class='c' style='background:{lv_bg};color:{lv_fg}'>{level}</span></div>
      </div>
      <div class='scale'>{scale}</div>
    </div>""", unsafe_allow_html=True)

    if check == "warn":
        st.warning("This X-ray looks somewhat different from the knee X-rays the model was trained on "
                   "(different view, crop, zoom or image quality), so treat this grade with extra caution.")
    second = str(int(order[1]))
    if conf < 0.5 or probs[order[1]] > 0.3:
        st.warning(f"The model is between **KL {grade} ({CLASSES[grade]})** and **KL {second} ({CLASSES[second]})** "
                   f"({100*conf:.0f}% vs {100*probs[order[1]]:.0f}%). Borderline cases like this should be reviewed by a specialist.")
    if ss.sample is not None and uploaded is None:
        ok = ss.sample == grade
        st.markdown(f"<div class='muted'>{'✅' if ok else '❌'} Ground truth for this sample is <b>KL {ss.sample}</b>"
                    f"{' (correct)' if ok else ''}.</div>", unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["🔥 Grad-CAM explanation", "📊 Grade probabilities", "🩻 Original vs enhanced"])
    with t1:
        a, b, c = st.columns([1, 1, 0.9], gap="large")
        with c:
            alpha = st.slider("Heatmap strength", 0.0, 0.8, 0.4, 0.05)
            st.markdown("""<div class='card'><h4>How to read this</h4>
              <div class='step'><div class='num' style='background:#fdeaea;color:#b42323'>●</div><div>
                <div class='t'>Red / yellow</div><div class='d'>Regions that pushed the model most towards this grade.</div></div></div>
              <div class='step' style='margin-bottom:0'><div class='num'>●</div><div>
                <div class='t'>Blue</div><div class='d'>Regions that had little influence.</div></div></div>
              <div class='muted' style='margin-top:12px'>A trustworthy prediction focuses on the
                <b>joint space</b> and bone margins, where narrowing and osteophytes appear.</div></div>""",
                        unsafe_allow_html=True)
        heat = overlay(gray, cam, alpha)
        a.image(gray, caption="Enhanced X-ray (model input)", width="stretch", clamp=True)
        b.image(heat, caption="Grad-CAM heatmap", width="stretch")
        c.download_button("⬇️ Download heatmap", to_png(heat), file_name=f"gradcam_KL{grade}.png",
                          mime="image/png", width="stretch")
    with t3:
        def b64(img):
            return base64.b64encode(cv2.imencode(".png", img)[1].tobytes()).decode()
        st.markdown("<div class='muted' style='margin-bottom:8px'>Drag the handle to compare the original X-ray "
                    "with the CLAHE-enhanced version the model sees.</div>", unsafe_allow_html=True)
        components.html(f"""
        <style>
          .cmp {{ position:relative; width:440px; max-width:100%; aspect-ratio:1; border-radius:14px; overflow:hidden;
                 user-select:none; cursor:ew-resize; box-shadow:0 6px 20px rgba(16,24,40,.12); font-family:sans-serif; }}
          .cmp img {{ position:absolute; inset:0; width:100%; height:100%; object-fit:cover; pointer-events:none; }}
          .cmp .top {{ clip-path: inset(0 50% 0 0); }}
          .cmp .line {{ position:absolute; top:0; bottom:0; left:50%; width:3px; background:#fff; transform:translateX(-50%); }}
          .cmp .knob {{ position:absolute; top:50%; left:50%; width:42px; height:42px; border-radius:50%; background:#fff;
                 transform:translate(-50%,-50%); box-shadow:0 2px 10px rgba(0,0,0,.3); display:flex; align-items:center;
                 justify-content:center; color:#1b64be; font-weight:700; font-size:16px; }}
          .cmp .tag {{ position:absolute; top:12px; padding:4px 10px; border-radius:999px; background:rgba(0,0,0,.55);
                 color:#fff; font-size:12px; }}
        </style>
        <div class="cmp" id="cmp">
          <img src="data:image/png;base64,{b64(gray)}">
          <img class="top" id="top" src="data:image/png;base64,{b64(original)}">
          <div class="line" id="line"></div><div class="knob" id="knob">⇆</div>
          <span class="tag" style="left:12px">Original</span><span class="tag" style="right:12px">CLAHE</span>
        </div>
        <script>
          const c=document.getElementById('cmp'), t=document.getElementById('top'),
                l=document.getElementById('line'), k=document.getElementById('knob');
          let drag=false;
          function set(x){{ const r=c.getBoundingClientRect(); let p=Math.min(Math.max((x-r.left)/r.width,0),1)*100;
            t.style.clipPath=`inset(0 ${{100-p}}% 0 0)`; l.style.left=k.style.left=p+'%'; }}
          c.addEventListener('pointerdown',e=>{{drag=true; set(e.clientX);}});
          window.addEventListener('pointerup',()=>drag=false);
          window.addEventListener('pointermove',e=>{{ if(drag) set(e.clientX); }});
          // small intro animation so users notice it is draggable
          let p=50, d=1, n=0; c.addEventListener('pointerdown',()=>clearInterval(iv)); const iv=setInterval(()=>{{ p+=d*1.2; if(p>68||p<32){{d*=-1;n++;}}
            const r=c.getBoundingClientRect(); set(r.left+r.width*p/100); if(n>=3&&Math.abs(p-50)<1.3){{clearInterval(iv);}} }},16);
        </script>""", height=470)
    with t2:
        rows = "".join(
            f"<div class='prow{' top' if g == grade else ''}'><div class='name'>KL {g} · {n}</div>"
            f"<div class='track'><div class='fill' style='width:{max(100*probs[int(g)],0.5):.1f}%;background:{GRADE_COLOURS[g]}'></div></div>"
            f"<div class='val'>{100*probs[int(g)]:.1f}%</div></div>" for g, n in CLASSES.items())
        st.markdown(f"<div class='card'>{rows}<div class='muted' style='margin-top:10px'>"
                    "Probabilities from the softmax output; they add up to 100%.</div></div>", unsafe_allow_html=True)
# ---------------------------------------------------------------- why this project
st.markdown("""
<div class='why' id='why'>
<div class='eyebrow rv'>💡 Why we chose this problem</div>
<h2 class='rv'>A common disease where the right grade decides the right treatment</h2>
<p class='lead rv'>Knee osteoarthritis is one of the most common reasons older adults live with joint pain, stiffness and
difficulty walking, and the number of patients keeps rising as people live longer. Doctors decide the treatment
from the <b>KL grade</b> seen on the X-ray, but grading by eye is slow and two specialists often disagree on
neighbouring grades, especially in the early stages. A fast, consistent and explainable second opinion can help
every patient get the <b>right grade, and with it the right treatment, at the right time</b>.</p>
<div class='stats'>
<div class='stat'><div class='big'><span class='cnt' style='--target:595'></span>M</div>
<div class='lbl'>people worldwide had osteoarthritis in 2020, about 1 in 13 people</div></div>
<div class='stat'><div class='big'>#1</div>
<div class='lbl'>The knee is the most commonly affected joint</div></div>
<div class='stat'><div class='big'>+<span class='cnt' style='--target:75'></span>%</div>
<div class='lbl'>projected rise in knee osteoarthritis cases by 2050 (vs 2020)</div></div>
</div>
<div class='flow'>
<div class='fstep'><span class='ic'>🩻</span>Knee X-ray<small>taken at the clinic</small></div>
<div class='farrow'>➜</div>
<div class='fstep'><span class='ic'>🎯</span>Correct KL grade<small>consistent &amp; explainable</small></div>
<div class='farrow'>➜</div>
<div class='fstep'><span class='ic'>💊</span>Right treatment<small>matched to the stage</small></div>
<div class='farrow'>➜</div>
<div class='fstep'><span class='ic'>🚶</span>Better mobility<small>less pain, slower damage</small></div>
</div>
<div class='versus'>
<div class='vcard vgood'><h4>✅ Benefits of a correct grade</h4><ul>
<li><b>Early grades (1–2):</b> exercise, weight control and physiotherapy can start early and slow the disease.</li>
<li><b>Moderate grade (3):</b> pain medicines, injections or knee braces are planned at the right time.</li>
<li><b>Severe grade (4):</b> surgery such as knee replacement can be considered without delay.</li>
<li>Progress can be <b>tracked</b> by comparing grades across follow-up X-rays.</li>
</ul></div>
<div class='vcard vbad'><h4>❌ Harm of a wrong grade</h4><ul>
<li><b>Under-grading:</b> the disease looks milder than it is, treatment is delayed and joint damage keeps growing.</li>
<li><b>Over-grading:</b> needless worry, extra cost and stronger medicines or procedures than required.</li>
<li><b>Inconsistent grading</b> between doctors makes follow-up comparisons unreliable.</li>
<li>Missing the early stage loses the window where <b>simple lifestyle changes</b> help the most.</li>
</ul></div>
</div>
<div class='src'>Figures: GBD 2021 Osteoarthritis Collaborators, <i>The Lancet Rheumatology</i> (2023).
Treatment examples are general; the final decision always rests with a doctor.</div>
</div>
""", unsafe_allow_html=True)

st.markdown("<div class='foot'>⚠️ Research prototype for decision support only. "
            "It does not replace a diagnosis by a qualified doctor.</div>", unsafe_allow_html=True)
