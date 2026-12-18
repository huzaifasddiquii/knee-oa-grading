"""Things both pages of the app share: the model (loaded once for the whole app), colours and small helpers."""
import base64
import os

import cv2
import streamlit as st

from knee_engine import KneeEngine

GRADE_COLOURS = {"0": "#2e7d32", "1": "#9e9d24", "2": "#f9a825", "3": "#ef6c00", "4": "#c62828"}
IMPLANT_COLOUR = "#455a64"
STYLE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "style.css"), encoding="utf-8").read()


@st.cache_resource(show_spinner="Loading the model (first time only)...")
def load_engine():
    return KneeEngine()


def to_png(img):
    ok, buf = cv2.imencode(".png", img[:, :, ::-1] if img.ndim == 3 else img)
    return buf.tobytes()


def b64(img):
    return base64.b64encode(to_png(img)).decode()


def text_on(colour):
    return "#191919" if colour in ("#f9a825", "#9e9d24") else "#ffffff"


def knee_side_for(knee, mode, patient_side):
    """Which knee (Right / Left) this is: for two knees in one X-ray the radiology convention puts the
    patient's right knee on the left of the image; for one knee use what the user entered."""
    if mode == "bilateral":
        return "Right" if "left of the image" in knee["label"] else "Left"
    return patient_side if patient_side in ("Right", "Left") else None
