"""Things both pages of the app share: the model (loaded once for the whole app), colours and small helpers."""
import base64
import os

import cv2
import streamlit as st

from knee_engine import KneeEngine

GRADE_COLOURS = {"0": "#2e7d32", "1": "#9e9d24", "2": "#f9a825", "3": "#ef6c00", "4": "#c62828"}
IMPLANT_COLOUR = "#455a64"
_ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
STYLE = open(os.path.join(_ASSETS, "style.css"), encoding="utf-8").read()
DARK = open(os.path.join(_ASSETS, "dark.css"), encoding="utf-8").read()


def theme_toggle():
    """Light / dark switch at the top right of every page. The animated knee + scanning background stays;
    only the colours change. The choice is kept while moving between the two pages."""
    ss = st.session_state
    ss.setdefault("dark_mode", False)
    right = st.container(horizontal=True, horizontal_alignment="right", key="theme_row")
    right.toggle("🌙 Dark", value=ss.dark_mode, key="dark_toggle",
                 on_change=lambda: ss.update(dark_mode=ss.dark_toggle), help="Switch between light and dark colours")
    if ss.dark_mode:
        st.markdown(f"<style>{DARK}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the model (first time only)...")
def load_engine():
    # Streamlit calls keras.backend.clear_session() before EVERY rerun (meant for apps that rebuild models).
    # Our model is built once and cached, so that call only wastes ~0.4 s per click and throws away the
    # compiled TensorFlow graphs, which then have to be traced again. Turn it off for this app.
    try:
        import keras
        keras.backend.clear_session = lambda *args, **kwargs: None
    except Exception:
        pass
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


def gauge_svg(severity, colour):
    """Speedometer for the severity score (0 = normal ... 4 = severe). The needle swings in on load."""
    import math
    cx, cy, r = 100, 96, 74
    arcs = ""
    for g in range(5):
        a0, a1 = math.pi * (1 - g / 5) - 0.02, math.pi * (1 - (g + 1) / 5) + 0.02
        x0, y0 = cx + r * math.cos(a0), cy - r * math.sin(a0)
        x1, y1 = cx + r * math.cos(a1), cy - r * math.sin(a1)
        arcs += (f"<path d='M{x0:.1f},{y0:.1f} A{r},{r} 0 0 1 {x1:.1f},{y1:.1f}' stroke='{GRADE_COLOURS[str(g)]}' "
                 f"stroke-width='16' fill='none' class='g-arc' style='animation-delay:{0.08 * g:.2f}s'/>")
        am = math.pi * (1 - (g + 0.5) / 5)
        arcs += (f"<text x='{cx + (r - 24) * math.cos(am):.1f}' y='{cy - (r - 24) * math.sin(am) + 4:.1f}' "
                 f"text-anchor='middle' class='g-num'>{g}</text>")
    angle = -90 + 180 * min(max(severity, 0), 4) / 4
    return (f"<svg viewBox='0 0 200 118' class='gauge' xmlns='http://www.w3.org/2000/svg'>{arcs}"
            f"<g class='g-needle' style='--a:{angle:.1f}deg'>"
            f"<line x1='{cx}' y1='{cy}' x2='{cx}' y2='{cy - r + 6}' stroke='{colour}' stroke-width='5' stroke-linecap='round'/>"
            f"</g><circle cx='{cx}' cy='{cy}' r='9' class='g-hub' fill='{colour}'/>"
            f"<text x='{cx}' y='116' text-anchor='middle' class='g-val'>{severity:.1f} / 4</text></svg>")
