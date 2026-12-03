"""
Knee Osteoarthritis Detection - Streamlit web application
Upload a knee X-ray -> knee check -> KL grade (0-4) with calibrated confidence, Grad-CAM heatmap and a PDF report.
Run locally with:  python -m streamlit run app.py
The model / image logic lives in knee_engine.py (unit-tested in tests/); the PDF is built in report.py.
"""
import base64
import html
import os
import time

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from knee_engine import APP_DIR, KneeEngine
from report import build_report

GRADE_COLOURS = {"0": "#2e7d32", "1": "#9e9d24", "2": "#f9a825", "3": "#ef6c00", "4": "#c62828"}
SAMPLE_DIR = os.path.join(APP_DIR, "samples")

st.set_page_config(page_title="Knee OA Grading · AI X-ray Analysis", page_icon="🦴", layout="wide",
                   initial_sidebar_state="expanded")


@st.cache_resource(show_spinner="Loading the model (first time only)...")
def load_engine():
    return KneeEngine()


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

/* ---------- performance section ---------- */
.stats.six { grid-template-columns: repeat(6, 1fr); }
.stats.six .big { font-size: 1.6rem; }
.delta { display: inline-block; margin-left: 4px; padding: 1px 7px; border-radius: 999px; font-size: .75rem; font-weight: 700; }
.delta.up { background: #e7f6ea; color: #1d7a2e; } .delta.down { background: #fdeaea; color: #b42323; }
.perf-grid { display: grid; grid-template-columns: 1.1fr 1.2fr 1fr; gap: 16px; margin-top: 16px; }
.cm { display: grid; grid-template-columns: 48px repeat(5, 1fr); gap: 4px; }
.cm-lab { font-size: .78rem; color: #666; display: flex; align-items: center; justify-content: center; font-weight: 600; }
.cm-cell { border-radius: 8px; padding: 8px 2px; text-align: center; line-height: 1.15; transition: transform .2s; }
.cm-cell:hover { transform: scale(1.08); }
.cm-cell b { display: block; font-size: .95rem; } .cm-cell span { font-size: .7rem; opacity: .85; }
.rel-row { display: flex; align-items: center; gap: 8px; margin: 7px 0; }
.rel-bin { flex: 0 0 64px; font-size: .8rem; color: #444; }
.rel-bars { flex: 1; display: flex; flex-direction: column; gap: 3px; }
.rel-bar { height: 13px; border-radius: 6px; position: relative; transform-origin: left; animation: grow 1s cubic-bezier(.2,.8,.2,1) both; }
.rel-bar span { position: absolute; left: 6px; top: -1px; font-size: .68rem; color: #fff; white-space: nowrap; }
.rel-bar.rb-conf { background: #84b9f3; } .rel-bar.rb-acc { background: #1b64be; }
.rel-n { flex: 0 0 34px; text-align: right; font-size: .75rem; color: #888; }
.legend { display: flex; gap: 14px; flex-wrap: wrap; margin-top: 10px; font-size: .8rem; color: #444; }
.legend i { display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 5px; vertical-align: -1px; }
.perf .prow .name { flex-basis: 108px; font-size: .85rem; } .perf .prow .val { flex-basis: 40px; } .perf .prow .track { min-width: 60px; }
@media (max-width: 1100px) { .perf-grid { grid-template-columns: 1fr; } .stats.six { grid-template-columns: repeat(3, 1fr); } }

/* ---------- grade range line ---------- */
.range { margin-top: 14px; padding: 10px 14px; background: #f3f8ff; border-radius: 10px; color: #1b3f73; font-size: .95rem;
         animation: fadeUp .6s ease .5s both; }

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

engine = load_engine()
info = engine.info
PERF = engine.performance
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


def b64(img):
    return base64.b64encode(to_png(img)).decode()


def confidence_level(conf):
    return (("High confidence", "#e7f6ea", "#1d7a2e") if conf >= 0.75 else
            ("Moderate confidence", "#fff4e0", "#9a5b00") if conf >= 0.5 else
            ("Borderline grade", "#fdeaea", "#b42323"))


def grade_range(probs, grade):
    """Neighbouring-grade range: (lowest grade, highest grade, probability that the true grade is in it)."""
    g = int(grade)
    lo, hi = max(0, g - 1), min(4, g + 1)
    return lo, hi, float(probs[lo:hi + 1].sum())


T_ = PERF["test"] if PERF else None
M = dict(qwk=f"{T_['qwk']:.3f}" if T_ else "0.842", acc=f"{100 * T_['accuracy']:.1f}%" if T_ else "68.2%",
         f1=f"{T_['macro_f1']:.3f}" if T_ else "0.700", one=f"{100 * T_['errors_one_off']:.0f}%" if T_ else "87%",
         n=f"{T_['n']:,}" if T_ else "1,656")


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("<div class='side-title'>🦴 Knee OA Grader</div>"
                "<div class='muted'>AI-assisted Kellgren–Lawrence grading</div>", unsafe_allow_html=True)
    st.markdown("##### Model performance (test set)")
    st.markdown(f"""<div class='mgrid'>
      <div class='mbox'><div class='v'>{M['qwk']}</div><div class='k'>QWK (main metric)</div></div>
      <div class='mbox'><div class='v'>{M['acc']}</div><div class='k'>Accuracy</div></div>
      <div class='mbox'><div class='v'>{M['f1']}</div><div class='k'>Macro F1</div></div>
      <div class='mbox'><div class='v'>{M['one']}</div><div class='k'>Errors only ±1 grade</div></div>
    </div><div class='muted'>{info['model_name']} + flip TTA · {M['n']} unseen X-rays ·
    <a href='#perf' target='_self'>details ↓</a></div>""", unsafe_allow_html=True)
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
    <span class='chip'>🎯 QWK <b>{M['qwk']}</b></span>
    <span class='chip'>✨ CLAHE enhancement</span>
    <span class='chip'>🔥 Explainable AI</span>
    <a class='chip' href='#perf' target='_self' style='text-decoration:none'>📈 Model performance ↓</a>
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
        <div class='d'>Checks it is a knee X-ray, finds the knee(s), then grayscale, 224×224 and CLAHE to sharpen the joint space.</div></div></div>
      <div class='step'><div class='num'>2</div><div><div class='t'>Classify</div>
        <div class='d'>A fine-tuned CNN (plus a mirrored copy) gives a calibrated probability for each KL grade 0–4.</div></div></div>
      <div class='step' style='margin-bottom:0'><div class='num'>3</div><div><div class='t'>Explain</div>
        <div class='d'>Grad-CAM shows which regions drove the decision; download everything as a PDF report.</div></div></div>
    </div>""", unsafe_allow_html=True)

# ---------------------------------------------------------------- analysis
if uploaded is not None:
    file_bytes, source = uploaded.getvalue(), html.escape(uploaded.name)
elif ss.sample is not None:
    path = os.path.join(SAMPLE_DIR, SAMPLES[ss.sample])
    file_bytes, source = open(path, "rb").read(), f"Sample X-ray (true grade: KL {ss.sample})"
else:
    file_bytes = None

result, fresh, bad_file = None, False, False
if file_bytes is not None:
    key = hash(file_bytes)
    force = ss.get("force_key") == key
    try:
        if ss.get("an_key") != (key, force):          # run (and animate) only for a new image
            with st.status("Analysing the X-ray...", expanded=True) as status:
                st.write("🔍 Checking that this is a knee X-ray and locating the knee(s)...")
                result = engine.analyse(file_bytes, force=force)
                if not result["knees"]:
                    status.update(label="Not a knee X-ray, grading skipped", state="error", expanded=False)
                else:
                    if result["mode"] == "bilateral":
                        st.write("🦵🦵 Found two knees, grading each one separately")
                    elif result["mode"] == "crop":
                        st.write("✂️ Auto-cropped the image around the knee joint")
                    st.write("✨ Enhanced contrast with CLAHE")
                    time.sleep(0.3)
                    st.write(f"🧠 Ran {info['model_name']} on the X-ray and its mirror image (test-time augmentation)")
                    time.sleep(0.3)
                    st.write("🔥 Computed the Grad-CAM heatmap")
                    status.update(label="Analysis complete", state="complete", expanded=False)
            ss.an_key, ss.an_out, fresh = (key, force), result, True
        else:
            result = ss.an_out
    except ValueError as e:
        st.error(f"⚠️ {e}")
        result, file_bytes, bad_file = None, None, True

if file_bytes is None and not bad_file:
    st.write("")
    st.info("👆 Upload an X-ray or pick a sample to see the prediction.")

elif result is not None and not result["knees"]:
    # ------------------------------------------------------------ not a knee X-ray
    thumb = cv2.cvtColor(cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    a, b = st.columns([1, 2.6], gap="large")
    a.image(thumb, caption="Your upload", width="stretch")
    b.markdown(f"""<div class='reject'><div class='rj-ic'>🚫</div>
      <h3>This doesn't look like a knee X-ray</h3>
      <p>The model was not run because {result['reason']}.
      Grading an unrelated picture would give a <b>meaningless KL grade</b>.</p>
      <div class='rj-tips'><b>Please upload:</b> a front-view (AP/PA) X-ray of one or both knees,
      as a PNG or JPG. Wider leg X-rays are fine; the app finds the knee joint itself. Or try a sample above.</div>
      </div>""", unsafe_allow_html=True)
    if result["whole_score"] is not None and engine.ood:
        b.markdown(f"<div class='muted' style='margin-top:6px'>Knee X-ray similarity check: distance "
                   f"<b>{result['whole_score']:.1f}</b> (knee X-rays usually score below "
                   f"<b>{engine.ood['warn']:.0f}</b>; above <b>{engine.ood['reject']:.0f}</b> is rejected)</div>",
                   unsafe_allow_html=True)

    def _force(k=key):
        ss.force_key = k
    b.button("It is a knee X-ray, analyse anyway", on_click=_force)
    if fresh:
        st.toast("Not a knee X-ray, grading skipped", icon="🚫")

elif result is not None:
    knees = result["knees"]
    multi = len(knees) > 1

    # ------------------------------------------------------------ where the knee(s) were found
    if result["mode"] in ("crop", "bilateral"):
        full = cv2.cvtColor(result["gray"], cv2.COLOR_GRAY2RGB)
        t = max(2, int(min(full.shape[:2]) / 150))
        for i, k in enumerate(knees):
            x, y, w, h = k["box"]
            cv2.rectangle(full, (x, y), (x + w, y + h), (51, 140, 237), t)
            cv2.putText(full, f"#{i + 1}", (x + 3 * t, y + 12 * t), cv2.FONT_HERSHEY_SIMPLEX, t / 2.2, (51, 140, 237), t)
        a, b = st.columns([1, 2.2], gap="large")
        a.image(full, caption="Where the app looked", width="stretch")
        msg = ("Two knees were found in this X-ray, so each one is graded <b>separately</b> below. "
               "In radiology the patient's <b>right</b> knee is usually shown on the <b>left</b> of the image."
               if multi else
               "The upload was larger than a knee close-up, so the app <b>automatically cropped</b> the knee joint "
               "(blue box) before grading, the same framing the model was trained on.")
        b.markdown(f"<div class='card'><h4>🔎 Knee joint located automatically</h4><div class='muted' "
                   f"style='font-size:1rem;color:#333'>{msg}</div></div>", unsafe_allow_html=True)

    report_items = []
    for i, k in enumerate(knees):
        probs = k["probs"]
        order = np.argsort(probs)[::-1]
        grade, conf = str(int(order[0])), float(probs[order[0]])
        colour = GRADE_COLOURS[grade]
        tenths = int(round(1000 * conf))             # confidence in tenths of a percent, e.g. 945 -> 94.5%
        severity = float(probs @ np.arange(5))
        level, lv_bg, lv_fg = confidence_level(conf)
        r_lo, r_hi, r_p = grade_range(probs, grade)
        range_text = f"{100 * r_p:.1f}% sure the grade is between KL {r_lo} and KL {r_hi}"
        headline = "Normal knee (no osteoarthritis)" if grade == "0" else f"{CLASSES[grade]} osteoarthritis"
        label = f"#{i + 1} · {k['label']}" if multi else source
        scale = "".join(
            f"<div class='seg{' on' if g == grade else ''}' style='color:{GRADE_COLOURS[g]};--pc:{GRADE_COLOURS[g]}88'>"
            f"<div class='bar' style='background:{GRADE_COLOURS[g]}'></div><div class='lab'>KL {g} · {n}</div></div>"
            for g, n in CLASSES.items())
        st.markdown(f"""
        <div class='result' style='border-top:6px solid {colour}'>
          <div class='res-row'>
            <div class='badge' style='background:{colour};color:{text_on(colour)};--pc:{colour}88'><div class='l'>KL</div><div class='n'>{grade}</div></div>
            <div class='res-text'><div class='k'>Predicted grade · {label}</div>
              <h2 style='color:{colour}'>{headline}</h2><p>{info['descriptions'][grade]}</p></div>
            <div class='conf'><div class='muted'>Confidence</div>
              <div class='v' title='{tenths / 10:.1f}%' aria-label='{tenths / 10:.1f}%'><span class='count' style='--target:{tenths // 10}'></span>.{tenths % 10}%</div>
              <span class='c' style='background:{lv_bg};color:{lv_fg}'>{level}</span>
              <div class='muted' style='margin-top:6px' title='Probability-weighted average grade'>Severity score <b>{severity:.1f}</b> / 4</div></div>
          </div>
          <div class='scale'>{scale}</div>
          <div class='range'>🎯 <b>{range_text}</b> <span class='muted'>(the exact grade above, give or take one grade;
          true for {T_["within_one"] * 100 if T_ else 96:.0f}% of the {M['n']} test X-rays)</span></div>
        </div>""", unsafe_allow_html=True)

        if k["status"] == "reject":
            st.warning("You chose to analyse this image although it did not pass the knee X-ray check, "
                       "so this grade may be meaningless.")
        elif k["status"] == "warn":
            st.warning("This X-ray looks somewhat different from the knee X-rays the model was trained on "
                       "(different view, crop, zoom or image quality), so treat this grade with extra caution.")
        second = str(int(order[1]))
        if conf < 0.5 or probs[order[1]] > 0.3:
            pair = sorted([int(grade), int(second)])
            same_plan = pair == [0, 1]
            note = ("Both mean no or only very early osteoarthritis, so the care advice is the same."
                    if same_plan else
                    "These are neighbouring grades on the scale; a doctor can confirm which one fits best."
                    if abs(pair[0] - pair[1]) == 1 else
                    "A doctor should take a second look at this X-ray.")
            st.info(f"ℹ️ **Between KL {grade} ({CLASSES[grade]}) and KL {second} ({CLASSES[second]})**: "
                    f"the model sees signs of both ({100*conf:.0f}% vs {100*probs[order[1]]:.0f}%). "
                    f"Neighbouring grades can be hard to separate, even for radiologists. {note}")
        if ss.sample is not None and uploaded is None and not multi:
            ok = ss.sample == grade
            st.markdown(f"<div class='muted'>{'✅' if ok else '❌'} Ground truth for this sample is <b>KL {ss.sample}</b>"
                        f"{' (correct)' if ok else ''}.</div>", unsafe_allow_html=True)

        t1, t2, t3 = st.tabs(["🔥 Grad-CAM explanation", "📊 Grade probabilities", "🩻 Original vs enhanced"])
        with t1:
            a, b, c = st.columns([1, 1, 0.9], gap="large")
            with c:
                alpha = st.slider("Heatmap strength", 0.0, 0.8, 0.4, 0.05, key=f"alpha_{i}")
                st.markdown("""<div class='card'><h4>How to read this</h4>
                  <div class='step'><div class='num' style='background:#fdeaea;color:#b42323'>●</div><div>
                    <div class='t'>Red / yellow</div><div class='d'>Regions that pushed the model most towards this grade.</div></div></div>
                  <div class='step' style='margin-bottom:0'><div class='num'>●</div><div>
                    <div class='t'>Blue</div><div class='d'>Regions that had little influence.</div></div></div>
                  <div class='muted' style='margin-top:12px'>A trustworthy prediction focuses on the
                    <b>joint space</b> and bone margins, where narrowing and osteophytes appear.</div></div>""",
                            unsafe_allow_html=True)
            heat = engine.overlay(k["gray"], k["cam"], alpha)
            a.image(k["gray"], caption="Enhanced X-ray (model input)", width="stretch", clamp=True)
            b.image(heat, caption="Grad-CAM heatmap", width="stretch")
            c.download_button("⬇️ Download heatmap", to_png(heat), file_name=f"gradcam_knee{i + 1}_KL{grade}.png",
                              mime="image/png", width="stretch", key=f"dl_heat_{i}")
        with t2:
            rows = "".join(
                f"<div class='prow{' top' if g == grade else ''}'><div class='name'>KL {g} · {n}</div>"
                f"<div class='track'><div class='fill' style='width:{max(100*probs[int(g)],0.5):.1f}%;background:{GRADE_COLOURS[g]}'></div></div>"
                f"<div class='val'>{100*probs[int(g)]:.1f}%</div></div>" for g, n in CLASSES.items())
            st.markdown(f"<div class='card'>{rows}<div class='muted' style='margin-top:10px'>"
                        "Calibrated probabilities (average of the X-ray and its mirror image, temperature-scaled "
                        "on the validation set); they add up to 100%.</div></div>", unsafe_allow_html=True)
        with t3:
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
              <img src="data:image/png;base64,{b64(k['gray'])}">
              <img class="top" id="top" src="data:image/png;base64,{b64(k['original'])}">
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
              let p=50, d=1, n=0; c.addEventListener('pointerdown',()=>clearInterval(iv)); const iv=setInterval(()=>{{ p+=d*1.2; if(p>68||p<32){{d*=-1;n++;}}
                const r=c.getBoundingClientRect(); set(r.left+r.width*p/100); if(n>=3&&Math.abs(p-50)<1.3){{clearInterval(iv);}} }},16);
            </script>""", height=470)

        report_items.append(dict(label=k["label"], grade=grade, probs=probs, gray=k["gray"],
                                 heat=engine.overlay(k["gray"], k["cam"], 0.4), severity=severity,
                                 confidence_level=level, range_text=range_text))

    # ------------------------------------------------------------ PDF report
    if ss.get("pdf_key") != ss.an_key:
        notes = {"crop": "The knee joint was cropped automatically from a larger image before grading.",
                 "bilateral": "Two knees were found; each knee has its own page."}
        check_note = notes.get(result["mode"], "")
        if result["status"] == "warn":
            check_note += " The image looks somewhat different from the training X-rays; interpret with caution."
        if result["status"] == "reject":
            check_note += " The image did not pass the knee X-ray check and was graded on request only."
        ss.pdf_bytes = build_report(report_items, CLASSES, info["descriptions"],
                                    html.unescape(source), PERF, check_note.strip())
        ss.pdf_key = ss.an_key
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    pc1, pc2 = st.columns([1, 2.2])
    pc1.download_button("📄 Download PDF report", ss.pdf_bytes, file_name="knee_xray_report.pdf",
                        mime="application/pdf", type="primary", width="stretch", key="dl_pdf")
    pc2.markdown("<div class='muted' style='padding-top:8px'>For each knee: the AI result (grade, confidence, "
                 "X-ray, Grad-CAM) plus a <b>care guide</b> for that grade: what it means, what to do, what to eat, "
                 "exercise and what to avoid.</div>", unsafe_allow_html=True)
    if fresh:
        st.toast("Analysis complete", icon="✅")

# ---------------------------------------------------------------- model performance
if PERF:
    T = PERF["test"]
    NT = PERF["test_no_tta"]
    cm = np.array(T["confusion"])
    rowpct = cm / cm.sum(1, keepdims=True)
    cells = ""
    for r in range(5):
        cells += f"<div class='cm-lab'>KL {r}</div>"
        for c_ in range(5):
            v = rowpct[r, c_]
            bg = f"rgba(27,100,190,{0.08 + 0.92 * v:.2f})"
            fg = "#fff" if v > 0.45 else "#191919"
            cells += (f"<div class='cm-cell' style='background:{bg};color:{fg}' title='True KL {r}, predicted KL {c_}: "
                      f"{cm[r, c_]} X-rays'><b>{cm[r, c_]}</b><span>{100 * v:.0f}%</span></div>")
    head_row = "<div></div>" + "".join(f"<div class='cm-lab'>KL {c_}</div>" for c_ in range(5))
    rel = "".join(
        f"<div class='rel-row'><div class='rel-bin'>{b_['bin']}</div><div class='rel-bars'>"
        f"<div class='rel-bar rb-conf' style='width:{100 * b_['conf']:.0f}%'><span>said {100 * b_['conf']:.0f}%</span></div>"
        f"<div class='rel-bar rb-acc' style='width:{100 * b_['acc']:.0f}%'><span>right {100 * b_['acc']:.0f}%</span></div>"
        f"</div><div class='rel-n'>{b_['n']}</div></div>" for b_ in T["reliability"])
    recall = "".join(
        f"<div class='prow'><div class='name'>KL {g} · {n}</div><div class='track'><div class='fill' "
        f"style='width:{100 * T['per_class_recall'][int(g)]:.0f}%;background:{GRADE_COLOURS[g]}'></div></div>"
        f"<div class='val'>{100 * T['per_class_recall'][int(g)]:.0f}%</div></div>" for g, n in CLASSES.items())

    def delta(new, old, pct=True, lower_better=False):
        d = (new - old) * (100 if pct else 1)
        good = d < 0 if lower_better else d > 0
        return f"<span class='delta {'up' if good else 'down'}'>{'+' if d > 0 else ''}{d:.1f}{' pts' if pct else ''}</span>" if pct else \
               f"<span class='delta {'up' if good else 'down'}'>{'+' if d > 0 else ''}{d:.3f}</span>"

    st.markdown(f"""
<div class='why perf' id='perf'>
<div class='eyebrow rv'>📈 Model performance</div>
<h2 class='rv'>How good is the model?</h2>
<p class='lead rv'>Measured once on <b>{T['n']:,} test X-rays</b> the model never saw during training.
<b>QWK</b> (quadratic weighted kappa) is the main metric because KL grades are ordered: calling a KL 3 knee
"KL 2" is a small mistake, calling it "KL 0" is a big one. 1.0 = perfect agreement with the radiologists' grades.</p>
<div class='stats six'>
<div class='stat'><div class='big'>{100 * T['accuracy']:.1f}%</div><div class='lbl'>Accuracy {delta(T['accuracy'], NT['accuracy'])}</div></div>
<div class='stat'><div class='big'>{T['qwk']:.3f}</div><div class='lbl'>QWK {delta(T['qwk'], NT['qwk'], pct=False)}</div></div>
<div class='stat'><div class='big'>{T['macro_f1']:.3f}</div><div class='lbl'>Macro F1 {delta(T['macro_f1'], NT['macro_f1'], pct=False)}</div></div>
<div class='stat'><div class='big'>{T['mae']:.2f}</div><div class='lbl'>Mean error in grades {delta(T['mae'], NT['mae'], pct=False, lower_better=True)}</div></div>
<div class='stat'><div class='big'>{100 * T['within_one']:.1f}%</div><div class='lbl'>Within ±1 grade</div></div>
<div class='stat'><div class='big'>{100 * T['ece']:.1f}%</div><div class='lbl'>Calibration error (ECE, lower = better)</div></div>
</div>
<div class='muted rv'>Green/red numbers show the change from adding <b>test-time augmentation</b> (averaging the X-ray and its mirror image).
Temperature scaling (T = {PERF['temperature']:.2f}) was fitted on the validation set only.</div>
<div class='perf-grid'>
<div class='card'><h4>Confusion matrix <span class='muted'>(rows = radiologist's grade, columns = model)</span></h4>
<div class='cm'>{head_row}{cells}</div>
<div class='muted' style='margin-top:10px'>Darker = more X-rays. Most mistakes sit right next to the diagonal, i.e. one grade off.</div></div>
<div class='card'><h4>Does the confidence mean what it says?</h4>
<div class='muted' style='margin-bottom:8px'>For each confidence range: how confident the model <b>said</b> it was vs how often it was <b>right</b>.</div>
{rel}
<div class='legend'><span><i style='background:#84b9f3'></i>Stated confidence</span><span><i style='background:#1b64be'></i>Actual accuracy</span><span class='muted'>right column = number of X-rays</span></div></div>
<div class='card'><h4>How often each grade is caught (recall)</h4>{recall}
<div class='muted' style='margin-top:8px'>KL 1 ("doubtful") is the hardest grade, for radiologists too.</div></div>
</div>
</div>""", unsafe_allow_html=True)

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
