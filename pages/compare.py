"""
Follow-up comparison page: an earlier and a later X-ray of the same knee are analysed with the same
pipeline as the main page, and the app reports what changed (KL grade, severity score, joint space,
or a knee replacement done in between).
"""
import os

import cv2
import numpy as np
import streamlit as st

import joint_space
from knee_engine import APP_DIR
from report import build_comparison_report
from shared import GRADE_COLOURS, IMPLANT_COLOUR, STYLE, knee_side_for, load_engine, text_on, theme_toggle

# Streamlit Cloud keeps imported modules from before a redeploy: read the CSS fresh on every run
STYLE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "style.css"), encoding="utf-8").read()

st.set_page_config(page_title="Follow-up comparison · Knee OA Grading", page_icon="📈", layout="wide")
st.markdown(f"<style>{STYLE}</style>", unsafe_allow_html=True)
st.markdown("""<style>
.cmp-head { display:flex; align-items:center; justify-content:space-between; gap:10px; margin-bottom:8px; }
.cmp-head h4 { margin:0; padding:0; }
.gpill { padding:4px 12px; border-radius:999px; font-weight:800; font-size:.95rem; }
.verdict { border-radius:16px; padding:18px 22px; margin:6px 0 16px 0; box-shadow:0 6px 18px rgba(16,24,40,.08); }
.verdict h3 { margin:0 0 4px 0; padding:0; font-size:1.45rem; }
.chg { width:100%; border-collapse:collapse; font-size:.97rem; }
.chg th { text-align:left; background:#eef2f6; padding:8px 10px; }
.chg td { padding:8px 10px; border-bottom:1px solid #e6eaf0; }
.up { color:#b42323; font-weight:700; } .down { color:#1d7a2e; font-weight:700; } .same { color:#666; }
</style>""", unsafe_allow_html=True)

engine = load_engine()
info = engine.info
CLASSES = info["classes"]
SAMPLE_DIR = os.path.join(APP_DIR, "samples")
ss = st.session_state
ss.setdefault("cmp_example", None)
ss.setdefault("cmp_key", 0)

theme_toggle()
st.page_link("app.py", label="← Back to single X-ray grading", icon="🦴")
st.markdown("""
<div class='hero' style='padding:24px 32px'>
  <h1 style='font-size:2rem'>📈 Follow-up comparison</h1>
  <p>Upload an <b>earlier</b> and a <b>later</b> X-ray of the <b>same knee</b>. Both go through the same
  pipeline (knee check, knee replacement check, CLAHE, DenseNet121, Grad-CAM, joint space) and the app shows
  what changed: the KL grade, the severity score and the joint space on each side.</p>
</div>""", unsafe_allow_html=True)


def example(which):
    ss.cmp_example = which
    ss.cmp_key += 1


def read_sample(name, rotate=0):
    data = open(os.path.join(SAMPLE_DIR, name), "rb").read()
    if rotate:
        g = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        h, w = g.shape
        g = cv2.warpAffine(g, cv2.getRotationMatrix2D((w / 2, h / 2), rotate, 1.04), (w, h), borderMode=cv2.BORDER_REFLECT)
        data = cv2.imencode(".png", g)[1].tobytes()
    return data


EXAMPLES = {"progress": (("kl1_doubtful.png", 0), ("kl3_moderate.png", 0), "Example: KL 1 → KL 3"),
            "stable": (("kl2_minimal.png", 0), ("kl2_minimal.png", 3), "Example: same knee, re-imaged")}

c1, c2 = st.columns(2, gap="large")
files = []
for col, (name, key) in zip((c1, c2), (("Earlier X-ray", "a"), ("Later X-ray", "b"))):
    with col:
        st.markdown(f"#### {'🕐' if key == 'a' else '🕑'} {name}")
        up = st.file_uploader(f"{name} (JPG or PNG)", type=["jpg", "jpeg", "png"], key=f"cmp_up_{key}_{ss.cmp_key}",
                              label_visibility="collapsed")
        st.date_input("Date of this X-ray (optional)", value=None, key=f"cmp_date_{key}", format="DD/MM/YYYY")
        if up is not None:
            files.append((up.getvalue(), up.name))
        elif ss.cmp_example:
            (fa, ra), (fb, rb), _ = EXAMPLES[ss.cmp_example]
            fname, rot = (fa, ra) if key == "a" else (fb, rb)
            files.append((read_sample(fname, rot), f"Sample {fname}" + (" (re-imaged)" if rot else "")))
        else:
            files.append(None)

e1, e2, e3 = st.columns([1, 1, 1.6])
e1.button(EXAMPLES["progress"][2], on_click=example, args=("progress",), width="stretch")
e2.button(EXAMPLES["stable"][2], on_click=example, args=("stable",), width="stretch")
with e3.expander("🧾 Patient name & knee (optional, for the PDF)"):
    st.text_input("Patient name", key="cmp_name")
    st.selectbox("Which knee?", ["Not specified", "Right", "Left"], key="cmp_side")


@st.cache_data(show_spinner=False, max_entries=20)
def analyse(data):
    try:
        return engine.analyse(data), None
    except ValueError as e:
        return None, str(e)


if any(f is None for f in files):
    st.info("👆 Upload both X-rays, or try one of the examples.")
    st.stop()

results = []
with st.spinner("Analysing both X-rays..."):
    for data, name in files:
        r, err = analyse(data)
        results.append((r, err, name))

picked = []
cols = st.columns(2, gap="large")
for col, (r, err, name), tag in zip(cols, results, ("Earlier", "Later")):
    with col:
        if err:
            st.error(f"⚠️ {tag} X-ray: {err}")
            picked.append(None); continue
        if not r["knees"]:
            st.error(f"🚫 The {tag.lower()} upload doesn't look like a knee X-ray, so it can't be compared.")
            picked.append(None); continue
        k = r["knees"][0]
        if len(r["knees"]) > 1:
            i = st.selectbox(f"Two knees found in the {tag.lower()} X-ray. Which one?", range(len(r["knees"])),
                             format_func=lambda j, r=r: r["knees"][j]["label"], key=f"pick_{tag}")
            k = r["knees"][i]
        picked.append((k, r["mode"], name))
if any(p is None for p in picked):
    st.stop()

(ka, mode_a, name_a), (kb, mode_b, name_b) = picked
side = knee_side_for(ka, mode_a, ss.get("cmp_side"))
names = joint_space.side_names(side)
da, db = ss.get("cmp_date_a"), ss.get("cmp_date_b")
years = (db - da).days / 365.25 if da and db and db > da else None


def summarise(k):
    if "implant" in k:
        return dict(grade=None, implant=k["implant"]["kind"], severity=None, conf=None, jsw=None)
    p = k["probs"]
    return dict(grade=str(int(p.argmax())), implant=None, severity=float(p @ np.arange(5)), conf=float(p.max()), jsw=k.get("jsw"))


A, B = summarise(ka), summarise(kb)

# ---------------------------------------------------------------- verdict
if A["implant"] is None and B["implant"]:
    head, colour, icon = "Knee replaced since the earlier X-ray", IMPLANT_COLOUR, "🔩"
    text = (f"The earlier X-ray was graded KL {A['grade']} ({CLASSES[A['grade']]}); the later one shows a "
            f"{'total' if B['implant'] == 'total' else 'partial'} knee replacement. The KL scale no longer applies "
            "to the replaced joint.")
elif A["implant"] and B["implant"]:
    head, colour, icon = "Knee replacement on both X-rays", IMPLANT_COLOUR, "🔩"
    text = ("Both X-rays show a knee replacement, so there is no KL grade to compare. Whether the implant has "
            "loosened or moved must be judged by the surgeon on the original X-rays.")
elif A["implant"] and not B["implant"]:
    head, colour, icon = "Please check these are the same knee", "#b42323", "❓"
    text = ("The earlier X-ray shows a knee replacement but the later one does not. A replacement is not "
            "removed in normal care, so these are probably different knees or the order is swapped.")
else:
    ga, gb = int(A["grade"]), int(B["grade"])
    ds = B["severity"] - A["severity"]
    rate = f" That is about {abs(gb - ga) / years:.1f} grade(s) per year over {years:.1f} years." if years and gb != ga else ""
    if gb > ga:
        head, colour, icon = f"Progressed: KL {ga} → KL {gb}", "#b42323", "📈"
        text = (f"The later X-ray shows more osteoarthritis ({CLASSES[str(ga)]} → {CLASSES[str(gb)]}), severity score "
                f"{A['severity']:.1f} → {B['severity']:.1f}.{rate} A doctor should review the treatment plan.")
    elif gb < ga:
        head, colour, icon = f"Lower grade than before: KL {ga} → KL {gb}", "#9a5b00", "🔍"
        text = ("Osteoarthritis does not normally get better on X-ray. A lower grade usually comes from differences "
                "in knee position, rotation or image quality between the two X-rays, or from a borderline grade. "
                "A doctor should compare the original images.")
    elif abs(ds) >= 0.3:
        word = "more" if ds > 0 else "fewer"
        head, colour, icon = f"Same grade (KL {ga}), slightly {word} signs", "#9a5b00" if ds > 0 else "#1d7a2e", "➖"
        text = (f"The grade is unchanged but the severity score moved from {A['severity']:.1f} to {B['severity']:.1f}, "
                f"so the model sees slightly {word} signs of osteoarthritis than before.")
    else:
        head, colour, icon = f"Stable: KL {ga} on both X-rays", "#1d7a2e", "✅"
        text = (f"No meaningful change: same grade and a similar severity score ({A['severity']:.1f} → {B['severity']:.1f}).")

st.markdown(f"""<div class='verdict' style='background:{colour}12;border-left:6px solid {colour}'>
  <h3 style='color:{colour}'>{icon} {head}</h3><div style='font-size:1.02rem;color:#222'>{text}</div></div>""",
            unsafe_allow_html=True)

# ---------------------------------------------------------------- side by side
pdf_images = []
cols = st.columns(2, gap="large")
for col, k, S, tag, d in zip(cols, (ka, kb), (A, B), ("Earlier X-ray", "Later X-ray"), (da, db)):
    with col:
        if S["implant"]:
            pill = f"<span class='gpill' style='background:{IMPLANT_COLOUR};color:#fff'>🔩 Implant</span>"
        else:
            c = GRADE_COLOURS[S["grade"]]
            pill = f"<span class='gpill' style='background:{c};color:{text_on(c)}'>KL {S['grade']} · {CLASSES[S['grade']]}</span>"
        st.markdown(f"<div class='cmp-head'><h4>{tag}{' · ' + d.strftime('%d %b %Y') if d else ''}</h4>{pill}</div>",
                    unsafe_allow_html=True)
        if S["implant"]:
            img = k["outlined"]
            st.image(img, caption="Metal implant outlined in blue", width="stretch")
        else:
            heat = engine.overlay(k["gray"], k["cam"], 0.4)
            a, b = st.columns(2)
            a.image(k["gray"], caption="Enhanced X-ray", width="stretch", clamp=True)
            b.image(heat, caption="Grad-CAM", width="stretch")
            j1, j2 = st.columns([1, 1])
            j1.image(joint_space.draw(k["gray"], k.get("jsw"), side), caption="Joint space", width="stretch")
            if k.get("jsw"):
                j2.markdown("<div class='card' style='margin-top:0'><h4>📏 Joint space</h4>" + "".join(
                    f"<div style='margin:6px 0'>{names[s_].capitalize()}: <b>{v['pct']:.0f}%</b></div>"
                    for s_, v in sorted(k["jsw"]["sides"].items())) +
                    "<div class='muted'>% of a typical healthy knee</div></div>", unsafe_allow_html=True)
            img = np.hstack([np.stack([k["gray"]] * 3, axis=-1), heat])
        pdf_images.append(img)

# ---------------------------------------------------------------- what changed
def arrow(delta, worse_if_up=True, fmt="{:+.1f}", tol=0.05):
    if delta is None:
        return "<span class='same'>–</span>", "-"
    txt = fmt.format(delta)
    if abs(delta) < tol:
        return f"<span class='same'>{txt}</span>", txt
    bad = (delta > 0) == worse_if_up
    return f"<span class='{'up' if bad else 'down'}'>{txt} {'▲' if delta > 0 else '▼'}</span>", txt


rows_html, rows_pdf = [], []


def add(measure, ea, la, change_html, change_txt):
    rows_html.append(f"<tr><td><b>{measure}</b></td><td>{ea}</td><td>{la}</td><td>{change_html}</td></tr>")
    rows_pdf.append((measure, ea, la, change_txt))


ga_txt = "Implant" if A["implant"] else f"KL {A['grade']} ({CLASSES[A['grade']]})"
gb_txt = "Implant" if B["implant"] else f"KL {B['grade']} ({CLASSES[B['grade']]})"
if A["grade"] and B["grade"]:
    h, t = arrow(int(B["grade"]) - int(A["grade"]), fmt="{:+d}", tol=0.5)
else:
    h, t = "<span class='same'>–</span>", "-"
add("KL grade", ga_txt, gb_txt, h, t)
if A["severity"] is not None and B["severity"] is not None:
    h, t = arrow(B["severity"] - A["severity"], tol=0.3)
    add("Severity score (0–4)", f"{A['severity']:.1f}", f"{B['severity']:.1f}", h, t)
    add("Confidence", f"{100 * A['conf']:.0f}%", f"{100 * B['conf']:.0f}%", "<span class='same'>–</span>", "-")
for s_ in ("left", "right"):
    va = A["jsw"]["sides"].get(s_) if A["jsw"] else None
    vb = B["jsw"]["sides"].get(s_) if B["jsw"] else None
    if va and vb:
        h, t = arrow(vb["pct"] - va["pct"], worse_if_up=False, fmt="{:+.0f} pts", tol=10)
        add(f"Joint space, {names[s_]}", f"{va['pct']:.0f}%", f"{vb['pct']:.0f}%", h, t)
if years:
    add("Time between X-rays", da.strftime("%d %b %Y"), db.strftime("%d %b %Y"), f"{years:.1f} years", f"{years:.1f} years")

st.markdown("#### 🧾 What changed")
st.markdown("<table class='chg'><tr><th>Measure</th><th>Earlier</th><th>Later</th><th>Change</th></tr>"
            + "".join(rows_html) + "</table>"
            "<div class='muted' style='margin-top:8px'>▲ red = worse, ▼ green = better. Joint space changes under 10 points "
            "are within the measurement's normal variation. Differences in knee position or image quality between the "
            "two X-rays can change every measure, so a doctor should compare the original images.</div>",
            unsafe_allow_html=True)

patient = dict(name=ss.get("cmp_name", ""), side=ss.get("cmp_side"))
pdf = build_comparison_report(
    dict(title="Earlier X-ray", date=da.strftime("%d %b %Y") if da else "", grade=A["grade"], image=pdf_images[0]),
    dict(title="Later X-ray", date=db.strftime("%d %b %Y") if db else "", grade=B["grade"], image=pdf_images[1]),
    (head, text), rows_pdf, patient)
st.write("")
st.download_button("📄 Download comparison report (PDF)", pdf, file_name="knee_followup_comparison.pdf",
                   mime="application/pdf", type="primary")
st.markdown("<div class='muted' style='margin-top:18px'>⚠️ Research prototype for decision support only. It does not "
            "replace a diagnosis by a qualified doctor.</div>", unsafe_allow_html=True)
