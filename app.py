"""
Knee Osteoarthritis Detection - Streamlit web application
Upload a knee X-ray -> knee check -> KL grade (0-4) with calibrated confidence, Grad-CAM heatmap and a PDF report.
Run locally with:  python -m streamlit run app.py
The model / image logic lives in knee_engine.py (unit-tested in tests/); the PDF is built in report.py.
"""
import html
import os
import time

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

import exercises
import guidance
import joint_space
import story
import symptoms
from guidance_i18n import LANGUAGES
from knee_engine import APP_DIR
from report import build_report
from shared import STYLE, GRADE_COLOURS, IMPLANT_COLOUR, b64, gauge_svg, knee_side_for, load_engine, text_on, theme_toggle, to_png

SAMPLE_DIR = os.path.join(APP_DIR, "samples")

st.set_page_config(page_title="Knee OA Grading · AI X-ray Analysis", page_icon="🦴", layout="wide",
                   initial_sidebar_state="auto")   # open on a laptop, closed on a phone


def show_html(page, height):
    """Our own small HTML widget (the before/after slider). st.iframe replaces components.html in new Streamlit."""
    if hasattr(st, "iframe"):
        st.iframe(page, height=height)
    else:
        components.html(page, height=height)


# ---------------------------------------------------------------- styling
st.markdown(f"<style>{STYLE}</style>", unsafe_allow_html=True)

st.markdown("<div class='kbg'><div class='grid'></div><div class='orb' style='width:420px;height:420px;left:60%;top:10%;background:#b6d5f8'></div><div class='orb' style='width:360px;height:360px;left:10%;top:55%;background:#cce3fd;animation-delay:-9s'></div><div class='knee' style='left:24%;top:58%;width:230px;height:402px;--r:-12deg;--d:26s;--o:.16;--x:30px'></div><div class='knee' style='left:80%;top:8%;width:260px;height:455px;--r:14deg;--d:32s;--o:.14;--x:-30px'></div><div class='knee' style='left:70%;top:66%;width:190px;height:332px;--r:-6deg;--d:24s;--o:.14;--x:24px'></div><div class='knee' style='left:38%;top:-6%;width:150px;height:262px;--r:20deg;--d:28s;--o:.12;--x:-20px'></div><div class='knee' style='left:52%;top:78%;width:170px;height:297px;--r:8deg;--d:30s;--o:.13;--x:26px'></div><div class='knee' style='left:90%;top:44%;width:140px;height:245px;--r:-18deg;--d:22s;--o:.13;--x:-24px'></div><div class='scan'></div></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- intro film (first visit), shown before the model loads
# Browsers only autoplay muted video, so it starts muted; "Play with sound" restarts it with the voiceover.
# Swiping up (or scrolling) slides the film away; "Let's explore" closes it too. Any later click never shows it again.
def _intro_with_sound():
    st.session_state.intro_sound = True
    st.session_state.intro_replay = True


if not st.session_state.get("intro_seen") or st.session_state.pop("intro_replay", False):
    st.session_state.intro_seen = True
    sound = st.session_state.get("intro_sound", False)
    with st.container(key=f"introv_{'s' if sound else 'm'}"):
        st.video(os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "intro.mp4"), autoplay=True, muted=not sound)
        st.markdown("<div class='intro-spacer'></div>", unsafe_allow_html=True)
        if not sound:
            st.button("🔊 Play with sound", key="intro_sound_btn", on_click=_intro_with_sound)
        st.button("Let's explore ↑", key="skip_intro")

engine = load_engine()
info = engine.info
PERF = engine.performance
CLASSES = info["classes"]
SAMPLES = {"0": "kl0_normal.png", "1": "kl1_doubtful.png", "2": "kl2_minimal.png",
           "3": "kl3_moderate.png", "4": "kl4_severe.png"}
ss = st.session_state
ss.setdefault("sample", None)
ss.setdefault("up_key", 0)
ss.setdefault("history", [])


def pick_sample(g):
    ss.sample = g
    ss.up_key += 1            # clears any uploaded file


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
    st.markdown("##### ✨ What this app can do")
    FEATURES = [("🩻", "Grades knee osteoarthritis (KL 0–4) with calibrated confidence"),
                ("🦵", "Finds one or two knees in a picture, even two X-ray panels side by side"),
                ("🔥", "Explains the grade with a Grad-CAM heatmap"),
                ("📏", "Measures the joint space on the inner and outer side"),
                ("🔩", "Spots a knee replacement (metal implant)"),
                ("🛠️", "Cleans up WhatsApp / compressed, negative and colour-tinted X-rays"),
                ("🧭", "Severity gauge and a 'between two grades' note when unsure"),
                ("📝", "Symptom check: how the knee feels, next to the X-ray"),
                ("🏃", "Exercise cards with pictures for each grade"),
                ("📄", "PDF report with care guide in English, हिंदी, मराठी and a QR code"),
                ("📈", "Follow-up comparison of two X-rays of the same knee"),
                ("🕘", "History of the X-rays checked in this session"),
                ("🌙", "Light and dark mode")]
    st.markdown("".join(f"<div class='feat'><span>{e}</span><span>{t}</span></div>" for e, t in FEATURES),
                unsafe_allow_html=True)
    st.page_link("pages/model_card.py", label="Model card: data, accuracy, limits", icon="🪪")
    st.divider()
    st.markdown("<div class='muted'>Built with TensorFlow · OpenCV · Streamlit<br>"
                "<a href='https://github.com/huzaifasddiquii/knee-oa-grading' target='_blank'>View source on GitHub ↗</a></div>",
                unsafe_allow_html=True)

# ---------------------------------------------------------------- hero
theme_toggle()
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
    <a class='chip' href='#story' target='_self' style='text-decoration:none'>🎬 The story ↓</a>
    <a class='chip' href='#perf' target='_self' style='text-decoration:none'>📈 Model performance ↓</a>
    <a class='chip' href='#why' target='_self' style='text-decoration:none'>💡 Why this matters ↓</a>
  </div>
</div>""", unsafe_allow_html=True)

# ---------------------------------------------------------------- input
left, right = st.columns([1.35, 1], gap="large")
with left:
    st.markdown("<div id='upload'></div>", unsafe_allow_html=True)
    st.markdown("#### 📤 Upload a knee X-ray")
    uploaded = st.file_uploader("JPG or PNG, single knee, front view", type=["jpg", "jpeg", "png"],
                                key=f"up_{ss.up_key}")
    if uploaded is not None:
        ss.sample = None
    st.markdown("<div class='muted' style='margin:6px 0 8px 0'>No X-ray handy? Try a sample from the test set (KL 0 = normal → KL 4 = severe):</div>",
                unsafe_allow_html=True)
    # one row of five buttons, also on a phone (st.columns would stack them under each other)
    row = st.container(horizontal=True, gap="small", key="sample_row")
    for g, n in CLASSES.items():
        row.button(f"KL {g}", key=f"s{g}", help=f"Sample X-ray graded KL {g} ({n})", on_click=pick_sample, args=(g,),
                   width="stretch", type="primary" if ss.sample == g else "secondary")
    with st.expander("🧾 Patient details for the PDF report (optional)"):
        st.markdown("<div class='muted'>Used only to fill in the PDF report and to name the knee's inner / outer "
                    "side. Nothing is saved.</div>", unsafe_allow_html=True)
        p1, p2 = st.columns(2)
        p1.text_input("Patient name", key="p_name")
        p2.text_input("Age", key="p_age", max_chars=3)
        p3, p4 = st.columns(2)
        p3.selectbox("Sex", ["Not specified", "Female", "Male", "Other"], key="p_sex")
        p4.selectbox("Which knee?", ["Not specified", "Right", "Left"], key="p_side",
                     help="Used to tell the inner (medial) side from the outer (lateral) side. For an X-ray of both "
                          "knees the app works this out itself.")
        p5, p6 = st.columns(2)
        p5.date_input("X-ray date", value=None, key="p_date", format="DD/MM/YYYY")
        p6.text_input("Referred by (doctor)", key="p_doctor")
    st.page_link("pages/compare.py", label="**Compare two X-rays of the same knee (follow-up)** →", icon="📈")
    st.page_link("pages/model_card.py", label="**Model card: how the AI was built and tested** →", icon="🪪")
with right:
    st.markdown("""<div class='card'><h4>How it works</h4>
      <div class='step'><div class='num'>1</div><div><div class='t'>Check &amp; enhance</div>
        <div class='d'>Checks it is a knee X-ray, spots a knee replacement (metal implant), finds the knee(s), then grayscale, 224×224 and CLAHE to sharpen the joint space.</div></div></div>
      <div class='step'><div class='num'>2</div><div><div class='t'>Classify</div>
        <div class='d'>A fine-tuned CNN (plus a mirrored copy) gives a calibrated probability for each KL grade 0–4.</div></div></div>
      <div class='step' style='margin-bottom:0'><div class='num'>3</div><div><div class='t'>Explain</div>
        <div class='d'>Grad-CAM shows which regions drove the decision, the joint space is measured on both sides, and everything goes into a PDF report.</div></div></div>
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
                st.write("🔍 Checking that this is a knee X-ray, looking for a knee replacement and locating the knee(s)...")
                result = engine.analyse(file_bytes, force=force)
                if not result["knees"]:
                    status.update(label="Not a knee X-ray, grading skipped", state="error", expanded=False)
                else:
                    if result["mode"] == "bilateral":
                        st.write("🦵🦵 Found two knees, analysing each one separately")
                    elif result["mode"] == "crop":
                        st.write("✂️ Auto-cropped the image around the knee joint")
                    if any("implant" in k for k in result["knees"]):
                        st.write("🔩 Found a knee replacement (metal implant): that knee is not graded on the KL scale")
                    if any("implant" not in k for k in result["knees"]):
                        st.write("✨ Enhanced contrast with CLAHE")
                        st.write(f"🧠 Ran {info['model_name']} on the X-ray and its mirror image (test-time augmentation)")
                        st.write("🔥 Computed the Grad-CAM heatmap")
                        st.write("📏 Measured the joint space on both sides")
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
        msg = ("Two knees were found in this X-ray, so each one is analysed <b>separately</b> below. "
               "In radiology the patient's <b>right</b> knee is usually shown on the <b>left</b> of the image."
               + (" <br><br>⚠️ One picture looks less like a standard front view. If it is a <b>side (lateral) view</b> of "
                  "the same knee, trust the front-view grade more: the model was trained on front (AP) X-rays only."
                  if any(k.get("status") == "warn" for k in knees) else "")
               if multi else
               "The upload was larger than a knee close-up, so the app <b>automatically cropped</b> the knee joint "
               "(blue box) before grading, the same framing the model was trained on.")
        b.markdown(f"<div class='card'><h4>🔎 Knee joint located automatically</h4><div class='muted' "
                   f"style='font-size:1rem;color:#333'>{msg}</div></div>", unsafe_allow_html=True)

    fixes = result.get("fixes", [])
    if fixes:
        fx = []
        if "compressed" in fixes:
            fx.append("it was <b>heavily compressed</b> (a blocky JPEG, as from WhatsApp or a website), so the blocks were smoothed out")
        if "coloured" in fixes:
            fx.append("it was <b>shown in colour</b> (a green / blue tinted X-ray), so it was converted to black and white")
        if "inverted" in fixes:
            fx.append("it was a <b>negative</b> (bones dark, background bright), so the colours were flipped back")
        st.markdown("<div class='card'><h4>🛠️ Image cleaned up automatically</h4><div class='muted' style='font-size:1rem'>"
                    "Before grading, the app noticed that " + " and ".join(fx) + ". Grades from such pictures are less "
                    "certain than from an original X-ray file.</div></div>", unsafe_allow_html=True)

    @st.fragment
    def gradcam_panel(k, i, grade):
        """Own fragment: moving the heatmap slider only redraws this panel."""
        a, b, c = st.columns([1, 1, 0.9], gap="large")
        with c:
            alpha = st.slider("Heatmap strength", 0.0, 0.8, 0.4, 0.05, key=f"alpha_{i}")
            st.markdown("""<div class='card'><h4>How to read this</h4>
              <div class='step'><div class='num heat-dot heat-red'></div><div>
                <div class='t'>Red / yellow</div><div class='d'>Regions that pushed the model most towards this grade.</div></div></div>
              <div class='step' style='margin-bottom:0'><div class='num heat-dot heat-blue'></div><div>
                <div class='t'>Blue</div><div class='d'>Regions that had little influence.</div></div></div>
              <div class='muted' style='margin-top:12px'>A trustworthy prediction focuses on the
                <b>joint space</b> and bone margins, where narrowing and osteophytes appear.</div></div>""",
                        unsafe_allow_html=True)
        heat = engine.overlay(k["gray"], k["cam"], alpha)
        a.image(k["gray"], caption="Enhanced X-ray (model input)", width="stretch", clamp=True)
        b.image(heat, caption="Grad-CAM heatmap", width="stretch")
        c.download_button("⬇️ Download heatmap", to_png(heat), file_name=f"gradcam_knee{i + 1}_KL{grade}.png",
                          mime="image/png", width="stretch", key=f"dl_heat_{i}")

    report_items = []
    for i, k in enumerate(knees):
        knee_side = knee_side_for(k, result["mode"], ss.get("p_side"))
        label = f"#{i + 1} · {k['label']}" if multi else source
        if "implant" in k:
            # -------------------------------------------------------- knee replacement: no KL grade
            imp = k["implant"]
            names = joint_space.side_names(knee_side)
            kind_txt = "Total knee replacement" if imp["kind"] == "total" else "Partial knee replacement"
            where = ("Metal parts cover <b>both halves</b> of the knee joint (femoral component above, tibial "
                     "component below)." if imp["kind"] == "total" else
                     f"Metal covers <b>one half</b> of the joint only: the <b>{names[imp['side']]}</b> "
                     "(unicompartmental replacement).")
            st.markdown(f"""
            <div class='result' style='border-top:6px solid {IMPLANT_COLOUR}'>
              <div class='res-row'>
                <div class='badge' style='background:{IMPLANT_COLOUR};color:#fff;--pc:{IMPLANT_COLOUR}88'><div class='l'>IMPLANT</div><div class='n' style='font-size:1.9rem'>🔩</div></div>
                <div class='res-text'><div class='k'>Knee replacement check · {label}</div>
                  <h2 style='color:{IMPLANT_COLOUR}'>{kind_txt} detected</h2>
                  <p>{where} The worn joint surfaces were replaced during surgery, so the <b>KL osteoarthritis
                  grade does not apply</b> to this knee and was not computed.</p></div>
              </div>
            </div>""", unsafe_allow_html=True)
            a, b = st.columns([0.8, 1.3], gap="large")
            a.image(k["outlined"], caption="Metal implant outlined in blue", width="stretch")
            gi = guidance.IMPLANT
            b.markdown("<div class='card'><h4>🩺 What this means for the patient</h4>"
                       f"<div class='muted' style='color:#333;font-size:.98rem'>{gi['meaning'][imp['kind']]}</div>"
                       "<ul style='margin:10px 0 0 0'>" + "".join(f"<li>{t}</li>" for t in gi["doctor"][:2] + gi["avoid"][:1]) +
                       "</ul><div class='muted' style='margin-top:8px'>The full after-surgery care guide is in the PDF report. "
                       "The check is rule-based: metal shows as large, flat, very bright areas with sharp edges at the joint "
                       "line, which tells a joint replacement apart from screws or plates. It does not judge whether the "
                       "implant is loose; that needs a surgeon.</div></div>", unsafe_allow_html=True)
            report_items.append(dict(label=k["label"], implant=imp, outlined=k["outlined"], knee_side=knee_side))
            continue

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
              <div class='muted' style='margin-top:8px;font-size:.78rem' title='Probability-weighted average grade'>Severity score</div>
              {gauge_svg(severity, colour)}</div>
          </div>
          <div class='scale'>{scale}</div>
          <div class='range'>🎯 <b>{range_text}</b> <span class='muted'>(the exact grade above, give or take one grade;
          true for {T_["within_one"] * 100 if T_ else 96:.0f}% of the {M['n']} test X-rays)</span></div>
        </div>""", unsafe_allow_html=True)

        if k.get("hardware"):
            st.info(f"🔩 {guidance.HARDWARE_NOTE}")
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

        t1, t4, t2, t3 = st.tabs(["🔥 Grad-CAM explanation", "📏 Joint space", "📊 Grade probabilities", "🩻 Original vs enhanced"])
        with t4:
            jsw = k.get("jsw")
            a, c = st.columns([1, 1.15], gap="large")
            a.image(joint_space.draw(k["gray"], jsw, knee_side), caption="Measured joint space (the dark gap between the bones)",
                    width="stretch")
            if not jsw:
                c.warning("The joint space could not be measured on this X-ray (the bone edges are not clear enough).")
            else:
                names = joint_space.side_names(knee_side)
                rows = ""
                for side in ("left", "right"):
                    if side not in jsw["sides"]:
                        continue
                    v = jsw["sides"][side]
                    state, colr = (("Normal width", "#1d7a2e") if v["pct"] >= 75 else
                                   ("Mild narrowing", "#9a5b00") if v["pct"] >= 55 else ("Marked narrowing", "#b42323"))
                    rows += (f"<div style='display:flex;justify-content:space-between;margin-top:10px'>"
                             f"<b>{names[side].capitalize()}</b><span style='color:{colr};font-weight:700'>{state}</span></div>"
                             f"<div class='prow' style='margin-top:4px'><div class='track'><div class='fill' style='width:{min(v['pct'], 130) / 1.3:.0f}%;background:{colr}'></div></div>"
                             f"<div class='val'><b>{v['pct']:.0f}%</b></div></div>")
                verdict = ""
                if jsw.get("ratio") is not None and jsw["ratio"] < 0.8:
                    verdict = (f"<div style='margin-top:10px'>⚠️ The <b>{names[jsw['narrower']]}</b> is clearly narrower "
                               f"than the other side ({100 * jsw['ratio']:.0f}% of it). Narrowing on one side is typical of "
                               "osteoarthritis, most often on the inner (medial) side.</div>")
                elif jsw.get("ratio") is not None:
                    verdict = "<div style='margin-top:10px'>✅ Both sides have a similar joint space.</div>"
                c.markdown(f"<div class='card'><h4>📏 Joint space width</h4>{rows}{verdict}"
                           "<div class='muted' style='margin-top:10px'>Measured automatically from the bone edges (no extra AI "
                           "model) and shown as a percentage of the typical width of a healthy (KL 0) knee in the test set. "
                           "Cartilage is invisible on X-rays, so a thinner dark gap means cartilage loss. On 1,649 test X-rays "
                           "the narrowest side averaged about 80% for KL 0–2 and about 50% for KL 3–4. Approximate: "
                           "knee position and image quality affect it.</div></div>", unsafe_allow_html=True)
                if knee_side is None and not multi:
                    c.markdown("<div class='muted'>Tip: choose <b>Which knee?</b> in Patient details to see inner / outer side names.</div>",
                               unsafe_allow_html=True)
        with t1:
            gradcam_panel(k, i, grade)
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
            show_html(f"""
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
                                 confidence_level=level, range_text=range_text, jsw=k.get("jsw"),
                                 hardware=k.get("hardware"), knee_side=knee_side))

    graded = [int(it["grade"]) for it in report_items if "grade" in it]
    has_implant = any(it.get("implant") for it in report_items)

    # ------------------------------------------------------------ symptom check (optional)
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    st.markdown("#### 📝 How does the knee feel? <span class='muted' style='font-size:.9rem;font-weight:400'>"
                "(optional, 1 minute)</span>", unsafe_allow_html=True)
    st.markdown("<div class='muted' style='margin-bottom:6px'>Doctors decide treatment from the X-ray <b>and</b> from "
                "how much the knee hurts and limits daily life. Answer six quick questions about the last week; the "
                "result appears below and on an extra page of the PDF.</div>", unsafe_allow_html=True)
    holder = ss.setdefault("pdf_inputs", {})

    @st.fragment
    def symptom_check():
        """Runs on its own when an answer changes, so the rest of the page does not reload."""
        qcols = st.columns(2, gap="large")
        answers = {}
        for n, (qk, qt) in enumerate(symptoms.QUESTIONS):
            with qcols[n % 2]:
                pick = st.radio(qt, symptoms.ANSWERS, index=None, horizontal=True, key=f"sym_{qk}")
                answers[qk] = None if pick is None else symptoms.ANSWERS.index(pick)
        sym = None
        done = sum(v is not None for v in answers.values())
        if done == len(symptoms.QUESTIONS):
            sym = symptoms.summary(answers, graded, has_implant)
            st.markdown(f"""<div class='card'><div class='sym-res'>
                <div><div class='muted'>Symptom score</div><div class='sym-big' style='color:{sym['colour']}'>{sym['score']}
                <span style='font-size:1rem;color:inherit;opacity:.7'>/ {sym['max']}</span></div></div>
                <div style='flex:1;min-width:220px'><b style='color:{sym['colour']}'>{sym['level']}</b>
                  <div class='sym-track' style='margin-top:6px'><div class='sym-fill' style='width:{max(sym['pct'], 2):.0f}%;background:{sym['colour']}'></div></div></div>
              </div><div style='margin-top:12px'>🩺 {sym['together']}</div>
              <div class='muted' style='margin-top:8px;font-size:.8rem'>Simplified, unofficial questionnaire in the style of
              WOMAC (pain, stiffness, daily function), for discussion with a doctor. Added to the PDF as an extra page.</div></div>""",
                        unsafe_allow_html=True)
        elif done:
            st.markdown(f"<div class='muted'>{done} of {len(symptoms.QUESTIONS)} answered: answer all six to see the "
                        "symptom score.</div>", unsafe_allow_html=True)
        holder["sym"] = sym

    symptom_check()

    # ------------------------------------------------------------ exercise cards
    ex_key = str(max(graded)) if graded else ("implant" if has_implant else None)
    if ex_key is not None:
        ex_label = ("for the more affected knee" if len(set(graded)) > 1 else "")
        st.markdown(exercises.cards_html(ex_key, ss.get("p_lang", "en"), ex_label), unsafe_allow_html=True)

    # ------------------------------------------------------------ PDF report
    patient = dict(name=ss.get("p_name", ""), age=ss.get("p_age", ""), sex=ss.get("p_sex"), side=ss.get("p_side"),
                   date=ss["p_date"].strftime("%d %b %Y") if ss.get("p_date") else "", doctor=ss.get("p_doctor", ""))
    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    st.markdown("#### 📄 Download the report")
    pc0, pc1, pc2 = st.columns([1, 1, 1.9], gap="medium")
    lang = pc0.selectbox("Report language", list(LANGUAGES), format_func=LANGUAGES.get, key="p_lang",
                         help="The care guide pages of the PDF are written in this language.")
    notes = {"crop": "The knee joint was cropped automatically from a larger image before grading.",
             "bilateral": "Two knees were found; each knee has its own page."}
    check_note = notes.get(result["mode"], "")
    if "compressed" in result.get("fixes", []):
        check_note += " The upload was a heavily compressed JPEG and was smoothed before grading."
    if "inverted" in result.get("fixes", []):
        check_note += " The upload was a negative image and was inverted before grading."
    if result["status"] == "warn":
        check_note += " The image looks somewhat different from the training X-rays; interpret with caution."
    if result["status"] == "reject":
        check_note += " The image did not pass the knee X-ray check and was graded on request only."
    holder.update(items=report_items, source=html.unescape(source), check_note=check_note.strip(),
                  patient=patient, lang=lang)

    def make_pdf(h=holder):
        # built only when the button is clicked (in the background), so typing or answering never waits for it
        return build_report(h["items"], CLASSES, info["descriptions"], h["source"], PERF, h["check_note"],
                            h["patient"], h["lang"], h.get("sym"))

    fname = "knee_xray_report" + ("_" + "".join(ch for ch in patient["name"] if ch.isalnum()) if patient["name"] else "") + ".pdf"
    pc1.markdown("<div class='sp28'></div>", unsafe_allow_html=True)
    pc1.download_button("📄 Download PDF", make_pdf, file_name=fname, on_click="ignore",
                        mime="application/pdf", type="primary", width="stretch", key="dl_pdf")
    pc2.markdown("<div class='muted pdf-note'>For each knee: the AI result (grade, confidence, "
                 "X-ray, Grad-CAM, joint space) plus a <b>care guide</b> for that grade in "
                 f"<b>{LANGUAGES[lang]}</b>: what it means, what to do, what to eat, exercise and what to avoid. "
                 "Patient details can be added above (optional)."
                 + " Your <b>symptom check</b> is added when all six questions are answered. A <b>QR code</b> on each page opens this app."
                 + "</div>", unsafe_allow_html=True)
    if fresh:
        st.toast("Analysis complete", icon="✅")
        thumb = cv2.resize(cv2.cvtColor(result["gray"], cv2.COLOR_GRAY2RGB), None, fx=1, fy=1)
        h_, w_ = thumb.shape[:2]; sc = 220 / max(h_, w_)
        thumb = cv2.resize(thumb, (max(1, int(w_ * sc)), max(1, int(h_ * sc))), interpolation=cv2.INTER_AREA)
        ss.history = [e for e in ss.history if e["key"] != ss.an_key][-11:] + [dict(
            key=ss.an_key, name=html.unescape(source), when=time.strftime("%H:%M"), thumb=b64(thumb),
            grades=[it.get("grade", "R") for it in report_items])]

# ---------------------------------------------------------------- session history
if ss.history:
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    hh, hc = st.columns([5, 1])
    hh.markdown("#### 🕘 X-rays checked in this session")
    if hc.button("Clear history", width="stretch"):
        ss.history = []
        st.rerun()
    cards = ""
    for e in reversed(ss.history):
        pills = "".join(
            f"<span class='hg' style='background:{IMPLANT_COLOUR if g == 'R' else GRADE_COLOURS[g]};"
            f"color:{'#fff' if g == 'R' else text_on(GRADE_COLOURS[g])}'>{'Implant' if g == 'R' else 'KL ' + g}</span>"
            for g in e["grades"])
        cards += (f"<div class='hist-card'><img src='data:image/png;base64,{e['thumb']}'><div class='hb'>{pills}"
                  f"<div style='margin-top:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis' title='{html.escape(e['name'])}'>"
                  f"{html.escape(e['name'][:40])}</div><div class='muted'>{e['when']}</div></div></div>")
    st.markdown(f"<div class='hist'>{cards}</div><div class='muted' style='margin-top:6px'>Kept only in this browser "
                "tab; nothing is saved on the server.</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------- the story + what the app does
st.markdown(story.story_html(), unsafe_allow_html=True)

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
            cells += (f"<div class='cm-cell {'hi' if v > 0.45 else 'lo'}' style='background:{bg};color:{fg}' title='True KL {r}, predicted KL {c_}: "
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
