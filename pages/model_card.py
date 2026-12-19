"""
import os
Model card: what the model is, what it was trained on, how well it works, where it fails and how it
should (and should not) be used. One page that an examiner, a doctor or a user can read in five minutes.
"""
import streamlit as st

from shared import GRADE_COLOURS, STYLE, load_engine, the
# Streamlit Cloud keeps imported modules from before a redeploy: read the CSS fresh on every run
STYLE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "style.css"), encoding="utf-8").read()
me_toggle

st.set_page_config(page_title="Model card · Knee OA Grading", page_icon="🪪", layout="wide")
st.markdown(f"<style>{STYLE}</style>", unsafe_allow_html=True)
st.markdown("""<style>
.mc h3 { margin: 0 0 8px 0; padding: 0; font-size: 1.15rem; }
.mc-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 16px; }
.mc .card { margin: 0; height: 100%; }
.mc table { width: 100%; border-collapse: collapse; font-size: .92rem; }
.mc table, .mc tr, .mc td { border: none !important; background: transparent !important; }
.mc td { padding: 6px 4px; border-bottom: 1px solid rgba(127,127,127,.18) !important; vertical-align: top; }
.mc td:first-child { font-weight: 700; width: 42%; }
.mc ul { margin: 0; padding-left: 18px; } .mc li { margin: 4px 0; font-size: .93rem; }
.mc .ok { color: #1d7a2e; font-weight: 700; } .mc .bad { color: #b42323; font-weight: 700; }
</style>""", unsafe_allow_html=True)

engine = load_engine()
info, P = engine.info, engine.performance
T, V = P["test"], P["val"]

theme_toggle()
st.page_link("app.py", label="← Back to the X-ray grading", icon="🦴")
st.markdown(f"""
<div class='hero'><div class='shine'></div>
  <h1>🪪 Model card</h1>
  <p>Everything about the AI behind this app in one place: what it does, the data it learned from, how well it
  works on X-rays it has never seen, where it makes mistakes and how it should be used.</p>
  <div class='chips'>
    <span class='chip'>🧠 <b>{info['model_name']}</b></span>
    <span class='chip'>🎯 QWK <b>{T['qwk']:.3f}</b></span>
    <span class='chip'>✅ Accuracy <b>{100 * T['accuracy']:.1f}%</b></span>
    <span class='chip'>±1 grade <b>{100 * T['within_one']:.1f}%</b></span>
    <span class='chip'>📏 Calibration error <b>{100 * T['ece']:.1f}%</b></span>
  </div>
</div>""", unsafe_allow_html=True)

recall = "".join(
    f"<tr><td><span style='color:{GRADE_COLOURS[str(g)]}'>●</span> KL {g} · {info['classes'][str(g)]}</td>"
    f"<td>{100 * r:.0f}% of these X-rays get the right grade</td></tr>" for g, r in enumerate(T["per_class_recall"]))

st.markdown(f"""
<div class='mc'><div class='mc-grid'>
<div class='card'><h3>📌 Overview</h3><table>
  <tr><td>Task</td><td>Grade knee osteoarthritis on a front-view (AP/PA) knee X-ray using the Kellgren–Lawrence (KL) scale 0–4</td></tr>
  <tr><td>Model</td><td>{info['model_name']} (ImageNet pre-trained, fine-tuned), 5-class softmax</td></tr>
  <tr><td>Input</td><td>Grayscale X-ray, {info['img_size']}×{info['img_size']} px, CLAHE contrast enhancement</td></tr>
  <tr><td>Output</td><td>Probability for each KL grade, temperature-calibrated (T = {P['temperature']:.2f}), plus a Grad-CAM heatmap</td></tr>
  <tr><td>Test-time</td><td>Average of the X-ray and its mirror image (flip TTA)</td></tr>
  <tr><td>Extras (no extra AI model)</td><td>Knee X-ray check, knee finder (one or two knees), knee replacement check, joint space measurement, image clean-up</td></tr>
</table></div>

<div class='card'><h3>🗂️ Data</h3><table>
  <tr><td>Dataset</td><td>Public knee osteoarthritis X-ray dataset (Kaggle, derived from the Osteoarthritis Initiative), graded by radiologists</td></tr>
  <tr><td>Size</td><td>8,260 knee X-rays: 5,778 training, 826 validation, 1,656 test</td></tr>
  <tr><td>Labels</td><td>KL 0 Normal · 1 Doubtful · 2 Minimal · 3 Moderate · 4 Severe</td></tr>
  <tr><td>Imbalance</td><td>Few KL 4 X-rays (about 3%): handled with class weights during training</td></tr>
  <tr><td>Split rule</td><td>Test set used once, only for the final numbers</td></tr>
</table></div>

<div class='card'><h3>📈 Performance ({T['n']:,} unseen test X-rays)</h3><table>
  <tr><td>Quadratic weighted kappa</td><td><b>{T['qwk']:.3f}</b> (validation {V['qwk']:.3f})</td></tr>
  <tr><td>Exact grade</td><td><b>{100 * T['accuracy']:.1f}%</b> (validation {100 * V['accuracy']:.1f}%)</td></tr>
  <tr><td>Within ±1 grade</td><td><b>{100 * T['within_one']:.1f}%</b></td></tr>
  <tr><td>Osteoarthritis yes / no (KL ≥ 2)</td><td><b>86.0%</b></td></tr>
  <tr><td>Severe yes / no (KL ≥ 3)</td><td><b>96.5%</b></td></tr>
  <tr><td>Macro F1</td><td>{T['macro_f1']:.3f}</td></tr>
  <tr><td>Calibration error (ECE)</td><td>{100 * T['ece']:.1f}% (stated confidence ≈ real accuracy)</td></tr>
</table></div>

<div class='card'><h3>🎯 Per-grade results</h3><table>{recall}</table>
<div class='muted' style='margin-top:8px'>KL 1 ("doubtful") is the hardest grade: it sits between normal and
early osteoarthritis, and radiologists also disagree on it. 88% of the model's mistakes are only one grade off.</div></div>

<div class='card'><h3>✅ Intended use</h3><ul>
  <li>Decision support and teaching: a fast, consistent, explainable <b>second opinion</b> on a knee X-ray</li>
  <li>Front-view (AP/PA) X-rays of one or both knees, from a file, a screenshot or a phone photo</li>
  <li>Tracking a knee over time (follow-up comparison page)</li>
  <li>Patient education: plain-language care guide in English, Hindi and Marathi</li>
</ul></div>

<div class='card'><h3>⛔ Not for</h3><ul>
  <li><b>Diagnosis without a doctor.</b> Every result must be confirmed by a radiologist or orthopaedic doctor</li>
  <li>Side (lateral), skyline or MRI images; other joints; children</li>
  <li>Judging a knee replacement (loosening, infection) or fractures</li>
  <li>Deciding on surgery on its own: treatment depends on symptoms too (see the symptom check)</li>
</ul></div>

<div class='card'><h3>⚠️ Known limitations (found in our validation)</h3><ul>
  <li><b>Picture quality:</b> heavily compressed JPEGs lower accuracy (the app smooths them, about 58% exact at medium compression vs 72% on originals)</li>
  <li><b>Tilted pictures:</b> a 10° rotation drops exact accuracy to about 54%</li>
  <li><b>Washed-out / very bright</b> pictures: about 14% are refused by the knee check</li>
  <li><b>Side views</b> are not recognised as such; the app warns when one of two pictures looks unusual</li>
  <li>One dataset (one population, similar machines): accuracy on other hospitals' X-rays may be lower</li>
</ul></div>

<div class='card'><h3>🛡️ Built-in safety checks</h3><ul>
  <li><span class='ok'>Knee X-ray check</span>: pictures that do not look like knee X-rays are refused (feature-distance test)</li>
  <li><span class='ok'>Calibrated confidence</span> plus a "between two grades" note when the model is unsure</li>
  <li><span class='ok'>Grad-CAM</span> shows where the model looked, so a wrong focus can be spotted</li>
  <li><span class='ok'>Knee replacement check</span>: no KL grade is given for a replaced knee</li>
  <li><span class='ok'>Nothing is stored</span>: images and patient details stay in the browser session</li>
</ul></div>

<div class='card'><h3>🔬 How it was validated</h3><ul>
  <li>Final numbers measured <b>once</b> on the held-out test set; temperature fitted on validation only</li>
  <li>Robustness tests: brightness, contrast, JPEG, blur, rotation, text labels, zoom, negatives, colour tint</li>
  <li>Two-knee test: 100% of side-by-side pairs split correctly, 95% give the same grades as each knee alone</li>
  <li>Knee replacement check: no false alarms on 2,477 normal X-rays</li>
  <li>40 automatic tests run on every change</li>
</ul></div>
</div></div>
""", unsafe_allow_html=True)

st.markdown("<div class='muted' style='margin-top:14px'>Ethics: the training data are anonymised public research "
            "images. The app is a research prototype from an M.Sc. Data Science project (University of Mumbai) and is "
            "not a certified medical device.</div>", unsafe_allow_html=True)
