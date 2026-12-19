<div align="center">

# 🦴 Knee Osteoarthritis Grading from X-ray

**Deep learning (CNN) web app that predicts the Kellgren–Lawrence (KL) grade of a knee X-ray and shows *why* using Grad-CAM.**

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://knee-oa-grading-web.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-CLAHE-5C3EE8?logo=opencv&logoColor=white)
![QWK](https://img.shields.io/badge/Test%20QWK-0.851-2ea44f)
![Mobile](https://img.shields.io/badge/Mobile-friendly-6f42c1)
[![tests](https://github.com/huzaifasddiquii/knee-oa-grading/actions/workflows/tests.yml/badge.svg)](https://github.com/huzaifasddiquii/knee-oa-grading/actions/workflows/tests.yml)

### 🔗 Live app: **[knee-oa-grading-web.streamlit.app](https://knee-oa-grading-web.streamlit.app)**

<img src="assets/app_demo.gif" width="900" alt="Demo: splash, sample X-ray graded KL 4 with the severity gauge, dark mode, animated exercise cards, the patient story and the feature timeline">

<sub>Splash → sample X-ray graded live → KL grade, confidence and severity gauge → dark mode → animated exercises → the story writes itself as you scroll → features slide in step by step</sub>

</div>

---

## 📌 Overview

Knee osteoarthritis (OA) is graded on X-rays with the **Kellgren–Lawrence (KL) scale (0–4)**. Manual grading is slow and different readers often disagree, especially between neighbouring grades.

This project builds an end-to-end pipeline that:

1. **Checks and cleans** the picture (is it a knee X-ray? compressed, negative or colour-tinted? one knee or two?)
2. **Enhances** the X-ray with **CLAHE** (contrast-limited adaptive histogram equalization)
3. **Classifies** it into KL 0–4 with a **transfer-learned CNN** (DenseNet121, ResNet50, EfficientNetB0 compared)
4. **Explains** the prediction with a **Grad-CAM** heatmap and **measures the joint space**
5. **Serves** everything in a **mobile-friendly Streamlit** web app with symptom check, animated exercises and a PDF care guide in 3 languages

> MSc Data Science research project: *Knee Osteoarthritis Detection Using Deep Learning (CNN)*

| KL grade | Meaning |
|:-:|---|
| **0** | Normal: no signs of OA |
| **1** | Doubtful: possible joint-space narrowing, tiny osteophyte |
| **2** | Minimal: definite osteophytes |
| **3** | Moderate: multiple osteophytes, definite narrowing, some sclerosis |
| **4** | Severe: large osteophytes, marked narrowing, bone deformity |

---

## 🖥️ App tour

<table>
<tr>
<td width="50%"><img src="assets/app_home.png" alt="Home page, light mode"><p align="center"><sub><b>Home (light):</b> animated knee X-ray background, upload, one-click samples KL 0–4</sub></p></td>
<td width="50%"><img src="assets/app_home_dark.png" alt="Home page, dark mode"><p align="center"><sub><b>Dark mode:</b> one toggle, same animated background</sub></p></td>
</tr>
</table>

<p align="center"><img src="assets/app_result.png" width="900" alt="Result card with severity gauge and Grad-CAM"></p>
<p align="center"><sub><b>Result:</b> KL grade, calibrated confidence, animated <b>severity gauge</b>, "between two grades" note, Grad-CAM heatmap with adjustable strength</sub></p>

<table>
<tr>
<td width="33%"><img src="assets/app_jointspace.png" alt="Joint space measurement"><p align="center"><sub><b>Joint space</b> on both sides, % of a healthy knee</sub></p></td>
<td width="33%"><img src="assets/app_two_panel.png" alt="Two X-ray panels in one tinted image"><p align="center"><sub><b>Two pictures in one image</b>, green-tinted WhatsApp X-ray: cleaned up, split, both graded</sub></p></td>
<td width="33%"><img src="assets/app_implant.png" alt="Knee replacement detected"><p align="center"><sub><b>Knee replacement</b> spotted, no KL grade given</sub></p></td>
</tr>
<tr>
<td width="33%"><img src="assets/app_symptoms.png" alt="Symptom check"><p align="center"><sub><b>Symptom check:</b> 6 questions read next to the X-ray</sub></p></td>
<td width="33%"><img src="assets/app_exercises.png" alt="Animated exercise cards"><p align="center"><sub><b>Animated exercises</b> for the grade (English, हिंदी, मराठी)</sub></p></td>
<td width="33%"><img src="assets/app_history.png" alt="Session history"><p align="center"><sub><b>Session history</b> of checked X-rays</sub></p></td>
</tr>
<tr>
<td width="33%"><img src="assets/app_compare.png" alt="Follow-up comparison"><p align="center"><sub><b>Follow-up comparison</b> of two X-rays (KL 1 → KL 3)</sub></p></td>
<td width="33%"><img src="assets/app_story.png" alt="The patient story"><p align="center"><sub><b>The story</b> writes itself as you scroll, then the features slide in</sub></p></td>
<td width="33%"><img src="assets/app_model_card.png" alt="Model card"><p align="center"><sub><b>Model card:</b> data, accuracy, limits, safety</sub></p></td>
</tr>
<tr>
<td width="33%"><img src="assets/app_performance.png" alt="Model performance"><p align="center"><sub><b>Model performance:</b> metrics, confusion matrix, calibration</sub></p></td>
<td width="33%"><img src="assets/app_reject.png" alt="Non-knee image rejected"><p align="center"><sub><b>Input check:</b> a cartoon is refused, not graded</sub></p></td>
<td width="33%"></td>
</tr>
</table>

**📱 On a phone** (light and dark): the layout adapts to small screens, the sidebar stays closed, the five sample buttons stay in one row and the exercise cards stack one per row.

<p align="center"><img src="assets/app_mobile.png" width="900" alt="The app on a phone in light and dark mode"></p>

**Highlights**

| | Feature |
|---|---|
| 🛡️ | **Input check**: photos, cartoons and other non-knee images are refused before grading |
| 🛠️ | **Internet-photo clean-up**: compressed WhatsApp JPEGs, negatives and colour-tinted X-rays are fixed automatically |
| 🦵🦵 | **Both knees / two panels**: split and graded separately, with a warning for a side view |
| 🎯 | **Calibrated confidence** (temperature scaling) + flip **test-time augmentation** + **severity gauge** |
| 📏 | **Joint space measurement** and **knee replacement check** |
| 📝 | **Symptom check** (WOMAC-style) and **animated exercise cards** chosen for the grade |
| 📄 | **PDF report**: grade, confidence, X-ray, Grad-CAM, joint space, symptom page and a **care guide in English, हिंदी or मराठी** (ACR 2019, OARSI 2019, NICE 2022), with a **QR code** to the app |
| 📈 | **Follow-up comparison** page and a **model card** page |
| 🎬 | **Intro film with voiceover** (29 s, [watch it](static/intro.mp4)): "Let us understand the problem first", then Ravi's knee hurts, the cartilage wears away inside the knee, one doctor says grade 2 (mild), another grade 4 (severe), *"Here, our model steps in"*: it scans the X-ray and gives one confident grade, then *"Let's explore, swipe up"*: swiping up slides the film away and opens the app. Then the patient story writes itself on scroll and the features slide in |
| 📱 | **Mobile friendly**, light / dark mode, smooth: the symptom check and heatmap slider refresh only their own part of the page |
| ✅ | **Automated tests** (40, pytest + Streamlit AppTest) running on GitHub Actions |

---

## 🔁 Pipeline

<p align="center"><img src="assets/pipeline.png" width="850" alt="Project pipeline"></p>

<details>
<summary><b>Model architecture (click to expand)</b></summary>
<p align="center"><img src="assets/architecture.png" width="850" alt="Model architecture"></p>
</details>

---

## 🗂️ Dataset

[Knee Osteoarthritis Dataset with Severity Grading](https://www.kaggle.com/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity) (Kaggle, derived from the Osteoarthritis Initiative).

| Split | Images |
|---|--:|
| Train | 5,778 |
| Validation | 826 |
| Test | 1,656 |

<p align="center"><img src="assets/samples_per_grade.png" width="850" alt="Sample X-ray per KL grade"></p>

<table>
<tr>
<td width="50%"><img src="assets/class_distribution.png" alt="Class distribution"><p align="center"><sub>Class imbalance: handled with class weights</sub></p></td>
<td width="50%"><img src="assets/clahe_before_after.png" alt="CLAHE before and after"><p align="center"><sub>CLAHE (clip 2.0, 8×8 tiles) sharpens the joint space</sub></p></td>
</tr>
</table>

---

## 🧠 Training recipe

| Item | Setting |
|---|---|
| Input | 224 × 224, grayscale → 3 channels, CLAHE |
| Backbones | DenseNet121 · ResNet50 · EfficientNetB0 (ImageNet weights) |
| Phase 1 | Frozen backbone, Adam 1e-3, 8 epochs |
| Phase 2 | Full fine-tuning (BatchNorm frozen), Adam 1e-4, ReduceLROnPlateau, EarlyStopping |
| Loss | Categorical cross-entropy + label smoothing 0.1 |
| Imbalance | Class weights `sqrt(N / (5 · n_c))` |
| Augmentation | Flip, rotation, zoom, contrast (inside the model) |
| Model selection | Best **validation QWK**; test set used **once** |

---

## 📊 Results (held-out test set, n = 1,656)

| Model | Accuracy | Macro F1 | **QWK** | MAE | ms / image |
|---|:-:|:-:|:-:|:-:|:-:|
| 🏆 **DenseNet121** | **68.2%** | **0.700** | **0.842** | **0.359** | 6.6 |
| ResNet50 | 67.4% | 0.682 | 0.834 | 0.376 | 4.9 |
| EfficientNetB0 | 67.8% | 0.675 | 0.819 | 0.387 | 3.4 |

<p align="center"><img src="assets/model_comparison.png" width="720" alt="Model comparison chart"></p>

**QWK (Quadratic Weighted Kappa)** is the main metric because KL grades are *ordinal*: predicting 2 for a true 3 is much less wrong than predicting 0.

<table>
<tr>
<td width="50%"><img src="assets/confusion_matrix.png" alt="Confusion matrix"></td>
<td width="50%"><img src="assets/v1_vs_v2.png" alt="v1 vs v2"><br><br>
<ul>
<li>About <b>87% of errors are only one grade away</b>, mostly between KL 1 and its neighbours (the grade that radiologists also disagree on most).</li>
<li>KL 3 and KL 4 are detected with <b>84% recall</b>.</li>
<li>Full fine-tuning improved accuracy by <b>+9.4 points</b> and QWK from 0.732 to 0.842.</li>
</ul></td>
</tr>
</table>

### 🚀 Improvements in the deployed app (no retraining)

Measured on the local copy of the test split (1,651 X-rays). Every setting was chosen on the **validation set only**; the test set was used once to report the numbers.

| Inference setting | Accuracy | Macro F1 | **QWK** | MAE | Calibration error (ECE) |
|---|:-:|:-:|:-:|:-:|:-:|
| Single pass (original) | 68.0% | 0.698 | 0.841 | 0.361 | 3.8% |
| + flip test-time augmentation | **69.6%** | **0.721** | **0.851** | **0.342** | 4.1% |
| + temperature scaling (T = 0.88, **deployed**) | **69.6%** | **0.721** | **0.851** | **0.342** | **2.6%** |

- **Test-time augmentation**: each X-ray is graded together with its mirror image and the two predictions are averaged (+1.6 accuracy points, +0.010 QWK).
- **Temperature scaling** does not change the grade, only makes the confidence more honest: when the app says "90%", it is right about 90% of the time.
- **QWK-optimised grade thresholds** (cut-points on the expected grade, tuned on validation) were also tried: QWK rose to 0.860 but accuracy fell to 68.1% and the shown confidence would no longer match the shown grade, so the app keeps the most-likely grade and shows the expected grade as a **severity score** instead.

---

## ✨ Extra features (beyond KL grading)

| Feature | What it does | How it works |
|---|---|---|
| 🔩 **Knee replacement check** | Spots a **total** or **partial (unicompartmental)** knee replacement, outlines the metal and skips the KL grade (it no longer applies to a replaced joint). Screws or plates from earlier surgery are reported as *metal hardware* and the knee is still graded. On a two-knee X-ray with one replaced knee, the other knee is graded normally. | Rule-based image analysis (`implant.py`): metal shows as large, flat, very bright areas with sharp edges. Their position (on the joint line or not), shape (straight screw/plate or not) and which half of the joint they cover decide the type. Once the metal is painted out, the picture must still look like a knee X-ray, so bright drawings are not mistaken for implants. |
| 📏 **Joint space measurement** | Measures the dark gap between femur and tibia on **both sides** of the joint, draws it on the X-ray and flags one-sided narrowing (inner / medial vs outer / lateral when the knee side is known). | Classic image processing (`joint_space.py`): sub-pixel bone edges on each column, narrow end (25th percentile) per side, shown as % of the median healthy (KL 0) knee. |
| 📈 **Follow-up comparison** | Second page: upload an earlier and a later X-ray of the same knee; the app reports *progressed / stable / lower grade / replaced since* with grade, severity score and joint space changes, plus a one-page comparison PDF. | Both X-rays go through the same pipeline; changes below the measurement noise are not flagged. |
| 🛠️ **Internet-photo clean-up** | Grades X-rays from WhatsApp, websites and phone photos: heavily compressed JPEGs are smoothed, negatives are flipped back and colour-tinted (green / blue) X-rays are graded in grey instead of being refused. | `knee_engine.clean_up()`: JPEG block detector, border-brightness negative check, colour never used as a reason to refuse. |
| 🦵🦵 **Two pictures in one image** | Two knees side by side, or two X-ray panels with a divider line, are split and graded separately; a warning appears when one panel looks like a side view. | Divider-line search in the middle of the picture, then the knee finder on each half. |
| 🧭 **Severity gauge** | Animated speedometer for the severity score (probability-weighted grade, 0–4). | SVG + CSS animation. |
| 📝 **Symptom check** | Six questions (pain, stiffness, daily function), score out of 24, read next to the X-ray grade (for example "X-ray severe but symptoms mild"), extra page in the PDF. | Simplified, unofficial WOMAC-style questionnaire (`symptoms.py`). |
| 🏃 **Exercise cards** | Animated exercise cards for the grade (gentler as the grade rises; physio-only list after a knee replacement) in English, Hindi or Marathi. | `figures.py`: a small 2-D figure rig animated with SVG (no GIF files, sharp at any size); `exercises.py`: plans and translated steps. |
| 🔳 **QR code on the PDF** | Every PDF page carries a QR code that opens the app. | `segno`. |
| 🕘 **Session history** | Thumbnails and grades of the X-rays checked in this browser tab. | Streamlit session state; nothing stored on the server. |
| 🪪 **Model card** | One page with data, training, accuracy, intended use, limitations and safety checks. | `pages/model_card.py`. |
| 🌙 **Light / dark mode** | Toggle at the top of every page; the animated knee background stays. | `assets/dark.css`. |
| 🎬 **Animated intro** | A 29-second intro film with a synced voiceover and captions plays once when the app opens (muted at first because browsers require it; *Play with sound* restarts it with the voice; *swipe up* or *Let's explore* opens the app). Opening scenes generated with Google Gemini (Veo); captions, KL badges, ending and voiceover (Kokoro TTS) added in Python; scrolling down, a short patient story writes itself word by word, then the app's features slide in one after another. | `story.py`: HTML + CSS scroll-driven animations; browsers without them show the text directly. |
| 📱 **Mobile friendly** | Phone layout for every page (sidebar closed, compact result card, one-row sample buttons, lighter background animation). | Media queries in `assets/style.css`, `initial_sidebar_state="auto"`. |
| ⚡ **Smooth and fast** | A click that changes nothing heavy now takes ~0.05 s instead of ~0.4 s, and grading a new X-ray ~1.7 s instead of ~3.4 s (local CPU). | Fragments for the symptom check and heatmap slider, PDF built only on download, and Streamlit's per-rerun `keras.backend.clear_session()` turned off for the cached model. |
| 🧾 **Patient details + 3 languages** | Optional name, age, sex, knee, X-ray date and referring doctor in the PDF; the care guide can be printed in **English, हिंदी (Hindi) or मराठी (Marathi)**. | Translated guide in `guidance_i18n.py`; Noto Sans Devanagari font with HarfBuzz text shaping in the PDF. Nothing is stored. |

**Checks on the test data** (scripts in `scripts/`, tests in `tests/test_features.py`):

- Knee replacement check on **2,477 real test + validation X-rays without implants: 0 false replacements** (the only 2 metal findings were real screws/plates, correctly labelled *hardware*).
- On 900 X-rays with **synthetic** implants painted on (total, partial left, partial right): **84%** found with the right type and side; misses are washed-out X-rays where the bone is almost as white as metal. Real post-operative X-rays should still be tested before clinical use.
- Joint space on 1,649 test X-rays: the narrowest side averages **~80%** of a healthy knee for KL 0–2 and **~50%** for KL 3–4 (Spearman ρ = −0.40 with KL grade), and for KL ≥ 2 the narrower side is the **inner (medial)** side in **84%** of knees, as expected for knee osteoarthritis.

---

## 🔥 Explainability: Grad-CAM

Real predictions from the deployed model on test images. Red marks the regions that drove the decision; it focuses on the **joint space and its margins**, where osteophytes and narrowing appear.

<p align="center"><img src="assets/gradcam_grid.png" width="950" alt="Grad-CAM heatmaps for KL 0 to 4"></p>

---

## 🚀 How to run locally (step by step)

Works on **macOS** (Intel & Apple Silicon M1/M2/M3) and **Windows 10/11**. No GPU needed.

### ✅ Prerequisites (one time)

| Tool | macOS | Windows |
|---|---|---|
| **Python 3.11** | [python.org/downloads](https://www.python.org/downloads/release/python-3119/) → *macOS 64-bit universal2 installer* | [python.org/downloads](https://www.python.org/downloads/release/python-3119/) → *Windows installer (64-bit)*. ⚠️ Tick **"Add python.exe to PATH"** on the first screen |
| **Git** (optional) | Run `git --version` in Terminal; macOS offers to install it if missing | [git-scm.com/download/win](https://git-scm.com/download/win) (default options are fine) |

> 💡 No Git? On this GitHub page click **Code → Download ZIP**, unzip it, and skip the `git clone` step.

<details open>
<summary><h3>🍎 macOS</h3></summary>

**1. Open Terminal** (`Cmd + Space` → type *Terminal* → Enter)

**2. Download the project**
```bash
cd ~/Downloads
git clone https://github.com/huzaifasddiquii/knee-oa-grading.git
cd knee-oa-grading
```

**3. Create a virtual environment with Python 3.11**
```bash
python3.11 -m venv .venv
```

**4. Activate it** (you will see `(.venv)` at the start of the line)
```bash
source .venv/bin/activate
```
> If you use Anaconda and also see `(base)`, run `conda deactivate` first, then activate `.venv` again.

**5. Install the libraries** (first time only, takes 3–5 minutes)
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**6. Start the app**
```bash
python -m streamlit run app.py
```
The browser opens automatically at **http://localhost:8501**. If it doesn't, open that link yourself.

**7. Stop the app:** press `Ctrl + C` in Terminal. Leave the environment with `deactivate`.

**Next time** you only need:
```bash
cd ~/Downloads/knee-oa-grading
source .venv/bin/activate
python -m streamlit run app.py
```
</details>

<details open>
<summary><h3>🪟 Windows</h3></summary>

**1. Open Command Prompt** (`Win` key → type *cmd* → Enter)

**2. Download the project**
```bat
cd %USERPROFILE%\Downloads
git clone https://github.com/huzaifasddiquii/knee-oa-grading.git
cd knee-oa-grading
```

**3. Create a virtual environment with Python 3.11**
```bat
py -3.11 -m venv .venv
```

**4. Activate it** (you will see `(.venv)` at the start of the line)
```bat
.venv\Scripts\activate
```
> Using **PowerShell** instead of cmd? Run `.venv\Scripts\Activate.ps1`. If you get a *"running scripts is disabled"* error, run this once and try again:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

**5. Install the libraries** (first time only, takes 3–5 minutes)
```bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**6. Start the app**
```bat
python -m streamlit run app.py
```
The browser opens at **http://localhost:8501**. If Windows Firewall asks, click **Allow**.

**7. Stop the app:** press `Ctrl + C` in the window. Leave the environment with `deactivate`.

**Next time** you only need:
```bat
cd %USERPROFILE%\Downloads\knee-oa-grading
.venv\Scripts\activate
python -m streamlit run app.py
```
</details>

### 🧪 Try it

Upload any knee X-ray (PNG/JPG), or click one of the **KL 0–KL 4 sample buttons** to try a built-in example. The app shows the **KL grade**, the **confidence** for every grade, the **CLAHE-enhanced X-ray** and the **Grad-CAM heatmap**.

### 🛠️ Common problems

| Problem | Fix |
|---|---|
| `python3.11: command not found` / `py: No suitable Python runtime` | Python 3.11 is not installed. Install it from the link above (Windows: tick *Add to PATH*) and open a **new** terminal |
| `streamlit: command not found` | Always run with `python -m streamlit run app.py` and make sure `(.venv)` is visible |
| `No matching distribution found for tensorflow` | Your Python version is wrong (e.g. 3.13). Delete the `.venv` folder and recreate it with Python **3.11** |
| `Model files not found` | Make sure `model/knee_oa_weights_fp16.npz` and `model/model_info.json` exist |
| Port 8501 already in use | `python -m streamlit run app.py --server.port 8502` |
| First prediction is slow | Normal: the model loads once (~10 s), after that each X-ray takes 1–2 s (a few seconds more when the app has to search for the knee in a large or two-knee X-ray) |

---

## ☁️ Deploy your own copy on Streamlit Community Cloud

1. Fork this repository, then open [share.streamlit.io](https://share.streamlit.io) → **Create app** → **Deploy a public app from GitHub**.
2. Repository: your fork · Branch: `main` · Main file path: `app.py`.
3. **Advanced settings → Python version: 3.12** (TensorFlow has no wheels for the newest Python yet) → **Deploy**.

The first start takes a few minutes while TensorFlow installs; after that the app opens in seconds.

---

## 📁 Project structure

```
knee-oa-grading/
├── app.py                      # Streamlit UI: grade one X-ray
├── pages/compare.py            # Streamlit UI: follow-up comparison of two X-rays
├── shared.py                   # model loader + helpers shared by both pages
├── knee_engine.py              # model, knee check, implant check, auto-crop, TTA + calibration, Grad-CAM
├── implant.py                  # knee replacement / metal hardware detection
├── joint_space.py              # joint space width measurement (medial vs lateral)
├── report.py                   # PDF reports (fpdf2): result + care guide per knee, comparison page
├── guidance.py                 # patient-friendly advice for each KL grade and after knee replacement
├── guidance_i18n.py            # the same advice in Hindi and Marathi
├── symptoms.py                 # WOMAC-style symptom check and how it reads next to the X-ray
├── exercises.py / figures.py   # exercise plans per grade (EN/HI/MR) and the animated SVG figures
├── story.py                    # intro film overlay, patient story and feature timeline
├── static/intro.mp4            # the 29-second intro film with voiceover
├── scripts/intro_film/         # how the film's ending, captions and audio were made (cairo, Kokoro TTS, ffmpeg)
├── pages/model_card.py         # model card page
├── scripts/calibrate_jsw.py    # joint space reference values and checks on the test set
├── requirements.txt / requirements-dev.txt
├── model/
│   ├── knee_oa_weights_fp16.npz   # trained DenseNet121 weights (fp16, ~13 MB)
│   ├── model_info.json            # architecture, image size, class names
│   ├── ood_stats.npz              # reference statistics for the "is this a knee X-ray?" check
│   └── performance.json           # test metrics, confusion matrix, calibration (temperature)
├── samples/                    # 5 sample X-rays (KL 0–4) for the "Try a sample" buttons
├── tests/                      # pytest unit tests + Streamlit AppTest smoke test
├── .github/workflows/tests.yml # runs the tests on every push
├── assets/                     # README figures, style.css, fonts/ (Noto Sans Devanagari, OFL licence)
└── .streamlit/config.toml
```

The model is stored as compact fp16 weights; `knee_engine.py` rebuilds the architecture in code and loads them with `set_weights` (verified identical predictions).

**Run the tests:** `python -m pip install -r requirements-dev.txt` then `python -m pytest -q` (40 tests, about a minute).

---

## ⚠️ Disclaimer

This is an **academic research prototype** and is **not a medical device**. Predictions must not be used for diagnosis or treatment decisions; always consult a qualified radiologist or orthopaedic doctor.

---

## 👨‍💻 Author

**Huzaifa Siddiqui**, AIML Engineer

[![GitHub](https://img.shields.io/badge/GitHub-huzaifasddiquii-181717?logo=github)](https://github.com/huzaifasddiquii)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Huzaifa%20Siddiqui-0A66C2?logo=linkedin)](https://www.linkedin.com/in/huzaifa-siddiqui-393b08247)

<sub>Dataset credit: Shashwat Tiwari (Kaggle) / Osteoarthritis Initiative (OAI).</sub>
