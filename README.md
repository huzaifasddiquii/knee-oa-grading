<div align="center">

# 🦴 Knee Osteoarthritis Grading from X-ray

**Deep learning (CNN) web app that predicts the Kellgren–Lawrence (KL) grade of a knee X-ray and shows *why* using Grad-CAM.**

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://knee-oa-grading.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-CLAHE-5C3EE8?logo=opencv&logoColor=white)
![QWK](https://img.shields.io/badge/Test%20QWK-0.842-2ea44f)

<img src="assets/app_demo.gif" width="900" alt="Demo: picking a sample X-ray, live analysis, result card, probabilities and the before/after slider">

<sub>Live demo: pick a sample X-ray → live analysis → KL grade with confidence → Grad-CAM, probabilities and CLAHE slider</sub>

</div>

---

## 📌 Overview

Knee osteoarthritis (OA) is graded on X-rays with the **Kellgren–Lawrence (KL) scale (0–4)**. Manual grading is slow and different readers often disagree, especially between neighbouring grades.

This project builds an end-to-end pipeline that:

1. **Enhances** the X-ray with **CLAHE** (contrast-limited adaptive histogram equalization)
2. **Classifies** it into KL 0–4 with a **transfer-learned CNN** (DenseNet121, ResNet50, EfficientNetB0 compared)
3. **Explains** the prediction with a **Grad-CAM** heatmap
4. **Serves** everything in a simple **Streamlit** web app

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

<p align="center"><img src="assets/app_home.png" width="900" alt="Home page with animated knee X-ray background"></p>
<p align="center"><sub><b>Home:</b> animated knee X-ray background, upload box, one-click sample X-rays (KL 0–4) and a "How it works" guide</sub></p>

<p align="center"><img src="assets/app_result.png" width="900" alt="Result card with Grad-CAM"></p>
<p align="center"><sub><b>Result:</b> predicted KL grade, confidence (High / Medium / Low), severity scale and Grad-CAM heatmap with adjustable strength</sub></p>

<table>
<tr>
<td width="33%"><img src="assets/app_probabilities.png" alt="Grade probabilities"><p align="center"><sub><b>Probabilities</b> for every KL grade</sub></p></td>
<td width="33%"><img src="assets/app_compare.png" alt="Before/after slider"><p align="center"><sub><b>Drag slider:</b> original vs CLAHE-enhanced X-ray</sub></p></td>
<td width="33%"><img src="assets/app_why.png" alt="Why this project"><p align="center"><sub><b>Why this matters:</b> impact of a correct vs wrong grade</sub></p></td>
</tr>
</table>

**Highlights:** ✨ animated UI (count-up confidence, pulsing grade badge, live analysis steps, toast) · 🩻 knee-themed animated background · 🎯 sample X-rays for instant demo · ⬇️ downloadable heatmap · 🧭 sidebar with model metrics and KL scale · 🛡️ **input check** that rejects photos, cartoons and other non-knee images before grading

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
| First prediction is slow | Normal: the model loads once (~10 s), after that each X-ray takes about 1 s |

---

## 📁 Project structure

```
knee-oa-grading/
├── app.py                      # Streamlit app (preprocess → predict → Grad-CAM)
├── requirements.txt
├── model/
│   ├── knee_oa_weights_fp16.npz   # trained DenseNet121 weights (fp16, ~13 MB)
│   ├── model_info.json            # architecture, image size, class names
│   └── ood_stats.npz              # reference statistics for the "is this a knee X-ray?" check
├── samples/                    # 5 sample X-rays (KL 0–4) for the "Try a sample" buttons
├── assets/                     # README figures
└── .streamlit/config.toml
```

The model is stored as compact fp16 weights; `app.py` rebuilds the architecture in code and loads them with `set_weights` (verified identical predictions).

---

## ⚠️ Disclaimer

This is an **academic research prototype** and is **not a medical device**. Predictions must not be used for diagnosis or treatment decisions; always consult a qualified radiologist or orthopaedic doctor.

---

## 👨‍💻 Author

**Huzaifa Siddiqui**, AIML Engineer

[![GitHub](https://img.shields.io/badge/GitHub-huzaifasddiquii-181717?logo=github)](https://github.com/huzaifasddiquii)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Huzaifa%20Siddiqui-0A66C2?logo=linkedin)](https://www.linkedin.com/in/huzaifa-siddiqui-393b08247)

<sub>Dataset credit: Shashwat Tiwari (Kaggle) / Osteoarthritis Initiative (OAI).</sub>
