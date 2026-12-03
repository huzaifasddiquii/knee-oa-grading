<div align="center">

# 🦴 Knee Osteoarthritis Grading from X-ray

**Deep learning (CNN) web app that predicts the Kellgren–Lawrence (KL) grade of a knee X-ray and shows *why* using Grad-CAM.**

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://knee-oa-grading.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-CLAHE-5C3EE8?logo=opencv&logoColor=white)
![QWK](https://img.shields.io/badge/Test%20QWK-0.842-2ea44f)

<img src="assets/app_screenshot.png" width="900" alt="Screenshot of the web app grading a KL 3 knee X-ray with a Grad-CAM heatmap">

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

## 🚀 Run locally

```bash
git clone https://github.com/huzaifasddiquii/knee-oa-grading.git
cd knee-oa-grading

python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open http://localhost:8501 and upload a knee X-ray (PNG/JPG).

---

## 📁 Project structure

```
knee-oa-grading/
├── app.py                      # Streamlit app (preprocess → predict → Grad-CAM)
├── requirements.txt
├── model/
│   ├── knee_oa_weights_fp16.npz   # trained DenseNet121 weights (fp16, ~13 MB)
│   └── model_info.json            # architecture, image size, class names
├── assets/                     # README figures
└── .streamlit/config.toml
```

The model is stored as compact fp16 weights; `app.py` rebuilds the architecture in code and loads them with `set_weights` (verified identical predictions).

---

## ⚠️ Disclaimer

This is an **academic research prototype** and is **not a medical device**. Predictions must not be used for diagnosis or treatment decisions; always consult a qualified radiologist or orthopaedic doctor.

---

## 👩‍🎓 Author

**Aqsa Abdul Hannan Chougle**, MSc Data Science
Project guide: **Ms. Priyanka Mahadik**

<sub>Dataset credit: Shashwat Tiwari (Kaggle) / Osteoarthritis Initiative (OAI).</sub>
