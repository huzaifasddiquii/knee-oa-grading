# Knee Osteoarthritis Detection Using Deep Learning (CNN)

A Streamlit web application that grades knee osteoarthritis from a knee X-ray on the
Kellgren–Lawrence (KL) scale (0–4), with a confidence score and a Grad-CAM heatmap.

**MSc Data Science research project:** Aqsa Abdul Hannan Chougle (Seat No. 1303047), University of Mumbai.
Guide: Ms. Priyanka Mahadik.

## Results on the test set (1,656 unseen X-rays)

| Model | Accuracy | Macro F1 | QWK |
|---|---|---|---|
| **DenseNet-121 (deployed)** | **68.2%** | **0.700** | **0.842** |
| EfficientNet-B0 | 67.8% | 0.675 | 0.819 |
| ResNet-50 | 67.4% | 0.682 | 0.834 |

## Project structure
```
app.py                           Streamlit app (pre-processing, prediction, Grad-CAM)
requirements.txt                 Python packages
model/model_info.json            model name, grade names and descriptions
model/knee_oa_weights_fp16.npz   trained weights (float16) from the Kaggle Step 4 notebook
```

## Run locally
```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Pipeline
1. Dataset: Knee Osteoarthritis Dataset with Severity Grading (Kaggle / Mendeley, Chen 2018), 8,260 X-rays
2. Pre-processing: resize 224 × 224, CLAHE (clip 2.0, 8 × 8 tiles), augmentation
3. Transfer learning: ResNet-50, DenseNet-121, EfficientNet-B0 (two-phase fine-tuning)
4. Model selection by validation QWK, final evaluation once on the test set
5. Explainability with Grad-CAM

> Research prototype for decision support only. Not a medical device.
