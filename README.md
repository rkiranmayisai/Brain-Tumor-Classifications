# 🧠 NeuroScan AI — Brain Tumor MRI Classification & Grad-CAM (Research Prototype)

[![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CNN_%26_Grad--CAM-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/API-Flask-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/Eval-Confusion_Matrix_%26_F1-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

> **⚠️ MEDICAL & RESEARCH DISCLAIMER:**
> **NeuroScan AI is strictly an educational and machine-learning research prototype.** It is **not** a medical device, has **not** undergone clinical trials or FDA/CE clearance, and must **never** be used for medical diagnosis, clinical screening, or treatment decisions. All outputs (class probabilities, Grad-CAM saliency overlays, and approximate spatial extents) require interpretation by qualified medical professionals using validated clinical workflows.

An end-to-end **PyTorch Deep Learning & Explainable AI (Grad-CAM)** system for 4-class brain MRI classification (`Glioma`, `Meningioma`, `No Tumor`, `Pituitary Tumor`), pairing a trained CNN (`BrainTumorCNN`), strict Train/Validation/Test separation, quantitative held-out test metrics, real PyTorch hook-based Grad-CAM explanations, a Flask inference API, and an interactive web dashboard.

---

## 1. System Architecture & Workflow

```text
Labeled MRI Dataset (Reproducible Benchmark or Kaggle --data-dir)
        │
        ▼
[1] Stratified Train / Validation / Test Split (dataset.py)
    • 70% Train (559) / 15% Validation (121) / 15% Held-Out Test (120)
    • Augmentation applied strictly to Train only; zero-leakage path assertion
        │
        ▼
[2] PyTorch CNN Training & Checkpoint Selection (model.py, train.py)
    • 4-block Conv2d + BatchNorm2d + ReLU(inplace=False) + 3×3 AdaptiveAvgPool
    • Best checkpoint selected by Validation Macro F1 → models/brain_tumor_cnn.pth
        │
        ▼
[3] Held-Out Test Evaluation & Spatial Grad-CAM (gradcam.py, train.py)
    • Confusion Matrix, Per-Class Precision / Recall / F1 → evaluation_metrics.json
    • PyTorch forward/backward hooks on conv4 (16×16) → real Grad-CAM overlays
        │
        ├──► Live Flask Inference API + Dashboard (app.py, index.html, main.js)
        └──► Static Showcase Fallback (static_model_showcase.json, samples/*.png)
```

---

## 2. Dataset Scope & Train / Validation / Test Separation

- **Bundled Model Weights (`models/brain_tumor_cnn.pth`)**: Trained and evaluated on a deterministic **800-image synthetic T1+contrast axial brain MRI benchmark** (`dataset.py`, `seed=42`, `128×128` RGB slices across 4 classes, 200 per class). The generator models skull/scalp boundaries, sulcal parenchyma, lateral ventricles, bias-field illumination, acquisition noise, normal vascular contrast spots, and class-specific lesion morphologies so classification is non-trivial.
- **External Real MRI Dataset Support**: Point `train.py` at any Kaggle-style 4-class Brain Tumor MRI directory (`Training/` + `Testing/` or class subfolders `glioma`, `meningioma`, `notumor`, `pituitary`) to retrain and re-evaluate on clinical research datasets:
  ```bash
  python train.py --data-dir path/to/brain_tumor_mri_dataset --epochs 24
  ```
- **Stratified Split Integrity**:

| Split | Glioma | Meningioma | No Tumor | Pituitary Tumor | Total |
|---|---:|---:|---:|---:|---:|
| **Train (70%)** | 140 | 140 | 139 | 140 | **559** |
| **Validation (15%)** | 30 | 30 | 31 | 30 | **121** |
| **Held-Out Test (15%)** | 30 | 30 | 30 | 30 | **120** |

---

## 3. Held-Out Test Evaluation Metrics

Best checkpoint selected at **Epoch 24** (`val_acc = 92.56%`, `val_macro_f1 = 92.48%`) and evaluated strictly on the untouched **120-image held-out test set** ([`evaluation_metrics.json`](evaluation_metrics.json)):

- **Held-Out Test Accuracy**: **92.50%** (`111 / 120`)
- **Macro Precision / Recall / F1-Score**: **92.48%** / **92.50%** / **92.34%**
- **Weighted Precision / Recall / F1-Score**: **92.48%** / **92.50%** / **92.34%**

### Per-Class Precision, Recall & F1-Score

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| **Glioma** | 87.10% | 90.00% | 88.52% | 30 |
| **Meningioma** | 92.31% | 80.00% | 85.71% | 30 |
| **No Tumor** | 96.77% | 100.00% | 98.36% | 30 |
| **Pituitary Tumor** | 93.75% | 100.00% | 96.77% | 30 |
| **Macro Average** | **92.48%** | **92.50%** | **92.34%** | **120** |

### Held-Out Test Confusion Matrix

| True \ Predicted | Glioma | Meningioma | No Tumor | Pituitary Tumor |
|---|---:|---:|---:|---:|
| **Glioma** | **27** | 2 | 0 | 1 |
| **Meningioma** | 4 | **24** | 1 | 1 |
| **No Tumor** | 0 | 0 | **30** | 0 |
| **Pituitary Tumor** | 0 | 0 | 0 | **30** |

![Training and Validation Curves](figures/01_training_curves.png)
![Confusion Matrix and Per-Class Test Metrics](figures/02_confusion_matrix_and_metrics.png)

---

## 4. Real PyTorch Grad-CAM Explainability

[`gradcam.py`](gradcam.py) attaches forward and backward PyTorch hooks (`register_forward_hook` and `register_full_backward_hook`) to the final `16×16` convolutional layer (`model.conv4[-1]`). Spatial element-wise gradient × activation weighting (`ReLU(sum_k grad_k * act_k)`) preserves exact spatial localization across the `3×3` adaptive pooling classifier head, producing:
- Pixel-accurate RGBA Grad-CAM activation overlays (`gradcam_overlay_png`)
- High-activation saliency masks and bounding boxes (`saliency_mask_png`, `bbox`)
- Normalized 2D centroid coordinates mapped into the interactive Three.js 3D viewer

![Real PyTorch Grad-CAM Explanations on Held-Out Test Scans](figures/03_gradcam_examples.png)

---

## 5. Repository Structure

```text
Brain-Tumor-Classifications/
├── dataset.py                     # Synthetic MRI benchmark generator, Kaggle loader & stratified split
├── model.py                       # BrainTumorCNN PyTorch model & checkpoint save/load
├── gradcam.py                     # Hook-based PyTorch Grad-CAM & overlay generation
├── train.py                       # Train/Val/Test pipeline, metrics export & Matplotlib figures
├── app.py                         # Flask REST API (/api/health, /api/metrics, /api/analyze)
├── test_brain_tumor_pipeline.py   # Automated unittest suite (split leakage, Grad-CAM, Flask API)
├── models/brain_tumor_cnn.pth     # Saved PyTorch checkpoint (best validation macro-F1)
├── evaluation_metrics.json        # Held-out test confusion matrix, precision, recall, F1 & history
├── static_model_showcase.json     # Precomputed PyTorch + Grad-CAM outputs for static demo mode
├── static_data.js                 # Embedded metrics & showcase bundle for offline / file:// preview
├── samples/                       # 4 held-out test MRI PNGs (glioma, meningioma, pituitary, healthy)
├── figures/                       # Generated training curves, confusion matrix & Grad-CAM gallery
├── index.html / main.js / style.css
└── requirements.txt
```

---

## 6. Getting Started & Verification

### 1. Install Dependencies
```bash
git clone https://github.com/rkiranmayisai/Brain-Tumor-Classifications.git
cd Brain-Tumor-Classifications
pip install -r requirements.txt
```

### 2. Run the Flask Inference Server & Dashboard
```bash
python app.py
```
Open `http://localhost:5000` in your browser to inspect held-out test evaluation metrics, click test samples, or upload PNG/JPG/JPEG/BMP/WEBP MRI images for live PyTorch CNN classification and real Grad-CAM heatmaps. *(When opened statically without Flask, sample scans use `static_model_showcase.json`, while custom uploads require `python app.py`.)*

### 3. Retrain & Regenerate Evaluation Artifacts (Optional)
```bash
python train.py                  # Uses reproducible synthetic benchmark
# Or train on an external Kaggle-style dataset:
python train.py --data-dir path/to/BrainTumorMRI --epochs 24
```

### 4. Run Automated Tests
```bash
python -m unittest -v test_brain_tumor_pipeline.py
```
