# Pneumonia Detection from Chest X-Rays: CNN Baseline, Transfer Learning, CLAHE and GAN Augmentation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Chanuda2k2/pneumonia-cnn-medmnist/blob/main/pneumonia_cnn_medmnist.ipynb)

Coursework project for **medical image classification with deep learning** by **Chanuda Peiris (student ID: 2329806)**. All the work (code, explanations, figures, tables and discussion) is in **one Jupyter notebook**: [`pneumonia_cnn_medmnist.ipynb`](pneumonia_cnn_medmnist.ipynb).

> ⚠️ This is a research prototype for a university coursework. It is **not** a medical device and must not be used for diagnosis.

---

## 1. What this project does
| Part | Content |
|---|---|
| **Research** | ≤500-word critical review of *Matsoukas et al., "What Makes Transfer Learning Work for Medical Images", **CVPR 2022***, and a justification of the dataset choice |
| **Data** | **PneumoniaMNIST** (MedMNIST v2) at **224×224**: 5,856 paediatric chest X-rays, Normal vs Pneumonia, official 4,708 / 524 / 624 split |
| **Exploration** | Split sizes, class balance and prior shift, image-quality measures (brightness, contrast, Laplacian sharpness), **perceptual-hash duplicate/leakage check**, mean-image difference maps, standardisation, CLAHE, augmentation |
| **Baseline** | VGG-style CNN from scratch (BN, GAP, dropout, Adam, class-weighted loss), **3 seeds**, plus an **ablation study** (no BN / no augmentation) |
| **Improvement** | Transfer learning with **ResNet50, DenseNet121, EfficientNet-B0, DeiT-S**; **parameter-setting study** (frozen backbone vs fine-tuning, learning rate 1e-3/1e-4/1e-5); **paper replication** (random init vs ImageNet weights, hypotheses H1–H3); **CLAHE** enhancement; **DCGAN** synthetic images (with FID and a memorisation check); validation-tuned threshold, **TTA**, **ensemble** |
| **Evaluation** | AUC, accuracy, sensitivity, specificity, balanced accuracy, F1, Cohen's κ, **calibration (ECE, reliability diagrams)**, **bootstrap 95% CIs**, **McNemar test**, comparison with the **published MedMNIST v2 benchmark** and the **paper** |
| **Explainability** | **Grad-CAM** (baseline vs best CNN on TP/TN/FP/FN cases) and a **Streamlit app** (`app.py`) |

## 2. How to reproduce the results
**Option A: Google Colab (recommended)**
1. Click the *Open in Colab* badge above.
2. `Runtime → Change runtime type → T4 GPU`.
3. `Runtime → Run all`. Packages and data are installed and downloaded automatically. **No Kaggle account is needed**: the data come from the public MedMNIST Zenodo record (CC BY 4.0).
4. Full run time is about 1.5–2 hours on a free T4. Finished experiments are cached in `outputs/`, so a re-run loads them instead of retraining (`RETRAIN = True` forces retraining).

**Option A2: quick check in a few minutes (no retraining)**
This repository contains every saved result (`outputs/results/`), all figures, the exported model, the baseline checkpoint and the GAN generator. In the notebook's configuration cell, set `QUICK_CHECK = True`, then *Run all*. The notebook clones this repository and **re-creates every table and figure from the saved results** in a few minutes. Grad-CAM and the app use the saved weights.

**Option B: local machine (GPU recommended)**
```bash
git clone https://github.com/Chanuda2k2/pneumonia-cnn-medmnist.git
cd pneumonia-cnn-medmnist
pip install -r requirements.txt
jupyter notebook pneumonia_cnn_medmnist.ipynb
```

**Reproducibility measures:** fixed seeds for Python, NumPy and PyTorch (CPU and GPU); seeded DataLoader workers and generators; deterministic cuDNN; every hyper-parameter in one `CFG` dictionary; model selection on the validation set only; key models repeated over 3 seeds; all results saved as JSON/CSV.

## 3. Demo app
```bash
streamlit run app.py      # needs outputs/checkpoints/best_model.pt (created by the notebook, section 8.2)
```
Open http://localhost:8501 and upload a chest X-ray (two test images are in [`sample_xrays/`](sample_xrays)). The app shows the pneumonia probability, the decision at the validated threshold, and a Grad-CAM heat-map.

In Colab, section 8.2 starts the app and prints a link. **If that link stays on a grey loading page**, Colab's web proxy is blocking Streamlit's live connection; run the app locally as above instead (the screenshot below was made this way).

![Streamlit app](outputs/figures/streamlit_app.png)

*The Streamlit demo with `sample_xrays/test_pneumonia_230.png`, a test image that the model classifies with very high confidence (chosen as a clear demo example). It shows the probability of pneumonia, the decision and the Grad-CAM overlay. "100.0%" is the model's confidence for this one image, not its accuracy; on the whole test set the final model (DenseNet121 + TTA) still makes 26 errors out of 624 images at threshold 0.5.*

## 4. Results (test set, official PneumoniaMNIST split, 624 images)
| Model | Test AUC | Accuracy | Sensitivity | Specificity |
|---|---|---|---|---|
| MedMNIST v2 ResNet-50 (224), published | 0.962 | 0.884 | – | – |
| MedMNIST v2 Google AutoML Vision (28), published (best entry) | 0.991 | 0.946 | – | – |
| Baseline CNN from scratch (ours, seed 42) | 0.989 | 0.952 | 0.956 | 0.944 |
| Best transfer-learning model: DenseNet121 (ours) | 0.995 | 0.966 | 0.985 | 0.936 |
| **Final model: DenseNet121 + TTA (ours)** | **0.996** | 0.958 | 0.990 | 0.906 |

*Our models: threshold 0.5, chosen on the validation set only. The published "224" benchmark models used 28×28 images up-scaled to 224, so the comparison is not perfectly like-for-like (see §3.3 and §7.3 of the notebook).*

**Main findings**
* The from-scratch baseline is already strong: 0.988 ± 0.003 test AUC over 3 seeds. Transfer learning gives a **small but statistically supported** AUC gain: the paired-bootstrap ΔAUC is +0.007, with 95% CI [+0.002, +0.013]. It also converges much faster: validation AUC ≥ 0.995 after 3 epochs, against 12–15 for the baseline. At threshold 0.5 the two models do not differ significantly in their number of errors (McNemar p = 0.54).
* **Paper replication (Matsoukas et al., CVPR 2022):** ImageNet weights help the ViT far more than the CNN (DeiT-S +0.070 vs ResNet50 +0.013 test AUC), and from scratch the CNN beats the ViT. All three hypotheses are supported.
* **What did not help:** CLAHE (+0.002 AUC). DCGAN images had a mixed effect: AUC +0.012 but specificity −0.051, with FID 268 vs 18 for real–real. Thresholds tuned on validation lowered test specificity because of a class-ratio shift between the validation and test sets.

## 5. Repository structure
```
├── pneumonia_cnn_medmnist.ipynb   # the full report + code (main deliverable)
├── app.py                         # Streamlit demo (also written by the notebook)
├── requirements.txt
├── submission_link.txt
├── sample_xrays/                  # two official test images to try the app
└── outputs/                       # saved results of our run (re-created when the notebook runs)
    ├── results/                   # one JSON per experiment (metrics + predictions) + all_results.csv
    ├── figures/                   # every figure, numbered as in the notebook (+ streamlit_app.png)
    └── checkpoints/               # best_model.pt (app), baseline checkpoint (Grad-CAM), dcgan_generator.pt
```

## 6. Data and licences
* **PneumoniaMNIST** (MedMNIST v2): Yang et al., *Scientific Data* 10, 41 (2023). Licence **CC BY 4.0**. Source images: Kermany et al., *Cell* 172(5) (2018).
* Pre-trained weights from **timm** (Wightman, 2019): `resnet50.tv_in1k`, `densenet121.tv_in1k`, `efficientnet_b0.ra_in1k`, `deit_small_patch16_224.fb_in1k`.

## 7. Author and use of AI tools
**Author:** Chanuda Peiris (student ID: 2329806). The author ran all experiments on Google Colab, checked the results against the saved outputs, and reviewed the analysis and conclusions.

As the coursework brief permits, an AI coding assistant was used as a support tool for parts of the code and documentation (declared in §11.2 of the notebook).
