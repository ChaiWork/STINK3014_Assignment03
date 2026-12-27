# STINK3014 (Neural Networks) — Assignment #3
**Facial Image-Based Stress and Emotion Detection Using Deep Learning (CNN)**

## 1. Clean Project Structure

```text
STINK3014_Assignment03/
├── README.md                                                     # Project guide & experiment comparison
├── STINK3014_A261_Assignment03.pdf                               # Official assignment specification
├── STINK3014-A261-Chap06-Deep_Learning_ConvolutionalNeuralNetworks (2).pptx
├── Pack01a_BaselineCode/                                         # Dataset & original baseline starter
│   ├── fer2013.csv                                               # FER2013 dataset (48x48 grayscale)
│   └── STINK3014_CaseStudy_FacialExpressionDetection_Dev.py
├── Pack01b_DeploymentCode/                                       # Real-time OpenCV webcam deployment
│   ├── haarcascade_frontalface_default.xml
│   ├── STINK3014_CaseStudy_FacialExpressionDetection_App.py
│   └── stress_detector_cnn.h5
├── Pack02_SUEQ tool/                                             # Short UEQ user-experience evaluation
│   ├── Short_UEQ_Data_Analysis_Tool.xlsx
│   └── UEQS_Items.pdf
└── experiments/                                                  # Self-contained CNN experiments (1 to 6)
    ├── exp01_baseline/                                           # 2-Conv + Flatten(6400) baseline
    ├── exp02_vgg3_batchnorm_gap/                                 # 3-Block VGG + BatchNorm + GAP
    ├── exp03_vgg4_adamw_labelsmoothing/                          # 4-Block VGG + AdamW + Label Smoothing
    ├── exp04_spatial_dropout_contrast/                           # 4-Block + SpatialDropout2D + Contrast Aug
    ├── exp05_silu_separable_cosine/                              # 5-Block SiLU + SeparableConv2D + Cosine LR
    └── exp06_slide_cnn_hyperparam_tuned/                         # Chap 06 Slide-Aligned CNN + Hyperparam Tuning
```

Each folder inside `experiments/` contains its own self-contained training script (`train_exp0X_*.py`), saved `.h5` models, and training/evaluation plots. All scripts use `Path(__file__).resolve()` so they can be executed from any working directory.

---

## 2. Experiment Complexity & Performance Comparison

| Exp | Folder | Key Architectural Design | Pooling / Bridge | Optimizer & Regularization | Total Params | Test Accuracy | Flip TTA | Stress TPR | False Alarm FPR |
| :-: | :--- | :--- | :--- | :--- | ---: | :---: | :---: | :---: | :---: |
| **1** | `exp01_baseline` | 2 Conv (`32, 64`, valid) + `Dense(128)` | `MaxPool` + `Flatten(6400)` | `Adam`, `Dropout(0.3)` | `838,402` | 62.42% (1-ep) | 62.00% | 45.05% | 22.95% |
| **2** | `exp02_vgg3_batchnorm_gap` | 3-Block double Conv (`32, 64, 128`) + `BN` + Geom Aug | `MaxPool` + `GlobalAvgPool(128)` | `Adam`, `Dropout(0.25–0.5)` | `305,506` | 78.25% | 79.15% | 79.94% | 23.16% |
| **3** | `exp03_vgg4_adamw_labelsmoothing` | 4-Block double Conv (`32..256`) + `BN` + `Dense(256)` | `MaxPool` + `GlobalAvgPool(256)` | `AdamW(1e-4)`, Label Smooth `0.05` | `1,242,850` | 80.66% | 80.89% | 80.37% | 19.10% |
| **4** | `exp04_spatial_dropout_contrast` | 4-Block double Conv (`32..256`) + `BN` + `Dense(128)` | `MaxPool` + `GlobalAvgPool(256)` | `AdamW(3e-4)`, `SpatialDropout2D`, `RandomContrast`, LS `0.08` | `1,209,186` | **81.98%** | **82.80%** | 80.84% | **17.07%** |
| **5** | `exp05_silu_separable_cosine` | 4-Block Conv (`SiLU`, `he_normal`) + 5th `SeparableConv2D(256)` | `MaxPool` + `GlobalAvgPool(256)` | `AdamW(3e-4)`, Cosine Warmup LR, Balanced `class_weight` | `1,276,962` | 81.96% | 82.23% | **81.76%** | 17.87% |
| **6** | `exp06_slide_cnn_hyperparam_tuned` | **Chap 06 Slide CNN**: 4-Block stacked `3x3` (`16..128`, `same`, `ReLU`) + `Dense(128)` + `Softmax` | `MaxPool(2x2)` + **`Flatten(1152)`** | `Adam(lr=0.001)`, `Dropout(0.25, 0.50)`, `EarlyStopping`, `ReduceLROnPlateau` | **`442,994`** | **80.52%** | 80.09% | 78.73% | 17.98% |

---

## 3. How to Run Any Experiment on WSL2 GPU (PowerShell)

```powershell
# Run Experiment 6 (Chap 06 Slide-Aligned CNN + Hyperparameter Tuning)
wsl -d Ubuntu -- bash -lc "cd /mnt/d/UUM/ASSIGNMENT/SEM5/NN/ASS3/STINK3014_Assignment03/STINK3014_Assignment03 && /home/panda/tf-gpu-venv/bin/python3 experiments/exp06_slide_cnn_hyperparam_tuned/train_exp06_slide_cnn.py"
```

## 4. How to Run Real-Time Webcam Deployment (Windows PowerShell)

```powershell
cd D:\UUM\ASSIGNMENT\SEM5\NN\ASS3\STINK3014_Assignment03\STINK3014_Assignment03\Pack01b_DeploymentCode
python STINK3014_CaseStudy_FacialExpressionDetection_App.py
```
