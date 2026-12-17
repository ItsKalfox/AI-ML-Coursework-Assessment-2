# Facial Expression Recognition Using Deep Learning

An end-to-end **Facial Expression Recognition (FER)** system built with **Python 3.12**, **PyTorch**, and **OpenCV** using the **FER2013** dataset.

The project consists of two integrated components:
1. **Machine Learning Pipeline (`notebooks/`):** Dataset exploration, reproducible 80/20 stratified train/validation splitting, baseline CNN development, a controlled 8-model ablation study (1 baseline + 5 individual strategies + 2 combined configurations), validation-based model selection, and a single final evaluation on the untouched official FER2013 test set.
2. **Real-Time Desktop Application (`application/`):** A modular Python + OpenCV desktop application that detects faces with OpenCV Haar Cascades and classifies **visible facial expressions** in real time using `checkpoints/best_model.pth`.

> **Scope note:** Model predictions classify *visible facial expressions* learned from FER2013 and do not represent definitive assessments of a person's internal emotional state.

---

## Dataset Overview (`FER2013-Dataset/`)

Uses the **FER2013** dataset (`48 × 48` 1-channel grayscale JPEGs, `0` corrupted files, excluded from Git via `.gitignore`):
- **Official Train:** `28,709` images → split reproducibly (`random_state=42`) into **`22,967` train (80%)** and **`5,742` validation (20%)**.
- **Official Test (Untouched):** `7,178` images, used once for final evaluation in Notebook 04.
- **Seven classes (explicit official mapping):** `0: Angry`, `1: Disgust`, `2: Fear`, `3: Happy`, `4: Sad`, `5: Surprise`, `6: Neutral` (severe `16.55×` imbalance between `Happy` and `Disgust`).

---

## Repository Structure

```text
AI-ML-Coursework-Assessment-2/
├── FER2013-Dataset/                  # Local FER2013 train/ & test/ (gitignored)
├── notebooks/
│   ├── 01_dataset_exploration.ipynb  # EDA, class imbalance & 80/20 stratified split
│   ├── 02_baseline_cnn.ipynb         # Baseline ExpressionCNN training & validation
│   ├── 03_model_improvements.ipynb   # 5 individual + 2 combined ablation experiments
│   └── 04_model_evaluation.ipynb     # 8-model comparison, selection & official test eval
├── application/
│   ├── src/
│   │   ├── data/preprocessing.py     # Official label map & 48x48 grayscale normalisation
│   │   ├── models/cnn.py             # Reusable ExpressionCNN PyTorch architecture
│   │   └── realtime/
│   │       ├── face_detector.py      # OpenCV Haar Cascade face detector
│   │       └── inference.py          # CUDA/CPU checkpoint loader & softmax inference
│   ├── app.py                        # Live webcam desktop application
│   └── README.md                     # Application setup & troubleshooting
├── checkpoints/
│   └── best_model.pth                # Selected final model tracked for direct app execution
├── results/                          # Saved metrics, histories, reports & plots
├── reports/                          # Supporting report files
├── report.md                         # Complete 3,000-word coursework report
├── requirements.txt                  # Shared Python dependencies
└── .gitignore
```

---

## Experimental Results & Model Selection

All eight configurations shared the identical `22,967 / 5,742` split, 3-block `ExpressionCNN` (`1.47M` params), `EPOCHS = 30`, `BATCH_SIZE = 64`, `Adam(lr = 1e-3)`, and `RANDOM_SEED = 42`:

| Model | Best Ep | Val Accuracy | Macro Precision | Macro Recall | Macro F1 | Val Loss | Ep30 Gap | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline CNN** | 6 | `58.27%` | `56.69%` | `54.43%` | `55.10%` | `1.2966` | `+40.84 pp` | `141.80` |
| **Exp 1: Batch Normalisation** | 17 | `58.08%` | `58.38%` | `54.19%` | `55.12%` | `2.2820` | `+41.33 pp` | `77.38` |
| **Exp 2: Dropout** | 24 | `60.57%` | `61.41%` | `54.87%` | `56.50%` | `1.2452` | `+16.38 pp` | `65.73` |
| **Exp 3: Data Augmentation** | 25 | **`64.12%`** | `61.01%` | **`59.65%`** | **`60.04%`** | `1.0528` | `+7.71 pp` | `71.16` |
| **Exp 4: Weight Decay (`5e-4`)** | 8 | `58.46%` | `55.97%` | `54.17%` | `54.60%` | `1.2362` | `+38.97 pp` | `64.58` |
| **Exp 5: Class Weighting** | 15 | `56.25%` | `54.01%` | `53.22%` | `53.34%` | `3.1404` | `+40.36 pp` | `65.35` |
| **Combined 1 (BN + Dropout + Aug)** ★ | 30 | `63.72%` | **`63.32%`** | `57.44%` | `58.05%` | **`0.9991`** | **`-2.55 pp`** | `90.66` |
| **Combined 2 (All 5 Strategies)** | 28 | `59.35%` | `54.67%` | `57.72%` | `53.55%` | `1.0940` | `-3.64 pp` | `87.28` |

**Selected Final Model (`checkpoints/best_model.pth`):** **`Combined 1 (Batch Normalisation + Dropout + Data Augmentation)`** — selected strictly on validation criteria (#1 Validation Loss `0.9991`, #1 Macro Precision `63.32%`, zero overfitting `-2.55 pp`, near-top accuracy `63.72%`, and BatchNorm stability under varying webcam lighting).

**Single Unbiased Evaluation on Untouched Official FER2013 Test Set (`7,178` images):**
- **Test Accuracy:** **`63.01%`** | **Test Loss:** **`0.9990`**
- **Macro Precision / Recall / F1:** **`61.76%`** / **`56.17%`** / **`56.49%`** | **Weighted F1:** **`61.45%`**

---

## Environment Setup & Execution Instructions

**Recommended Python version:** **Python 3.12** (newer versions such as Python 3.14 may lack prebuilt PyTorch wheels).

### 1. Create and Activate a Python 3.12 Environment

Choose **one** of the following options from the project root folder:

- **Option A – Standard Python (`venv`, no Conda required):**
  - Windows (PowerShell):
    ```powershell
    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    ```
  - macOS / Linux:
    ```bash
    python3.12 -m venv .venv
    source .venv/bin/activate
    ```
- **Option B – Conda / Anaconda:**
  ```bash
  conda create -n ai-ml-env python=3.12 -y
  conda activate ai-ml-env
  ```
- **Option C – Existing Python 3.12 environment:** Activate your existing environment and continue to Step 3 to install or align required library versions (including `opencv-python<5.0.0`).

### 2. Optional: Install CUDA-Compatible PyTorch (NVIDIA GPU Machines Only)

To enable GPU acceleration, install PyTorch matching your NVIDIA CUDA driver from [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) **before** Step 3. *(Skip on CPU-only machines — Step 3 installs PyTorch automatically and the code falls back to CPU.)*

### 3. Install All Project Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Real-Time Webcam Desktop Application

Because `checkpoints/best_model.pth` is included in the repository, you can launch the live webcam application immediately from the project root:

```bash
python application/app.py
```

Press **`q`**, **`Esc`**, or close the window to exit. See [`application/README.md`](application/README.md) for troubleshooting and known limitations.

### 5. Re-Running the Machine Learning Notebooks (Optional)

Place the FER2013 dataset inside `FER2013-Dataset/train/` and `FER2013-Dataset/test/`, select your Python 3.12 environment as the Jupyter kernel, and run sequentially:
1. `notebooks/01_dataset_exploration.ipynb`
2. `notebooks/02_baseline_cnn.ipynb`
3. `notebooks/03_model_improvements.ipynb`
4. `notebooks/04_model_evaluation.ipynb` (saves `checkpoints/best_model.pth`)
