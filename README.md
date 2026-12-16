# NeuroBenchmark Lab

> **Interactive PyTorch Workbench for Neural Architectures, Regularization & Fair Model Comparison**

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38%2B-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## 1. Overview

**NeuroBenchmark Lab** is a clean, dataset-agnostic PyTorch deep learning workbench built with Streamlit. It turns core deep learning concepts into an interactive, inspectable lab across three tabs:

1. **Tabular & Overfitting:**
   - Auto-discovers any `.csv` placed in `data/tabular/` or uploaded in the UI, inferring target column and task (`classification` vs. `regression`).
   - Enforces **leakage-free preprocessing** (`TabularPreprocessor` fitted strictly on the 70% training split, then applied to 15% validation and 15% test splits).
   - Trains customizable MLPs or runs a **4-Way Overfitting Suite** (`Baseline`, `Dropout p=0.4`, `L2 Weight Decay wd=0.01`, `Early Stopping patience=10`).

2. **Vision: MLP vs. CNN:**
   - Auto-discovers any class-organized image folder in `data/vision/` (`<dataset>/<class>/*.png|jpg`) or any custom folder path.
   - Computes per-channel mean/std strictly on the training split and supports `torchvision.transforms.v2` augmentation.
   - Compares customizable **CNNs** (`base_channels`, `dropout`, `weight_decay`, `batch_size`, `learning_rate`, `early_stopping`) against flattened **MLPs**, displaying parameter ratios, prediction grids, and Block 1 / Block 2 **spatial feature maps**.

3. **Compare & Export Best Model:**
   - Auto-saves every trained run to `artifacts/saved_models/` via `ModelStore`.
   - Filters runs by dataset for apples-to-apples comparison, automatically ranks and explains the **Best Model** (`select_best_experiment`), plots grouped comparison bars + overlaid learning curves, supports live sample inference, and exports/loads portable `.pt` checkpoints (`weights_only=True`).

---

## 2. Project Structure

```text
NN lap project/
├── app/
│   ├── main.py                  # Streamlit entrypoint & 3-tab layout
│   └── views/
│       ├── tabular.py           # Tabular data preview, MLP & overfitting suite UI
│       ├── vision.py            # Vision folder loader, MLP vs. CNN & feature maps UI
│       └── comparison.py        # Per-dataset ranking, comparison charts & .pt export
├── src/
│   ├── datasets/
│   │   ├── tabular.py           # Generic CSV loader & 70/15/15 split
│   │   ├── preprocessing.py     # Leakage-free imputation, scaling & one-hot encoding
│   │   └── vision.py            # ImageFolderDataset, train-only stats & transforms
│   ├── models/
│   │   ├── mlp.py               # Configurable MLP (Linear, Activation, Dropout)
│   │   ├── cnn.py               # 3-block CNN + GlobalAvgPool + feature map extractor
│   │   └── utils.py             # Trainable parameter counter
│   ├── training/
│   │   └── trainer.py           # PyTorch train/eval loop, L2 & Early Stopping
│   ├── evaluation/
│   │   ├── metrics.py           # Accuracy, Precision, Recall, F1, Confusion Matrix, MSE, R²
│   │   └── diagnostics.py       # Overfitting/underfitting diagnostics & verdict labels
│   ├── experiments/
│   │   ├── service.py           # BenchmarkService, inference & select_best_experiment()
│   │   └── store.py             # ModelStore (disk JSON+.pt & portable .pt checkpoints)
│   └── visualization/
│       └── plots.py             # Plotly curves, correlation, confusion matrix, grids & maps
├── data/
│   ├── tabular/                 # Built-in CSV datasets (auto_mpg, heart_disease, etc.)
│   └── vision/                  # Built-in image class folders (animals, blood_cells, etc.)
├── demo_images/                 # Sample images and CSV for quick manual testing
├── docs/                        # Architecture & curriculum reference notes
├── pyproject.toml               # Package & Ruff configuration
└── requirements.txt             # CPU-friendly Python dependencies
```

---

## 3. Quickstart (Windows PowerShell / Linux / macOS)

```powershell
# 1. Clone the repository
git clone <your-repo-url>
cd "NN lap project"

# 2. Create and activate a virtual environment (Python 3.11+)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the Streamlit app
streamlit run app/main.py
```

---

## 4. Team Ownership (7 Members)

Shared modules include `# === Member X: ... ===` markers for clear per-member ownership:

| Member | Core Deep Learning Focus | Primary Files | Secondary Task |
| :--- | :--- | :--- | :--- |
| **Member 1** | Tabular Ingestion & Leakage-Free Preprocessing | `src/datasets/tabular.py`, `src/datasets/preprocessing.py` | Tabular dataset picker & preview (`app/views/tabular.py`) |
| **Member 2** | Vision Data Pipeline & Augmentation | `src/datasets/vision.py` | Vision folder picker & prediction grid (`app/views/vision.py`) |
| **Member 3** | MLP Architecture & 4-Way Overfitting Suite | `src/models/mlp.py`, `src/experiments/service.py` | Tabular results & sample tester (`app/views/tabular.py`) |
| **Member 4** | CNN Architecture & Spatial Feature Maps | `src/models/cnn.py`, `src/experiments/service.py` | Vision config controls & live tester (`app/views/vision.py`) |
| **Member 5** | PyTorch Training Loop, L2 & Early Stopping | `src/training/trainer.py` | Training/comparison plots & tabular controls |
| **Member 6** | Metrics & Generalization Diagnostics | `src/evaluation/metrics.py`, `src/evaluation/diagnostics.py` | Diagnostic & vision plots (`src/visualization/plots.py`) |
| **Member 7** | Model Selection, Ranking & `.pt` Persistence | `src/experiments/store.py`, `select_best_experiment()` | Main layout & comparison hub (`app/main.py`, `comparison.py`) |
